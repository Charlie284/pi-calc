use rug::Integer;

// A prime power packed as prime << 28 | exponent, so a list sorts by prime as
// plain integers. 36 prime bits cover sieve bounds far past any feasible
// digit count; 28 exponent bits cover the ranges where factors are tracked.
#[derive(Clone, Copy)]
pub struct Factor(u64);

const EXPONENT_BITS: u32 = 28;

impl Factor {
    fn new(prime: usize, exponent: usize) -> Self {
        debug_assert!(prime < 1 << (64 - EXPONENT_BITS) && exponent < 1 << EXPONENT_BITS);
        Self(((prime as u64) << EXPONENT_BITS) | exponent as u64)
    }

    fn prime(self) -> usize {
        (self.0 >> EXPONENT_BITS) as usize
    }

    fn exponent(self) -> usize {
        (self.0 & ((1 << EXPONENT_BITS) - 1)) as usize
    }
}

// P is odd, so only odd factors of Q can cancel. Store the least prime
// divisor of each odd composite. A zero entry represents a prime (or 1).
// Sixteen bits are enough for ordinary sizes; thirty-two bits cover every
// input representable with usize term indexes on supported platforms.
enum SieveSlots {
    Small(Vec<u16>),
    Large(Vec<u32>),
}

pub struct Sieve(SieveSlots);

impl Sieve {
    pub fn new(max: usize, threads: usize) -> Self {
        if max <= (u16::MAX as usize) * (u16::MAX as usize) {
            Self(SieveSlots::Small(least_odd_divisors::<u16>(max, threads)))
        } else {
            Self(SieveSlots::Large(least_odd_divisors::<u32>(max, threads)))
        }
    }

    // Appends the prime factors of odd that are at most `limit`.
    pub fn factor(&self, mut odd: usize, exponent: usize, limit: usize, factors: &mut Vec<Factor>) {
        while odd > 1 {
            let least = match &self.0 {
                SieveSlots::Small(slots) => slots[odd / 2] as usize,
                SieveSlots::Large(slots) => slots[odd / 2] as usize,
            };
            if least == 0 {
                if odd <= limit {
                    factors.push(Factor::new(odd, exponent));
                }
                break;
            }
            if least > limit {
                break;
            }
            factors.push(Factor::new(least, exponent));
            odd /= least;
        }
    }
}

trait Slot: Copy + Send + Sync + Eq {
    const ZERO: Self;
    fn from_prime(p: usize) -> Self;
}

impl Slot for u16 {
    const ZERO: Self = 0;
    fn from_prime(p: usize) -> Self {
        p as u16
    }
}

impl Slot for u32 {
    const ZERO: Self = 0;
    fn from_prime(p: usize) -> Self {
        p as u32
    }
}

// Slot n / 2 holds the least prime divisor of odd n when n is composite.
// Primes up to sqrt(max) come from a small serial sieve; the slots are then
// filled in independent segments, each crossing off multiples in increasing
// prime order so the first prime to reach a slot is its least divisor.
fn least_odd_divisors<T: Slot>(max: usize, threads: usize) -> Vec<T> {
    let root = max.isqrt();
    let mut composite = vec![false; root / 2 + 1];
    let mut primes = Vec::new();
    let mut p = 3;
    while p <= root {
        if !composite[p / 2] {
            primes.push(p);
            for n in (p * p..=root).step_by(2 * p) {
                composite[n / 2] = true;
            }
        }
        p += 2;
    }
    let mut least = vec![T::ZERO; max / 2 + 1];
    let segment = least.len().div_ceil(threads.max(1)).max(1 << 16);
    std::thread::scope(|scope| {
        for (index, slots) in least.chunks_mut(segment).enumerate() {
            let primes = &primes;
            scope.spawn(move || {
                // Slot i covers the odd number 2i + 1.
                let first = index * segment;
                let end = first + slots.len();
                for &p in primes {
                    // Odd multiples of p, at least p^2, inside the segment.
                    let low = (2 * first + 1).max(p * p);
                    let mut n = low.div_ceil(p) * p;
                    if n % 2 == 0 {
                        n += p;
                    }
                    while n / 2 < end {
                        let slot = &mut slots[n / 2 - first];
                        if *slot == T::ZERO {
                            *slot = T::from_prime(p);
                        }
                        n += 2 * p;
                    }
                }
            });
        }
    });
    least
}

pub fn sort_and_collect(factors: &mut Vec<Factor>) {
    factors.sort_unstable_by_key(|factor| factor.0);
    factors.dedup_by(|next, first| {
        if next.prime() == first.prime() {
            first.0 += next.exponent() as u64;
            true
        } else {
            false
        }
    });
}

pub fn merge(left: &[Factor], right: &[Factor]) -> Vec<Factor> {
    let mut merged = Vec::with_capacity(left.len().max(right.len()));
    let (mut i, mut j) = (0, 0);
    while let (Some(l), Some(r)) = (left.get(i), right.get(j)) {
        match l.prime().cmp(&r.prime()) {
            std::cmp::Ordering::Less => {
                merged.push(*l);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                merged.push(*r);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                merged.push(Factor(l.0 + r.exponent() as u64));
                i += 1;
                j += 1;
            }
        }
    }
    merged.extend_from_slice(&left[i..]);
    merged.extend_from_slice(&right[j..]);
    merged
}

// Remove the intersection of the two factorizations and construct its value
// as a balanced product. Prime powers normally fit in a word at lower levels.
pub fn cancel(left: &mut Vec<Factor>, right: &mut Vec<Factor>) -> Integer {
    let (mut i, mut j) = (0, 0);
    let mut parts = Vec::new();
    let mut word = 1u64;
    while let (Some(l), Some(r)) = (left.get_mut(i), right.get_mut(j)) {
        match l.prime().cmp(&r.prime()) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                let exponent = l.exponent().min(r.exponent());
                l.0 -= exponent as u64;
                r.0 -= exponent as u64;
                let prime = l.prime() as u64;
                if let Some(power) = u32::try_from(exponent)
                    .ok()
                    .and_then(|exponent| prime.checked_pow(exponent))
                {
                    if let Some(product) = word.checked_mul(power) {
                        word = product;
                    } else {
                        parts.push(Integer::from(word));
                        word = power;
                    }
                } else {
                    parts.push(pow_integer(prime, exponent));
                }
                i += 1;
                j += 1;
            }
        }
    }
    left.retain(|factor| factor.exponent() != 0);
    right.retain(|factor| factor.exponent() != 0);
    if parts.is_empty() {
        Integer::from(word)
    } else {
        parts.push(Integer::from(word));
        product(&mut parts)
    }
}

fn pow_integer(base: u64, mut exponent: usize) -> Integer {
    let mut result = Integer::from(1);
    let mut power = Integer::from(base);
    while exponent != 0 {
        if exponent & 1 == 1 {
            result *= &power;
        }
        exponent >>= 1;
        if exponent != 0 {
            power = Integer::from(&power * &power);
        }
    }
    result
}

fn product(parts: &mut [Integer]) -> Integer {
    if parts.len() == 1 {
        return std::mem::take(&mut parts[0]);
    }
    let (left, right) = parts.split_at_mut(parts.len() / 2);
    product(left) * product(right)
}

pub fn add_q_constant(factors: &mut Vec<Factor>, terms: usize) {
    // Odd part of (640320^3 / 24)^terms.
    for (prime, exponent) in [(3, 2), (5, 3), (23, 3), (29, 3)] {
        factors.push(Factor::new(prime, exponent * terms));
    }
}

#[cfg(test)]
mod tests {
    use super::Sieve;

    #[test]
    fn parallel_sieve_finds_least_odd_divisors() {
        let max = 200_001;
        for threads in [1, 3, 14] {
            let sieve = Sieve::new(max, threads);
            for n in (3..=max).step_by(2) {
                let least = (3..).step_by(2).find(|p| n % p == 0).unwrap();
                let mut factors = Vec::new();
                sieve.factor(n, 1, usize::MAX, &mut factors);
                assert_eq!(factors[0].prime(), least, "n = {n}, threads = {threads}");
                let product: usize = factors.iter().map(|f| f.prime()).product();
                assert_eq!(product, n);
            }
        }
    }
}
