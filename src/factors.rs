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

const SMALL_PRIMES: [usize; 17] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
];
const SMALL_PRIME_IDX: [u8; 32] = [
    255, 0, 1, 2, 255, 3, 4, 255, 5, 6, 255, 7, 255, 255, 8, 9, 255, 255, 10, 255, 11, 12, 255, 13,
    255, 255, 14, 255, 255, 15, 16, 255,
];

pub struct FactorBuf {
    small: [u32; 17],
    large: Vec<Factor>,
}

impl FactorBuf {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            small: [0; 17],
            large: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn add(&mut self, prime: usize, exponent: usize) {
        if prime <= 61 {
            let idx = SMALL_PRIME_IDX[prime >> 1] as usize;
            self.small[idx] += exponent as u32;
        } else {
            self.large.push(Factor::new(prime, exponent));
        }
    }

    pub fn add_q_constant(&mut self, terms: usize) {
        let t = terms as u32;
        self.small[0] += 2 * t; // 3^2
        self.small[1] += 3 * t; // 5^3
        self.small[7] += 3 * t; // 23^3
        self.small[8] += 3 * t; // 29^3
    }

    pub fn finish(mut self) -> Vec<Factor> {
        sort_and_collect(&mut self.large);
        let n_small = self.small.iter().filter(|&&e| e != 0).count();
        let mut out = Vec::with_capacity(n_small + self.large.len());
        for (i, &exp) in self.small.iter().enumerate() {
            if exp != 0 {
                out.push(Factor::new(SMALL_PRIMES[i], exp as usize));
            }
        }
        out.extend_from_slice(&self.large);
        out
    }
}

pub struct Sieve(SieveSlots);

impl Sieve {
    #[cfg(test)]
    pub fn new(max: usize, threads: usize) -> Self {
        Self::new_with_limit(max, usize::MAX, threads)
    }

    pub fn new_with_limit(max: usize, max_prime: usize, threads: usize) -> Self {
        if max <= (u16::MAX as usize) * (u16::MAX as usize) && max_prime <= u16::MAX as usize {
            Self(SieveSlots::Small(least_odd_divisors::<u16>(
                max, max_prime, threads,
            )))
        } else {
            Self(SieveSlots::Large(least_odd_divisors::<u32>(
                max, max_prime, threads,
            )))
        }
    }

    // Accumulates the prime factors of `odd` that are at most `limit` into `buf`.
    #[inline]
    pub fn factor_into(&self, mut odd: usize, exponent: usize, limit: usize, buf: &mut FactorBuf) {
        match &self.0 {
            SieveSlots::Small(slots) => {
                while odd > 1 {
                    let least = slots[odd >> 1] as usize;
                    if least == 0 {
                        if odd <= limit {
                            buf.add(odd, exponent);
                        }
                        break;
                    }
                    if least > limit {
                        break;
                    }
                    if least <= 61 {
                        let idx = SMALL_PRIME_IDX[least >> 1] as usize;
                        buf.small[idx] += exponent as u32;
                    } else {
                        buf.large.push(Factor::new(least, exponent));
                    }
                    odd /= least;
                }
            }
            SieveSlots::Large(slots) => {
                while odd > 1 {
                    let least = slots[odd >> 1] as usize;
                    if least == 0 {
                        if odd <= limit {
                            buf.add(odd, exponent);
                        }
                        break;
                    }
                    if least > limit {
                        break;
                    }
                    buf.add(least, exponent);
                    odd /= least;
                }
            }
        }
    }

    // Appends the prime factors of odd that are at most `limit`, coalescing
    // repeated identical factors so the list stays short before sorting.
    #[cfg(test)]
    pub fn factor(&self, mut odd: usize, exponent: usize, limit: usize, factors: &mut Vec<Factor>) {
        let mut cur_p = 0usize;
        let mut cur_e = 0usize;
        match &self.0 {
            SieveSlots::Small(slots) => {
                while odd > 1 {
                    let least = slots[odd >> 1] as usize;
                    if least == 0 {
                        if odd <= limit {
                            if odd == cur_p {
                                cur_e += exponent;
                            } else {
                                if cur_p != 0 {
                                    factors.push(Factor::new(cur_p, cur_e));
                                }
                                cur_p = odd;
                                cur_e = exponent;
                            }
                        }
                        break;
                    }
                    if least > limit {
                        break;
                    }
                    if least == cur_p {
                        cur_e += exponent;
                    } else {
                        if cur_p != 0 {
                            factors.push(Factor::new(cur_p, cur_e));
                        }
                        cur_p = least;
                        cur_e = exponent;
                    }
                    odd /= least;
                }
            }
            SieveSlots::Large(slots) => {
                while odd > 1 {
                    let least = slots[odd >> 1] as usize;
                    if least == 0 {
                        if odd <= limit {
                            if odd == cur_p {
                                cur_e += exponent;
                            } else {
                                if cur_p != 0 {
                                    factors.push(Factor::new(cur_p, cur_e));
                                }
                                cur_p = odd;
                                cur_e = exponent;
                            }
                        }
                        break;
                    }
                    if least > limit {
                        break;
                    }
                    if least == cur_p {
                        cur_e += exponent;
                    } else {
                        if cur_p != 0 {
                            factors.push(Factor::new(cur_p, cur_e));
                        }
                        cur_p = least;
                        cur_e = exponent;
                    }
                    odd /= least;
                }
            }
        }
        if cur_p != 0 {
            factors.push(Factor::new(cur_p, cur_e));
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
fn least_odd_divisors<T: Slot>(max: usize, max_prime: usize, threads: usize) -> Vec<T> {
    let root = max.isqrt().min(max_prime);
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

pub enum Divisor {
    One,
    Word(u64),
    Big(Integer),
}

// Remove the intersection of the two factorizations and construct its value
// as a balanced product. Prime powers normally fit in a word at lower levels.
pub fn cancel(left: &mut Vec<Factor>, right: &mut Vec<Factor>, keep_lists: bool) -> Divisor {
    let (mut i, mut j) = (0, 0);
    let mut parts = Vec::new();
    let mut word = 1u64;
    while let (Some(l), Some(r)) = (left.get_mut(i), right.get_mut(j)) {
        match l.prime().cmp(&r.prime()) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                let exponent = l.exponent().min(r.exponent());
                if keep_lists {
                    l.0 -= exponent as u64;
                    r.0 -= exponent as u64;
                }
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
    if keep_lists {
        left.retain(|factor| factor.exponent() != 0);
        right.retain(|factor| factor.exponent() != 0);
    }
    if parts.is_empty() {
        if word == 1 {
            Divisor::One
        } else {
            Divisor::Word(word)
        }
    } else {
        if word != 1 {
            parts.push(Integer::from(word));
        }
        Divisor::Big(product(&mut parts))
    }
}

fn pow_integer(base: u64, mut exponent: usize) -> Integer {
    let mut result = Integer::from(1);
    let mut power = Integer::from(base);
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = crate::flint::multiply_with_workers(&result, &power, 1);
        }
        exponent >>= 1;
        if exponent != 0 {
            power = crate::flint::multiply_with_workers(&power, &power, 1);
        }
    }
    result
}

fn product(parts: &mut [Integer]) -> Integer {
    if parts.len() == 1 {
        return std::mem::take(&mut parts[0]);
    }
    let (left, right) = parts.split_at_mut(parts.len() / 2);
    let l = product(left);
    let r = product(right);
    crate::flint::multiply_with_workers(&l, &r, 1)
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
                let product: usize = factors
                    .iter()
                    .map(|f| f.prime().pow(f.exponent() as u32))
                    .product();
                assert_eq!(product, n);
            }
        }
    }
}
