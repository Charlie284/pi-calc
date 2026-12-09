use crate::factors::{self, Divisor, Factor, FactorBuf, Sieve};
use crate::flint;
use gmp_mpfr_sys::gmp;
use rug::integer::IntegerExt64;
use rug::Integer;
use std::time::Instant;
use std::{env, thread};

const A: u64 = 545_140_134;
const B: u64 = 13_591_409;
const C3_OVER_24: u64 = 10_939_058_860_032_000; // 640320^3 / 24
const Q_SHIFT: u32 = C3_OVER_24.trailing_zeros();

// P, Q, and T can be divided by the same factor without changing the
// range's product P/Q or partial sum T/Q. Q's powers of two are kept
// separately because they cannot cancel against the odd P.
struct Pqt {
    p: Integer,
    q_odd: Integer,
    q_shift: usize,
    t: Integer,
}

struct Factored {
    value: Pqt,
    p: Vec<Factor>,
    q: Vec<Factor>,
}

// A nonnegative number of at most ACCUMULATE_LIMBS limbs, least significant
// first, for the term-by-term products of accumulate().
struct Limbs {
    limbs: [u64; ACCUMULATE_LIMBS],
    len: usize,
}

// For any term index below 2^64, each of ACCUMULATE_TERMS = 8 terms adds at
// most 3 * 67 bits to P and 3 * 64 + 49 to Q's odd part. T holds about as
// many bits as Q's odd part plus Q's powers of two, at most 3 * 71 + 8 * 15
// bits in all, so 48 limbs hold all three.
const ACCUMULATE_LIMBS: usize = 48;

impl Limbs {
    fn new(value: u64) -> Self {
        let mut limbs = [0; ACCUMULATE_LIMBS];
        limbs[0] = value;
        Self {
            limbs,
            len: usize::from(value != 0),
        }
    }

    fn mul(&mut self, factor: u64) {
        if self.len == 0 {
            return;
        }
        let ptr = self.limbs.as_mut_ptr();
        let carry = unsafe { gmp::mpn_mul_1(ptr, ptr, self.len as _, factor) };
        if carry != 0 {
            self.limbs[self.len] = carry;
            self.len += 1;
        }
    }

    // Multiplies by the product of `factors`, merging neighbours whose
    // product still fits one word.
    fn mul_all(&mut self, factors: &[u64]) {
        let mut word = 1u64;
        for &factor in factors {
            word = match word.checked_mul(factor) {
                Some(product) => product,
                None => {
                    self.mul(word);
                    factor
                }
            };
        }
        self.mul(word);
    }

    fn shl(&mut self, bits: usize) {
        let (words, bits) = (bits / 64, (bits % 64) as u32);
        if self.len == 0 {
            return;
        }
        if words > 0 {
            self.limbs.copy_within(..self.len, words);
            self.limbs[..words].fill(0);
            self.len += words;
        }
        if bits > 0 {
            let ptr = self.limbs[words..].as_mut_ptr();
            let out = unsafe { gmp::mpn_lshift(ptr, ptr, (self.len - words) as _, bits) };
            if out != 0 {
                self.limbs[self.len] = out;
                self.len += 1;
            }
        }
    }

    // self += other * factor, or self -= other * factor when that stays
    // nonnegative.
    fn add_mul(&mut self, other: &Limbs, factor: u64, subtract: bool) {
        let n = other.len;
        if self.len < n {
            self.len = n;
        }
        let (rp, up) = (self.limbs.as_mut_ptr(), other.limbs.as_ptr());
        let mut carry = unsafe {
            if subtract {
                gmp::mpn_submul_1(rp, up, n as _, factor)
            } else {
                gmp::mpn_addmul_1(rp, up, n as _, factor)
            }
        };
        let mut i = n;
        while carry != 0 && i < self.len {
            let (limb, overflow) = if subtract {
                self.limbs[i].overflowing_sub(carry)
            } else {
                self.limbs[i].overflowing_add(carry)
            };
            self.limbs[i] = limb;
            carry = u64::from(overflow);
            i += 1;
        }
        if carry != 0 {
            assert!(!subtract, "accumulated sum changed sign");
            self.limbs[self.len] = carry;
            self.len += 1;
        }
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    fn integer(&self, negative: bool) -> Integer {
        let value = flint::nonnegative_from_limbs(&self.limbs[..self.len]);
        if negative {
            -value
        } else {
            value
        }
    }
}

// Terms of a small range accumulate one at a time with single-word products
// on fixed limb arrays: appending term k to (P, Q, T) gives P' = P p(k),
// Q' = Q q(k) and T' = T q(k) +- P' (A k + B). T keeps the sign of its first
// term, since q(k) / p(k) exceeds 10^14 and A k + B grows slowly, so each
// step only adds to or subtracts from its magnitude.
fn accumulate(
    lo: usize,
    hi: usize,
    sieve: &Sieve,
    p_factors: &mut FactorBuf,
    q_factors: &mut Option<FactorBuf>,
    need_p: bool,
) -> Pqt {
    const ODD_CONSTANT: u64 = C3_OVER_24 >> Q_SHIFT;
    debug_assert!(hi - lo <= ACCUMULATE_TERMS);
    let mut p = Limbs::new(1);
    let mut q = Limbs::new(1);
    let mut t = Limbs::new(0);
    let mut q_shift = 0;
    let negative = lo % 2 == 1;
    for k in lo..hi {
        if k == 0 {
            t = Limbs::new(B);
            continue;
        }
        let parts = [6 * k - 5, 2 * k - 1, 6 * k - 1];
        // The last term's P factors only matter when the caller keeps P.
        if need_p || k + 1 != hi {
            for factor in parts {
                sieve.factor_into(factor, 1, CANCEL_PRIME_LIMIT, p_factors);
            }
        }
        let twos = k.trailing_zeros() as usize;
        let odd = (k >> twos) as u64;
        if let Some(q_factors) = q_factors {
            sieve.factor_into(odd as usize, 3, CANCEL_PRIME_LIMIT, q_factors);
        }
        let shift = Q_SHIFT as usize + 3 * twos;
        let q_term = [odd, odd, odd, ODD_CONSTANT];
        if k > lo {
            t.mul_all(&q_term);
            t.shl(shift);
        }
        p.mul_all(&parts.map(|part| part as u64));
        let subtract = k % 2 == 1;
        t.add_mul(&p, A * k as u64 + B, subtract != negative);
        q.mul_all(&q_term);
        q_shift += shift;
    }
    Pqt {
        p: p.integer(false),
        q_odd: q.integer(false),
        q_shift,
        t: t.integer(negative),
    }
}

// Ranges this short accumulate term by term; longer ones merge halves.
const ACCUMULATE_TERMS: usize = 8;
// Factor lists are collected per block of this many terms.
const BLOCK_TERMS: usize = 64;
// Common factors are cancelled only in ranges this short. Higher up, the exact
// divisions and the factor bookkeeping cost more CPU time than the smaller
// operands save, now that the large products run on the GPU.
const CANCEL_TERMS: usize = 2048;
const CANCEL_PRIME_LIMIT: usize = 4096;

fn split_small(
    lo: usize,
    hi: usize,
    sieve: &Sieve,
    p_factors: &mut FactorBuf,
    q_factors: &mut Option<FactorBuf>,
    need_p: bool,
) -> Pqt {
    if hi - lo <= ACCUMULATE_TERMS {
        return accumulate(lo, hi, sieve, p_factors, q_factors, need_p);
    }
    let mid = lo + (hi - lo) / 2;
    let left = split_small(lo, mid, sieve, p_factors, q_factors, true);
    let right = split_small(mid, hi, sieve, p_factors, q_factors, need_p);
    combine(left, right, need_p, 1)
}

fn split(lo: usize, hi: usize, sieve: &Sieve, need_p: bool) -> Factored {
    if hi - lo <= BLOCK_TERMS {
        let mut p = FactorBuf::with_capacity(2 * (hi - lo));
        // The leftmost ranges are never used as a right operand.
        let mut q = (lo != 0).then(|| FactorBuf::with_capacity(2 * (hi - lo)));
        let value = split_small(lo, hi, sieve, &mut p, &mut q, need_p);
        let p = p.finish();
        let q = match q {
            Some(mut qb) => {
                qb.add_q_constant(hi - lo);
                qb.finish()
            }
            None => Vec::new(),
        };
        return Factored { value, p, q };
    }
    let mid = lo + (hi - lo) / 2;
    let left = split(lo, mid, sieve, true);
    let right = split(mid, hi, sieve, need_p);
    merge(left, right, lo, hi, need_p, 1)
}

#[inline]
fn apply_divisor(p: &mut Integer, q: &mut Integer, divisor: Divisor) {
    match divisor {
        Divisor::One => {}
        Divisor::Word(w) => {
            #[allow(clippy::useless_conversion)]
            let max_ulong = u64::from(std::os::raw::c_ulong::MAX);
            if w <= max_ulong {
                let u = w as std::os::raw::c_ulong;
                unsafe {
                    gmp::mpz_divexact_ui(p.as_raw_mut(), p.as_raw(), u);
                    gmp::mpz_divexact_ui(q.as_raw_mut(), q.as_raw(), u);
                }
            } else {
                let d = Integer::from(w);
                p.div_exact_mut(&d);
                q.div_exact_mut(&d);
            }
        }
        Divisor::Big(d) => {
            p.div_exact_mut(&d);
            q.div_exact_mut(&d);
        }
    }
}

// Cancels common factors in short ranges, then combines the two halves of
// [lo, hi).
fn merge(
    mut left: Factored,
    mut right: Factored,
    lo: usize,
    hi: usize,
    need_p: bool,
    workers: usize,
) -> Factored {
    let keep_lists = 2 * (hi - lo) <= CANCEL_TERMS;
    if hi - lo <= CANCEL_TERMS {
        let divisor = factors::cancel(&mut left.p, &mut right.q, keep_lists);
        apply_divisor(&mut left.value.p, &mut right.value.q_odd, divisor);
    }
    // Only a parent short enough to cancel uses the lists, so do not merge
    // them up the tree only to drop them there.
    let p_list = if need_p && keep_lists {
        factors::merge(&left.p, &right.p)
    } else {
        Vec::new()
    };
    let q_list = if lo > 0 && keep_lists {
        factors::merge(&left.q, &right.q)
    } else {
        Vec::new()
    };
    Factored {
        value: combine(left.value, right.value, need_p, workers),
        p: p_list,
        q: q_list,
    }
}

// Splits [lo, hi) so both halves carry about the same number of bits. Term
// k contributes about 3 log2(k) bits to each of P, Q and T plus constants, so
// later ranges cost more per term.
fn balanced_mid(lo: usize, hi: usize) -> usize {
    // Integral of log2(t) + 18, the per-term weight relative to the
    // constant bits of p(k), q(k) and A k + B.
    let cost = |x: f64| x * (x.max(1.0).log2() - std::f64::consts::LOG2_E) + 18.0 * x;
    let (a, b) = (cost(lo as f64), cost(hi as f64));
    let target = (a + b) / 2.0;
    let (mut l, mut h) = (lo, hi);
    while h - l > 1 {
        let m = l + (h - l) / 2;
        if cost(m as f64) < target {
            l = m;
        } else {
            h = m;
        }
    }
    l.clamp(lo + 1, hi - 1)
}

fn combine(left: Pqt, right: Pqt, need_p: bool, workers: usize) -> Pqt {
    let q_shift = left.q_shift + right.q_shift;
    if let Some((t, p, q_odd)) = flint::merge_on_gpu(
        &left.t,
        right.q_shift,
        &right.q_odd,
        &left.p,
        &right.t,
        need_p.then_some(&right.p),
        &left.q_odd,
        workers,
    ) {
        return Pqt {
            p,
            q_odd,
            q_shift,
            t,
        };
    }
    // Merges near the root may use several threads for separate products.
    if workers == 1 {
        if let Some((t, p, q_odd)) = flint::merge_on_cpu(
            &left.t,
            right.q_shift,
            &right.q_odd,
            &left.p,
            &right.t,
            need_p.then_some(&right.p),
            &left.q_odd,
        ) {
            return Pqt {
                p,
                q_odd,
                q_shift,
                t,
            };
        }
    }
    let max_bits = left
        .t
        .as_limbs()
        .len()
        .max(right.q_odd.as_limbs().len())
        .max(left.p.as_limbs().len())
        .max(right.t.as_limbs().len())
        * 64;
    let t = if workers == 1 && max_bits < 50_000 {
        flint::combine_small_t(&left.t, right.q_shift, &right.q_odd, &left.p, &right.t)
    } else {
        let mut t = flint::multiply_with_workers(&left.t, &right.q_odd, workers);
        t <<= right.q_shift;
        t += flint::multiply_with_workers(&left.p, &right.t, workers);
        t
    };
    let p = if need_p {
        flint::multiply_with_workers(&left.p, &right.p, workers)
    } else {
        Integer::new()
    };
    let q_odd = flint::multiply_with_workers(&left.q_odd, &right.q_odd, workers);
    Pqt {
        p,
        q_odd,
        q_shift,
        t,
    }
}

fn combine_batch(pairs: Vec<(Pqt, Pqt, bool)>) -> Vec<Pqt> {
    let inputs: Vec<_> = pairs
        .iter()
        .map(|(l, r, need_p)| flint::MergeInput {
            t1: &l.t,
            shift: r.q_shift,
            q2: &r.q_odd,
            p1: &l.p,
            t2: &r.t,
            p2: need_p.then_some(&r.p),
            q1: &l.q_odd,
        })
        .collect();
    let gpu_res = flint::merge_batch_on_gpu(&inputs);
    pairs
        .into_iter()
        .zip(gpu_res)
        .map(|((l, r, need_p), res)| match res {
            Some((t, p, q_odd)) => Pqt {
                p,
                q_odd,
                q_shift: l.q_shift + r.q_shift,
                t,
            },
            None => combine(l, r, need_p, 1),
        })
        .collect()
}

fn split_chunk(lo: usize, hi: usize, sieve: &Sieve, need_p: bool) -> Factored {
    if !crate::gpu::started() || hi - lo <= CANCEL_TERMS {
        return split(lo, hi, sieve, need_p);
    }
    let leaf_max = (CANCEL_TERMS / 4).max(BLOCK_TERMS);
    let mut ranges = vec![(lo, hi)];
    while ranges.len() < 256 && ranges.iter().any(|&(a, b)| b - a > leaf_max) {
        let mut next = Vec::with_capacity(ranges.len() * 2);
        for (a, b) in ranges {
            let m = a + (b - a) / 2;
            next.push((a, m));
            next.push((m, b));
        }
        ranges = next;
    }
    let n_leaves = ranges.len();
    let mut factored: Vec<Factored> = ranges
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| split(a, b, sieve, need_p || i + 1 < n_leaves))
        .collect();
    // Run any levels that still need cancellation (<= CANCEL_TERMS) using batched GPU combines.
    let mut nodes: Vec<Pqt> = loop {
        let pairs_len = factored.len() / 2;
        let mut pairs = Vec::with_capacity(pairs_len);
        let mut next_ranges = Vec::with_capacity(pairs_len);
        let mut next_lists: Vec<(Vec<Factor>, Vec<Factor>)> = Vec::with_capacity(pairs_len);
        let mut any_keep = false;
        let mut iter = factored.into_iter();
        for j in 0..pairs_len {
            let mut l = iter.next().unwrap();
            let mut r = iter.next().unwrap();
            let plo = ranges[2 * j].0;
            let phi = ranges[2 * j + 1].1;
            let span = phi - plo;
            let keep_lists = 2 * span <= CANCEL_TERMS;
            let p_needed = need_p || j + 1 < pairs_len;
            if span <= CANCEL_TERMS {
                let divisor = factors::cancel(&mut l.p, &mut r.q, keep_lists);
                apply_divisor(&mut l.value.p, &mut r.value.q_odd, divisor);
                if keep_lists {
                    any_keep = true;
                    let np = if p_needed {
                        factors::merge(&l.p, &r.p)
                    } else {
                        Vec::new()
                    };
                    let nq = if plo > 0 {
                        factors::merge(&l.q, &r.q)
                    } else {
                        Vec::new()
                    };
                    next_lists.push((np, nq));
                } else {
                    next_lists.push((Vec::new(), Vec::new()));
                }
            } else {
                next_lists.push((Vec::new(), Vec::new()));
            }
            next_ranges.push((plo, phi));
            pairs.push((l.value, r.value, p_needed));
        }
        let combined = if pairs.len() >= 2 {
            combine_batch(pairs)
        } else {
            pairs
                .into_iter()
                .map(|(l, r, np)| combine(l, r, np, 1))
                .collect()
        };
        if !any_keep || combined.len() == 1 {
            break combined;
        }
        ranges = next_ranges;
        factored = combined
            .into_iter()
            .zip(next_lists)
            .map(|(value, (p, q))| Factored { value, p, q })
            .collect();
    };
    while nodes.len() > 1 {
        let pairs_len = nodes.len() / 2;
        let mut pairs = Vec::with_capacity(pairs_len);
        let mut iter = nodes.into_iter();
        for j in 0..pairs_len {
            let l = iter.next().unwrap();
            let r = iter.next().unwrap();
            pairs.push((l, r, need_p || j + 1 < pairs_len));
        }
        if pairs.len() >= 2 {
            nodes = combine_batch(pairs);
        } else {
            nodes = pairs
                .into_iter()
                .map(|(l, r, np)| combine(l, r, np, 1))
                .collect();
        }
    }
    Factored {
        value: nodes.pop().unwrap(),
        p: Vec::new(),
        q: Vec::new(),
    }
}

// Chunks per thread in the series. Threads take chunks in order, so a thread
// slowed by an efficiency core or other load takes fewer of them instead of
// holding up the merges above its share, as a fixed subtree per thread would.
const CHUNKS_PER_THREAD: usize = 8;
// Chunks keep at least this many terms; shorter ones would cost more to
// schedule and merge across threads than they gain in balance.
const MIN_CHUNK_TERMS: usize = 2048;

// Sums the series over [0, limit) on `workers` threads. The range is cut into
// chunks of about equal cost, the leaves of a binary tree whose inner nodes
// merge their two halves; whichever thread finishes the second half of a node
// merges it.
fn split_parallel(limit: usize, workers: usize, sieve: &Sieve) -> Pqt {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    let gpu = crate::gpu::started();
    let threads = if gpu {
        workers.max(1) + 4
    } else {
        workers.max(1)
    };
    let min_chunk = if gpu { 65_536 } else { MIN_CHUNK_TERMS };
    let mut chunks = (threads * CHUNKS_PER_THREAD).next_power_of_two();
    while chunks > 1 && limit / chunks < min_chunk {
        chunks /= 2;
    }
    if gpu && chunks < workers.max(1).next_power_of_two() && limit / (chunks * 2) >= MIN_CHUNK_TERMS
    {
        chunks = (limit / MIN_CHUNK_TERMS)
            .min(workers.max(1).next_power_of_two())
            .next_power_of_two()
            .max(1);
        while chunks > 1 && limit / chunks < MIN_CHUNK_TERMS {
            chunks /= 2;
        }
    }
    let mut bounds = vec![0; chunks + 1];
    bounds[chunks] = limit;
    let mut step = chunks;
    while step > 1 {
        for start in (0..chunks).step_by(step) {
            bounds[start + step / 2] = balanced_mid(bounds[start], bounds[start + step]);
        }
        step /= 2;
    }
    // Node 1 is the root, node n has children 2n and 2n + 1, and nodes
    // chunks..2 chunks are the chunks in order.
    let range = |node: usize| {
        let depth = node.ilog2();
        let span = chunks >> depth;
        let first = (node - (1 << depth)) * span;
        (bounds[first], bounds[first + span], depth)
    };
    // The root needs no P, and neither does the right half of any node that
    // needs none.
    let need_p = |node: usize| !(node + 1).is_power_of_two();
    let pending: Vec<Mutex<Option<Factored>>> = (0..chunks).map(|_| Mutex::new(None)).collect();
    let root = Mutex::new(None);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..threads.min(chunks) {
            scope.spawn(|| {
                loop {
                    let chunk = next.fetch_add(1, Ordering::Relaxed);
                    if chunk >= chunks {
                        break;
                    }
                    let mut node = chunks + chunk;
                    let (lo, hi, _) = range(node);
                    let mut value = split_chunk(lo, hi, sieve, need_p(node));
                    let merged = loop {
                        if node == 1 {
                            break Some(value.value);
                        }
                        let parent = node / 2;
                        let mut slot = pending[parent].lock().unwrap();
                        let Some(sibling) = slot.take() else {
                            *slot = Some(value);
                            break None;
                        };
                        drop(slot);
                        let (left, right) = if node.is_multiple_of(2) {
                            (value, sibling)
                        } else {
                            (sibling, value)
                        };
                        let (lo, hi, depth) = range(parent);
                        // Few merges run at once near the root, so their CPU
                        // products may use more threads.
                        let flint_workers = (workers >> depth).max(1);
                        value = merge(left, right, lo, hi, need_p(parent), flint_workers);
                        node = parent;
                    };
                    if merged.is_some() {
                        *root.lock().unwrap() = merged;
                    }
                }
                flint::end_thread();
            });
        }
    });
    let series = root.into_inner().unwrap();
    series.expect("series tree was not merged to its root")
}

pub fn pi_fixed(scale: usize, bits: usize, workers: usize) -> (Integer, usize, usize) {
    // The extra terms put the series tail below one binary ulp.
    let limit = (scale as f64 / 14.181).ceil() as usize + 2;
    let split = |workers: usize| {
        let sieve = Sieve::new_with_limit(6 * (limit - 1) - 1, CANCEL_PRIME_LIMIT, workers);
        split_parallel(limit, workers, &sieve)
    };
    let sqrt = || {
        let start = Instant::now();
        let root = flint::sqrt_10005(bits, workers);
        if env::var_os("PI_CALC_PROFILE").is_some() {
            eprintln!("profile: square root {:?}", start.elapsed());
        }
        root
    };
    let split_start = Instant::now();
    let (series, root) = if bits >= 330_000 && workers > 1 {
        thread::scope(|scope| {
            let root = scope.spawn(|| {
                let root = sqrt();
                flint::end_thread();
                root
            });
            (split(workers - 1), root.join().unwrap())
        })
    } else {
        (split(workers), sqrt())
    };
    if env::var_os("PI_CALC_PROFILE").is_some() {
        eprintln!("profile: binary splitting {:?}", split_start.elapsed());
    }

    let mut t = series.t;
    let length = t.as_limbs().len();
    let keep = bits / 64 + 3;
    // Three limbs beyond the output precision are enough: truncating both
    // operands by the same power of two changes the quotient by far less
    // than the fixed-point errors already bounded by the guard digits.
    let cut = length.saturating_sub(keep);
    let q = if cut > 0 {
        t = flint::drop_low_limbs(&t, cut);
        let cut_bits = cut * 64;
        if cut_bits >= series.q_shift {
            Integer::from(&series.q_odd >> (cut_bits - series.q_shift))
        } else {
            series.q_odd << (series.q_shift - cut_bits)
        }
    } else {
        series.q_odd << series.q_shift
    };
    let divide_start = Instant::now();
    let pi = if flint::gpu_division() && t > 0 {
        // The reciprocal of T and the numerator 426880 * root * Q run side
        // by side on the GPU; their bit lengths bound the quotient. On the
        // CPU the numerator takes several times as long and slows the
        // reciprocal's own CPU work.
        let numerator_bits = root.significant_bits_64() + 19 + q.significant_bits_64();
        let quotient_bits = numerator_bits - t.significant_bits_64() + 2;
        // Scale here: growing root in place as a fresh thread's first
        // allocation trips mimalloc's uninitialized thread heap.
        let root = root * 426880u32;
        let (numerator, reciprocal) = thread::scope(|scope| {
            let numerator = scope.spawn(|| {
                let value = flint::multiply(&root, &q);
                flint::end_thread();
                value
            });
            let reciprocal = flint::reciprocal_for(&t, quotient_bits);
            (
                numerator.join().expect("numerator thread panicked"),
                reciprocal,
            )
        });
        flint::quotient(&numerator, &t, &reciprocal)
    } else {
        let mut pi = root * 426880u32;
        pi = flint::multiply(&pi, &q);
        flint::divide(&pi, &t)
    };
    if env::var_os("PI_CALC_PROFILE").is_some() {
        eprintln!("profile: final division {:?}", divide_start.elapsed());
    }
    (pi, bits, limit)
}
