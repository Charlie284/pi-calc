use crate::factors::{self, Factor, Sieve};
use crate::flint;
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

// Terms of a small range accumulate one at a time with single-word in-place
// products: appending term k to (P, Q, T) gives P' = P p(k), Q' = Q q(k) and
// T' = T q(k) +- P' (A k + B), where p(k), q(k) and A k + B split into
// factors below 2^64. This avoids the allocations of a merge tree.
fn accumulate(
    lo: usize,
    hi: usize,
    sieve: &Sieve,
    p_factors: &mut Vec<Factor>,
    q_factors: &mut Option<Vec<Factor>>,
    need_p: bool,
) -> Pqt {
    const ODD_CONSTANT: u64 = C3_OVER_24 >> Q_SHIFT;
    let mut value = Pqt {
        p: Integer::from(1),
        q_odd: Integer::from(1),
        q_shift: 0,
        t: Integer::new(),
    };
    for k in lo..hi {
        if k == 0 {
            value.t = Integer::from(B);
            continue;
        }
        let parts = [6 * k - 5, 2 * k - 1, 6 * k - 1];
        // The last term's P factors only matter when the caller keeps P.
        if need_p || k + 1 != hi {
            for factor in parts {
                sieve.factor(factor, 1, CANCEL_PRIME_LIMIT, p_factors);
            }
        }
        let twos = k.trailing_zeros() as usize;
        let odd = k >> twos;
        if let Some(q_factors) = q_factors {
            sieve.factor(odd, 3, CANCEL_PRIME_LIMIT, q_factors);
        }
        let shift = Q_SHIFT as usize + 3 * twos;
        if k > lo {
            value.t *= odd as u64;
            value.t *= odd as u64;
            value.t *= odd as u64;
            value.t *= ODD_CONSTANT;
            value.t <<= shift;
        }
        // (6k-5)(6k-1) fits one word below about 7e8 terms.
        match (parts[0] as u64).checked_mul(parts[2] as u64) {
            Some(outer) => value.p *= outer,
            None => {
                value.p *= parts[0] as u64;
                value.p *= parts[2] as u64;
            }
        }
        value.p *= parts[1] as u64;
        let linear = A * k as u64 + B;
        if k % 2 == 1 {
            value.t -= &value.p * linear;
        } else {
            value.t += &value.p * linear;
        }
        value.q_odd *= odd as u64;
        value.q_odd *= odd as u64;
        value.q_odd *= odd as u64;
        value.q_odd *= ODD_CONSTANT;
        value.q_shift += shift;
    }
    value
}

// Ranges this short accumulate term by term; longer ones merge halves.
const ACCUMULATE_TERMS: usize = 8;
// Factor lists are collected per block of this many terms.
const BLOCK_TERMS: usize = 64;
// Common factors are cancelled only in ranges this short. Higher up, the exact
// divisions and the factor bookkeeping cost more CPU time than the smaller
// operands save, now that the large products run on the GPU.
const CANCEL_TERMS: usize = 2048;
// Only primes up to this bound are tracked for cancellation. A larger prime
// rarely divides both a left P and a right Q within such short ranges, and
// tracking every prime costs about a tenth of the series' CPU time.
const CANCEL_PRIME_LIMIT: usize = 4096;

fn split_small(
    lo: usize,
    hi: usize,
    sieve: &Sieve,
    p_factors: &mut Vec<Factor>,
    q_factors: &mut Option<Vec<Factor>>,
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
        let mut p = Vec::with_capacity(4 * (hi - lo));
        // The leftmost ranges are never used as a right operand.
        let mut q = (lo != 0).then(|| Vec::with_capacity(7 * (hi - lo)));
        let value = split_small(lo, hi, sieve, &mut p, &mut q, need_p);
        factors::sort_and_collect(&mut p);
        let mut q = q.unwrap_or_default();
        if lo != 0 {
            factors::add_q_constant(&mut q, hi - lo);
            factors::sort_and_collect(&mut q);
        }
        return Factored { value, p, q };
    }
    let mid = lo + (hi - lo) / 2;
    let left = split(lo, mid, sieve, true);
    let right = split(mid, hi, sieve, need_p);
    merge(left, right, lo, hi, need_p, 1)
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
    if hi - lo <= CANCEL_TERMS {
        let divisor = factors::cancel(&mut left.p, &mut right.q);
        if divisor != 1 {
            left.value.p.div_exact_mut(&divisor);
            right.value.q_odd.div_exact_mut(&divisor);
        }
    }
    // Only a parent short enough to cancel uses the lists, so do not merge
    // them up the tree only to drop them there.
    let keep_lists = 2 * (hi - lo) <= CANCEL_TERMS;
    Factored {
        value: combine(left.value, right.value, need_p, workers),
        p: if need_p && keep_lists {
            factors::merge(&left.p, &right.p)
        } else {
            Vec::new()
        },
        q: if lo > 0 && keep_lists {
            factors::merge(&left.q, &right.q)
        } else {
            Vec::new()
        },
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
    ) {
        return Pqt {
            p,
            q_odd,
            q_shift,
            t,
        };
    }
    let mut t = flint::multiply_with_workers(&left.t, &right.q_odd, workers);
    t <<= right.q_shift;
    t += flint::multiply_with_workers(&left.p, &right.t, workers);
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

// Chunks per thread in the series. Threads take chunks in order, so a thread
// slowed by an efficiency core or other load takes fewer of them instead of
// holding up the merges above its share, as a fixed subtree per thread would.
const CHUNKS_PER_THREAD: usize = 16;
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

    // One thread per core: extra threads gain no balance over the chunks and
    // starve the other work that starts alongside the series, such as GPU
    // setup, which the square root then waits on.
    let threads = workers.max(1);
    let mut chunks = (threads * CHUNKS_PER_THREAD).next_power_of_two();
    while chunks > 1 && limit / chunks < MIN_CHUNK_TERMS {
        chunks /= 2;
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
                    let mut value = split(lo, hi, sieve, need_p(node));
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
        let sieve = Sieve::new(6 * (limit - 1) - 1, workers);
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

    let mut q = series.q_odd;
    q <<= series.q_shift;
    let mut t = series.t;
    let length = t.as_limbs().len();
    let keep = bits / 64 + 3;
    // Three limbs beyond the output precision are enough: truncating both
    // operands by the same power of two changes the quotient by far less
    // than the fixed-point errors already bounded by the guard digits.
    if length > keep {
        let cut = length - keep;
        q = flint::drop_low_limbs(&q, cut);
        t = flint::drop_low_limbs(&t, cut);
    }
    let divide_start = Instant::now();
    let pi = if flint::gpu_division() && t > 0 {
        // The reciprocal of T runs on the GPU while the CPU forms the
        // numerator 426880 * root * Q; their bit lengths bound the quotient.
        let numerator_bits = root.significant_bits_64() + 19 + q.significant_bits_64();
        let quotient_bits = numerator_bits - t.significant_bits_64() + 2;
        // Scale here: growing root in place as a fresh thread's first
        // allocation trips mimalloc's uninitialized thread heap.
        let root = root * 426880u32;
        let (numerator, reciprocal) = thread::scope(|scope| {
            let numerator = scope.spawn(|| {
                let value = flint::multiply_cpu(&root, &q, workers);
                flint::end_thread();
                value
            });
            let reciprocal = flint::reciprocal_for(&t, quotient_bits);
            (
                numerator.join().expect("numerator thread panicked"),
                reciprocal,
            )
        });
        flint::quotient(&numerator, &reciprocal)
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
