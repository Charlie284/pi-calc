use crate::{flint, gpu};
use gmp_mpfr_sys::gmp;
use rug::Integer;
use std::sync::Mutex;
use std::thread;

const FRACTION_GUARD_LIMBS: usize = 2;

#[derive(Clone, Copy)]
pub struct Conversion {
    chunk: usize,
    chunks: usize,
    levels: u32,
    chunk_limbs: usize,
}

impl Conversion {
    pub fn new(digits: usize, _workers: usize) -> Self {
        // Multiples of 64 keep every power-of-two shift e = P * chunk limb-aligned,
        // so multiplying by 5^e instead of 10^e needs no bit-shifting.
        let chunk = if digits <= 4_096 {
            digits.max(1)
        } else if digits <= 2_000_000 {
            2_048
        } else {
            4_096
        };
        let chunks = digits.div_ceil(chunk);
        let levels = if chunks <= 1 {
            0
        } else {
            (chunks - 1).ilog2() + 1
        };
        let chunk_limbs = (chunk as f64 * std::f64::consts::LOG2_10 / 64.0) as usize + 1;
        Self {
            chunk,
            chunks,
            levels,
            chunk_limbs,
        }
    }

    fn try_limbs_for(self, n_chunks: usize) -> Option<usize> {
        self.chunk_limbs
            .checked_mul(n_chunks)
            .and_then(|limbs| limbs.checked_add(FRACTION_GUARD_LIMBS))
    }

    fn limbs_for(self, n_chunks: usize) -> usize {
        self.try_limbs_for(n_chunks)
            .expect("digit count exceeds addressable precision")
    }

    pub fn try_fraction_bits(self) -> Option<usize> {
        64usize.checked_mul(self.try_limbs_for(self.chunks)?)
    }

    pub fn capacity(self) -> usize {
        self.chunk
            .checked_mul(self.chunks)
            .expect("digit count exceeds addressable precision")
    }

    pub fn powers(self) -> Powers {
        if self.levels == 0 {
            return Powers {
                values: Vec::new(),
                prepared: Vec::new(),
            };
        }
        let mut values = Vec::with_capacity(self.levels as usize);
        values.push(pow5(self.chunk));
        for _ in 1..self.levels {
            let last = &values[values.len() - 1];
            values.push(flint::multiply_with_workers(last, last, 1));
        }
        // Power j = 5^(chunk * 2^j) splits every node whose left half has
        // P = 2^j chunks (total chunks in P+1 .. min(2*P, self.chunks)).
        // Preparing a cyclic transform sized for max_m_limbs covers all of them.
        let prepared = values
            .iter()
            .enumerate()
            .map(|(j, value)| {
                let left = 1usize << j;
                let max_n = (2 * left).min(self.chunks);
                let e_limbs = (left * self.chunk) / 64;
                let max_m_limbs = self.limbs_for(max_n) - e_limbs;
                flint::prepare_cyclic(value, max_m_limbs)
            })
            .collect();
        Powers { values, prepared }
    }
}

/// Powers of five 5^(chunk * 2^j) for each level of the conversion, with their
/// cyclic GPU transforms where products run on the GPU.
pub struct Powers {
    values: Vec<Integer>,
    prepared: Vec<Option<gpu::Prepared>>,
}

fn pow5(exponent: usize) -> Integer {
    use rug::ops::Pow;
    if exponent < 65_536 {
        return Integer::from(5).pow(exponent as u32);
    }
    let half = pow5(exponent / 2);
    let square = flint::multiply_with_workers(&half, &half, 1);
    if exponent & 1 == 1 {
        square * 5usize
    } else {
        square
    }
}

fn small_pow5_limbs(exp: usize) -> &'static [u64] {
    use rug::ops::Pow;
    use std::sync::OnceLock;
    static P256: OnceLock<Vec<u64>> = OnceLock::new();
    static P512: OnceLock<Vec<u64>> = OnceLock::new();
    static P1024: OnceLock<Vec<u64>> = OnceLock::new();
    static P2048: OnceLock<Vec<u64>> = OnceLock::new();
    let slot = match exp {
        256 => &P256,
        512 => &P512,
        1024 => &P1024,
        2048 => &P2048,
        _ => unreachable!(),
    };
    slot.get_or_init(|| Integer::from(5).pow(exp as u32).as_limbs().to_vec())
}

// Writes `out` with the leading decimal digits of the fraction
// words[..limbs] / 2^(64 * limbs), recursively splitting power-of-two chunks
// >= 512 on stack arrays before running the basecase mpn_mul_1 loop on <= 256
// digits.
fn write_leaf_words(words_in: &[u64], limbs: usize, out: &mut [u8]) {
    if out.len() >= 512 && out.len() <= 4096 && out.len().is_power_of_two() {
        let half = out.len() / 2;
        let e_limbs = half / 64;
        let half_limbs =
            (half as f64 * std::f64::consts::LOG2_10 / 64.0) as usize + 1 + FRACTION_GUARD_LIMBS;
        let m_limbs = limbs - e_limbs;
        let rshift = m_limbs - half_limbs;
        let (out_up, out_lo) = out.split_at_mut(half);

        let up_start = limbs - half_limbs;
        let mut up_buf = [0u64; 128];
        if up_start < words_in.len() {
            let n = (words_in.len() - up_start).min(half_limbs);
            up_buf[..n].copy_from_slice(&words_in[up_start..up_start + n]);
        }
        write_leaf_words(&up_buf[..half_limbs], half_limbs, out_up);

        let a_len = m_limbs.min(words_in.len());
        let a = &words_in[..a_len];
        let a_used = a.len() - a.iter().rev().take_while(|&&w| w == 0).count();
        let p5 = small_pow5_limbs(half);
        let mut prod = [0u64; 320];
        let prod_len = a_used + p5.len();
        if a_used > 0 {
            flint::mul_limbs_into(&mut prod[..prod_len], &a[..a_used], p5);
        }
        let lo_slice = if rshift < prod_len {
            &prod[rshift..m_limbs.min(prod_len)]
        } else {
            &[]
        };
        write_leaf_words(lo_slice, half_limbs, out_lo);
        return;
    }

    const GROUP: usize = 19;
    const SCALE_19: u64 = 10_000_000_000_000_000_000;
    let mut stack = [0u64; 256];
    let mut heap = Vec::new();
    let words: &mut [u64] = if limbs <= stack.len() {
        &mut stack[..limbs]
    } else {
        heap.resize(limbs, 0);
        &mut heap[..limbs]
    };
    let copy_len = words_in.len().min(limbs);
    words[..copy_len].copy_from_slice(&words_in[..copy_len]);
    let mut low = 0;
    let total = out.len();
    for (index, group) in out.chunks_mut(GROUP).enumerate() {
        let scale = if group.len() == GROUP {
            SCALE_19
        } else {
            10u64.pow(group.len() as u32)
        };
        let ptr = words[low..].as_mut_ptr();
        let digits = unsafe { gmp::mpn_mul_1(ptr, ptr, (limbs - low) as _, scale) };
        write_group(digits, group);
        let remaining = total.saturating_sub((index + 1) * GROUP);
        // 213 / 4096 = 0.052002 > log2(10) / 64 = 0.051905.
        let keep = ((remaining * 213) >> 12) + 1 + FRACTION_GUARD_LIMBS;
        low = low.max(limbs.saturating_sub(keep));
    }
}

fn write_leaf(value: &Integer, limbs: usize, out: &mut [u8]) {
    write_leaf_words(value.as_limbs(), limbs, out);
}

// Writes value < 10^out.len() as exactly out.len() digits.
fn write_group(mut value: u64, out: &mut [u8]) {
    const PAIRS: &[u8; 200] = b"0001020304050607080910111213141516171819\
        2021222324252627282930313233343536373839\
        4041424344454647484950515253545556575859\
        6061626364656667686970717273747576777879\
        8081828384858687888990919293949596979899";
    if out.len() == 19 {
        // Split 19-digit u64 into 3 + 8 + 8 digits so all /100 and %100 run in u32.
        let hi_val = (value / 10_000_000_000_000_000) as u32;
        let rem16 = value % 10_000_000_000_000_000;
        let mut mid = (rem16 / 100_000_000) as u32;
        let mut lo = (rem16 % 100_000_000) as u32;
        out[0] = b'0' + (hi_val / 100) as u8;
        let p = (hi_val % 100) as usize * 2;
        out[1] = PAIRS[p];
        out[2] = PAIRS[p + 1];
        for pos in [9usize, 7, 5, 3] {
            let pair = (mid % 100) as usize * 2;
            mid /= 100;
            out[pos] = PAIRS[pair];
            out[pos + 1] = PAIRS[pair + 1];
        }
        for pos in [17usize, 15, 13, 11] {
            let pair = (lo % 100) as usize * 2;
            lo /= 100;
            out[pos] = PAIRS[pair];
            out[pos + 1] = PAIRS[pair + 1];
        }
        return;
    }
    let mut end = out.len();
    while end >= 2 {
        let pair = (value % 100) as usize * 2;
        value /= 100;
        out[end - 2..end].copy_from_slice(&PAIRS[pair..pair + 2]);
        end -= 2;
    }
    if end == 1 {
        out[0] = b'0' + value as u8;
    }
}

struct Task<'a> {
    fraction: Integer,
    n_chunks: usize,
    out: &'a mut [u8],
}

fn split_cpu_one(
    fraction: Integer,
    n_chunks: usize,
    conversion: Conversion,
    powers: &Powers,
    out: &mut [u8],
    workers: usize,
) {
    let limbs = conversion.limbs_for(n_chunks);
    if n_chunks == 1 {
        write_leaf(&fraction, limbs, out);
        return;
    }
    let level = (n_chunks - 1).ilog2() as usize;
    let left = 1usize << level;
    let right = n_chunks - left;
    let e_limbs = (left * conversion.chunk) / 64;
    let m_limbs = limbs - e_limbs;
    let rshift_limbs = conversion.chunk_limbs * left - e_limbs;
    let dropped_up = conversion.chunk_limbs * right;

    let upper = flint::drop_low_limbs(&fraction, dropped_up);
    let f_limbs = fraction.as_limbs();
    let a = flint::nonnegative_from_limbs(&f_limbs[..m_limbs.min(f_limbs.len())]);
    drop(fraction);
    let prod = flint::multiply_with_workers(&a, &powers.values[level], workers);
    drop(a);
    let pl = prod.as_limbs();
    let lower = flint::nonnegative_from_limbs(
        pl.get(rshift_limbs..m_limbs.min(pl.len()))
            .unwrap_or_default(),
    );
    drop(prod);

    let (out_up, out_lo) = out.split_at_mut(left * conversion.chunk);
    split_cpu_one(upper, left, conversion, powers, out_up, workers);
    split_cpu_one(lower, right, conversion, powers, out_lo, workers);
}

fn push_task<'a>(
    buckets: &mut [Vec<Task<'a>>],
    leaves: &mut Vec<Task<'a>>,
    fraction: Integer,
    n_chunks: usize,
    out: &'a mut [u8],
) {
    let task = Task {
        fraction,
        n_chunks,
        out,
    };
    if n_chunks == 1 {
        leaves.push(task);
    } else {
        let level = (n_chunks - 1).ilog2() as usize;
        buckets[level].push(task);
    }
}

pub fn convert(pi: &Integer, conversion: Conversion, powers: &Powers, workers: usize) -> String {
    let limbs = conversion.limbs_for(conversion.chunks);
    let fraction = flint::nonnegative_from_limbs(&pi.as_limbs()[..limbs.min(pi.as_limbs().len())]);
    let mut digits = vec![b'0'; conversion.capacity()];
    if conversion.chunks == 1 {
        write_leaf(&fraction, limbs, &mut digits);
        return String::from_utf8(digits).expect("decimal digits are ASCII");
    }

    let levels = conversion.levels as usize;
    let mut buckets: Vec<Vec<Task<'_>>> = (0..levels).map(|_| Vec::new()).collect();
    let mut leaves: Vec<Task<'_>> = Vec::new();
    push_task(
        &mut buckets,
        &mut leaves,
        fraction,
        conversion.chunks,
        &mut digits,
    );

    // Process top levels breadth-first so every GPU level runs all its nodes
    // in batched command buffers sharing one prepared transform of 5^e, and
    // CPU-only top levels split onto threads until every core has work.
    for level in (0..levels).rev() {
        let tasks = std::mem::take(&mut buckets[level]);
        if tasks.is_empty() {
            continue;
        }
        let left = 1usize << level;
        let e_limbs = (left * conversion.chunk) / 64;
        let rshift_limbs = conversion.chunk_limbs * left - e_limbs;

        if let Some(prepared) = powers.prepared[level].as_ref() {
            let gpu_inputs: Vec<(&[u64], usize, usize)> = tasks
                .iter()
                .map(|t| {
                    let t_limbs = conversion.limbs_for(t.n_chunks);
                    let m_limbs = t_limbs - e_limbs;
                    let lo_limbs = conversion.limbs_for(t.n_chunks - left);
                    debug_assert_eq!(rshift_limbs + lo_limbs, m_limbs);
                    let fl = t.fraction.as_limbs();
                    (&fl[..m_limbs.min(fl.len())], rshift_limbs, lo_limbs)
                })
                .collect();
            let (lowers, uppers) = thread::scope(|scope| {
                let up_handle = scope.spawn(|| {
                    tasks
                        .iter()
                        .map(|t| {
                            let right = t.n_chunks - left;
                            flint::drop_low_limbs(&t.fraction, conversion.chunk_limbs * right)
                        })
                        .collect::<Vec<_>>()
                });
                let lowers = flint::multiply_prepared_cyclic_batch(&gpu_inputs, prepared);
                (lowers, up_handle.join().unwrap())
            });
            if let Some(lowers) = lowers {
                for ((task, upper), lower) in tasks.into_iter().zip(uppers).zip(lowers) {
                    let right = task.n_chunks - left;
                    let (out_up, out_lo) = task.out.split_at_mut(left * conversion.chunk);
                    push_task(&mut buckets, &mut leaves, upper, left, out_up);
                    push_task(&mut buckets, &mut leaves, lower, right, out_lo);
                }
                continue;
            }
        }

        // Not handled on GPU: if we don't yet have enough tasks to keep all
        // CPU cores busy, split this level in parallel before handing off.
        if tasks.len() < workers && workers > 1 {
            let per_task = (workers / tasks.len()).max(1);
            let next: Vec<_> = thread::scope(|scope| {
                let handles: Vec<_> = tasks
                    .into_iter()
                    .map(|task| {
                        scope.spawn(move || {
                            let t_limbs = conversion.limbs_for(task.n_chunks);
                            let right = task.n_chunks - left;
                            let m_limbs = t_limbs - e_limbs;
                            let dropped_up = conversion.chunk_limbs * right;
                            let upper = flint::drop_low_limbs(&task.fraction, dropped_up);
                            let fl = task.fraction.as_limbs();
                            let a = flint::nonnegative_from_limbs(&fl[..m_limbs.min(fl.len())]);
                            drop(task.fraction);
                            let prod =
                                flint::multiply_with_workers(&a, &powers.values[level], per_task);
                            drop(a);
                            let pl = prod.as_limbs();
                            let lower = flint::nonnegative_from_limbs(
                                pl.get(rshift_limbs..m_limbs.min(pl.len()))
                                    .unwrap_or_default(),
                            );
                            drop(prod);
                            flint::end_thread();
                            let (out_up, out_lo) = task.out.split_at_mut(left * conversion.chunk);
                            (upper, left, out_up, lower, right, out_lo)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("conversion thread panicked"))
                    .collect()
            });
            for (upper, l, out_up, lower, r, out_lo) in next {
                push_task(&mut buckets, &mut leaves, upper, l, out_up);
                push_task(&mut buckets, &mut leaves, lower, r, out_lo);
            }
            continue;
        }

        // Put this level's tasks back and finish everything below on CPU cores.
        buckets[level] = tasks;
        break;
    }

    let mut remaining: Vec<Task<'_>> = leaves;
    for b in buckets {
        remaining.extend(b);
    }
    if !remaining.is_empty() {
        let n_threads = workers.max(1).min(remaining.len());
        if n_threads == 1 {
            for task in remaining {
                split_cpu_one(
                    task.fraction,
                    task.n_chunks,
                    conversion,
                    powers,
                    task.out,
                    1,
                );
            }
        } else {
            let queue = Mutex::new(remaining);
            thread::scope(|scope| {
                for _ in 0..n_threads {
                    scope.spawn(|| {
                        loop {
                            let Some(task) = queue.lock().unwrap().pop() else {
                                break;
                            };
                            split_cpu_one(
                                task.fraction,
                                task.n_chunks,
                                conversion,
                                powers,
                                task.out,
                                1,
                            );
                        }
                        flint::end_thread();
                    });
                }
            });
        }
    }

    String::from_utf8(digits).expect("decimal digits are ASCII")
}

#[cfg(test)]
mod tests {
    use super::Conversion;

    #[test]
    fn precision_is_not_truncated_at_u32_boundary() {
        let bits = Conversion::new(1_300_000_000, 1)
            .try_fraction_bits()
            .unwrap();
        assert!(bits > u32::MAX as usize);
    }

    #[test]
    fn leaf_digits_match_exact_conversion() {
        use rug::{ops::Pow, Integer};
        crate::flint::tests::use_mimalloc_once();
        let mut x = 0x2545f4914f6cdd1du64;
        for digits in [
            1usize, 18, 19, 20, 100, 512, 1_000, 1_024, 2_048, 4_096, 6_144,
        ] {
            let limbs = (digits as f64 * std::f64::consts::LOG2_10 / 64.0) as usize
                + 1
                + super::FRACTION_GUARD_LIMBS;
            let words: Vec<u64> = (0..limbs)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x
                })
                .collect();
            let value = Integer::from_digits(&words, rug::integer::Order::Lsf);
            let mut out = vec![0; digits];
            super::write_leaf(&value, limbs, &mut out);
            let exact: Integer = (value * Integer::from(10).pow(digits as u32)) >> (64 * limbs);
            let expected = format!("{exact:0>digits$}");
            assert_eq!(String::from_utf8(out).unwrap(), expected, "{digits} digits");
        }
    }
}
