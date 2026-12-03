use crate::{flint, gpu};
use rug::Integer;
use std::thread;

const FRACTION_GUARD_LIMBS: usize = 2;

#[derive(Clone, Copy)]
pub struct Conversion {
    chunk: usize,
    levels: u32,
    chunk_limbs: usize,
    // Levels at the top of the tree that split onto new threads; below them
    // each thread converts its subtree serially.
    spawn_levels: u32,
}

// Leaves are split until they hold at most this many digits. Each level is
// one round of products that mostly run on the GPU, while FLINT's string
// conversion of a leaf runs on one CPU thread.
const LEAF_DIGITS: usize = 12_288;

impl Conversion {
    pub fn new(digits: usize, workers: usize) -> Self {
        let spawn_levels = if workers <= 1 {
            0
        } else {
            workers.next_power_of_two().trailing_zeros()
        };
        let mut levels = spawn_levels + 1;
        while digits.div_ceil(1 << levels) > LEAF_DIGITS {
            levels += 1;
        }
        // Spawning a wide tree for tiny chunks costs more than formatting
        // them serially.
        while levels > 0 && digits.div_ceil(1 << levels) < 1_000 {
            levels -= 1;
        }
        let chunk = digits.div_ceil(1 << levels);
        let chunk_limbs = (chunk as f64 * std::f64::consts::LOG2_10 / 64.0) as usize + 1;
        Self {
            chunk,
            levels,
            chunk_limbs,
            spawn_levels,
        }
    }

    fn try_limbs(self, level: u32) -> Option<usize> {
        self.chunk_limbs
            .checked_shl(level)
            .and_then(|limbs| limbs.checked_add(FRACTION_GUARD_LIMBS))
    }

    pub fn limbs(self, level: u32) -> usize {
        self.try_limbs(level)
            .expect("digit count exceeds addressable precision")
    }

    pub fn try_fraction_bits(self) -> Option<usize> {
        64usize.checked_mul(self.try_limbs(self.levels)?)
    }

    pub fn capacity(self) -> usize {
        self.chunk
            .checked_shl(self.levels)
            .expect("digit count exceeds addressable precision")
    }

    pub fn powers(self) -> Powers {
        let mut values = vec![pow10(self.chunk)];
        for _ in 1..self.levels {
            let last = &values[values.len() - 1];
            values.push(flint::multiply_with_workers(last, last, 1));
        }
        // Power i multiplies every fraction at level i + 1, so its transform
        // is computed once rather than in each product.
        let prepared = values
            .iter()
            .enumerate()
            .map(|(i, value)| flint::prepare(value, self.limbs(i as u32 + 1)))
            .collect();
        Powers { values, prepared }
    }
}

/// The powers of ten that split each level of the conversion, with their GPU
/// transforms where the products run there.
pub struct Powers {
    values: Vec<Integer>,
    prepared: Vec<Option<gpu::Prepared>>,
}

impl Powers {
    fn multiply(&self, fraction: &Integer, index: usize, workers: usize) -> Integer {
        flint::multiply_prepared(
            fraction,
            &self.values[index],
            self.prepared[index].as_ref(),
            workers,
        )
    }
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

fn pow10(exponent: usize) -> Integer {
    pow5(exponent) << exponent
}

fn worker<T>(work: impl FnOnce() -> T) -> T {
    let value = work();
    flint::end_thread();
    value
}

fn join<L: Send, R: Send>(
    parallel: bool,
    left: impl FnOnce() -> L + Send,
    right: impl FnOnce() -> R + Send,
) -> (L, R) {
    if !parallel {
        return (left(), right());
    }
    thread::scope(|scope| {
        let left = scope.spawn(|| worker(left));
        let right = right();
        (left.join().expect("conversion thread panicked"), right)
    })
}

// Writes `out` with the leading decimal digits of a binary fraction. Each
// level multiplies once by a precomputed power of ten to separate the lower
// half of the digits; the two halves then convert independently. The buffer
// is prefilled with zeroes, so short converted integers leave leading zeroes.
fn write_fraction(
    fraction: Integer,
    level: u32,
    conversion: Conversion,
    powers: &Powers,
    out: &mut [u8],
    workers: usize,
) {
    let limbs = conversion.limbs(level);
    if level == 0 {
        let shifted = powers.multiply(&fraction, 0, workers);
        let digits = flint::decimal_string(&flint::drop_low_limbs(&shifted, limbs));
        let padding = out.len() - digits.len();
        out[padding..].copy_from_slice(digits.as_bytes());
        return;
    }

    let dropped = limbs - conversion.limbs(level - 1);
    let upper = flint::drop_low_limbs(&fraction, dropped);
    let shifted = powers.multiply(&fraction, level as usize - 1, workers);
    drop(fraction);
    let shifted_limbs = shifted.as_limbs();
    let lower = flint::nonnegative_from_limbs(
        shifted_limbs
            .get(dropped..limbs.min(shifted_limbs.len()))
            .unwrap_or_default(),
    );
    drop(shifted);
    flint::end_thread();

    let (out_upper, out_lower) = out.split_at_mut(out.len() / 2);
    let workers = (workers / 2).max(1);
    join(
        conversion.levels - level < conversion.spawn_levels,
        || write_fraction(upper, level - 1, conversion, powers, out_upper, workers),
        || write_fraction(lower, level - 1, conversion, powers, out_lower, workers),
    );
}

pub fn convert(pi: &Integer, conversion: Conversion, powers: &Powers, workers: usize) -> String {
    let limbs = conversion.limbs(conversion.levels);
    let fraction = flint::nonnegative_from_limbs(&pi.as_limbs()[..limbs.min(pi.as_limbs().len())]);
    let mut digits = vec![b'0'; conversion.capacity()];
    write_fraction(
        fraction,
        conversion.levels,
        conversion,
        powers,
        &mut digits,
        workers,
    );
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
}
