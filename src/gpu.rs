//! Large integer multiplication on Apple GPUs through Metal.
//!
//! The kernels in `gpu/ntt.metal` multiply with number-theoretic transforms
//! over three primes; `gpu/metal.m` owns the device, pipelines and buffers.
//! Everywhere else, and whenever the GPU is unavailable, `multiply` declines
//! and the caller falls back to FLINT on the CPU.

#[cfg(target_os = "macos")]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    unsafe extern "C" {
        fn pigpu_init(source: *const u8, len: usize) -> i32;
        fn pigpu_mul(out: *mut u64, a: *const u64, an: usize, b: *const u64, bn: usize) -> i32;
        fn pigpu_reserve(limbs: u64);
    }

    const SOURCE: &str = include_str!("gpu/ntt.metal");
    static INIT: OnceLock<bool> = OnceLock::new();
    static READY: AtomicBool = AtomicBool::new(false);
    static STARTED: AtomicBool = AtomicBool::new(false);

    /// Sets up the GPU on a background thread, then prepares buffers for
    /// products of up to `limbs` limbs in all.
    pub fn start(limbs: usize) {
        STARTED.store(true, Ordering::Release);
        std::thread::spawn(move || {
            if init() {
                reserve(limbs);
            }
        });
    }

    /// Blocks until setup begun by `start` finishes and returns whether the
    /// GPU is ready; returns false at once if setup was never started.
    pub fn wait() -> bool {
        STARTED.load(Ordering::Acquire) && init()
    }

    /// Compiles the kernels; blocks until done. Safe to call from any thread.
    /// `PI_CALC_NO_GPU` disables the GPU.
    pub fn init() -> bool {
        *INIT.get_or_init(|| {
            let ok = std::env::var_os("PI_CALC_NO_GPU").is_none()
                && unsafe { pigpu_init(SOURCE.as_ptr(), SOURCE.len()) } == 0;
            READY.store(ok, Ordering::Release);
            ok
        })
    }

    // Prepares buffers for products of up to `limbs` limbs; blocks until done.
    fn reserve(limbs: usize) {
        if ready() {
            unsafe { pigpu_reserve(limbs as u64) }
        }
    }

    /// Whether init has finished successfully, without waiting for it.
    pub fn ready() -> bool {
        READY.load(Ordering::Acquire)
    }

    /// Writes a * b into out (a.len() + b.len() limbs). Passing the same
    /// slice twice squares. Returns false when the GPU cannot take this
    /// product; out is then unspecified.
    pub fn multiply(out: &mut [u64], a: &[u64], b: &[u64]) -> bool {
        assert_eq!(out.len(), a.len() + b.len());
        ready()
            && unsafe { pigpu_mul(out.as_mut_ptr(), a.as_ptr(), a.len(), b.as_ptr(), b.len()) == 0 }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    pub fn ready() -> bool {
        false
    }

    pub fn start(_limbs: usize) {}

    pub fn wait() -> bool {
        false
    }

    pub fn multiply(_out: &mut [u64], _a: &[u64], _b: &[u64]) -> bool {
        false
    }
}

#[cfg(all(test, target_os = "macos"))]
use imp::init;
pub use imp::{multiply, ready, start, wait};

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use rug::integer::Order;
    use rug::Integer;

    fn check(a: &Integer, b: &Integer) {
        let av = a.to_digits::<u64>(Order::Lsf);
        let bv = b.to_digits::<u64>(Order::Lsf);
        let mut out = vec![0u64; av.len() + bv.len()];
        let ok = if std::ptr::eq(a, b) {
            super::multiply(&mut out, &av, &av)
        } else {
            super::multiply(&mut out, &av, &bv)
        };
        assert!(ok, "GPU declined {} x {} limbs", av.len(), bv.len());
        let product = Integer::from_digits(&out, Order::Lsf);
        assert!(
            product == Integer::from(a * b),
            "{} x {} limbs",
            av.len(),
            bv.len()
        );
    }

    fn random(limbs: usize, seed: u64) -> Integer {
        let mut x = seed | 1;
        let digits: Vec<u64> = (0..limbs)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            })
            .collect();
        Integer::from_digits(&digits, Order::Lsf)
    }

    #[test]
    fn matches_gmp_across_transform_shapes() {
        if !super::init() {
            return;
        }
        // Lengths from one contiguous pass up to two strided passes, with
        // unbalanced operands and squares.
        for (i, &limbs) in [1usize, 3, 1000, 1025, 5000, 40_000, 300_000]
            .iter()
            .enumerate()
        {
            let a = random(limbs, 2 * i as u64 + 1);
            let b = random(limbs / 3 + 1, 2 * i as u64 + 2);
            check(&a, &b);
            check(&a, &a);
        }
    }

    #[test]
    fn carries_ripple_through_long_runs_of_ones() {
        if !super::init() {
            return;
        }
        for limbs in [1usize, 2048, 30_000, 300_000] {
            let bits = (limbs * 64) as u32;
            let ones = (Integer::from(1) << bits) - 1u32;
            let plus = (Integer::from(1) << bits) + 1u32;
            let sparse = (Integer::from(1) << (bits - 1)) + 1u32;
            check(&ones, &ones);
            check(&ones, &plus);
            check(&sparse, &ones);
            // A Newton step: d * floor(2^2n / d) is 2^2n minus a little.
            let d = random(limbs, 7) | (Integer::from(1) << (bits - 1));
            let x = (Integer::from(1) << (2 * bits)) / &d;
            check(&d, &x);
        }
    }
}
