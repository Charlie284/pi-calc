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

    use super::Merge;

    #[repr(C)]
    struct Operand {
        limbs: *const u64,
        len: usize,
    }

    impl From<&[u64]> for Operand {
        fn from(limbs: &[u64]) -> Self {
            Self {
                limbs: limbs.as_ptr(),
                len: limbs.len(),
            }
        }
    }

    unsafe extern "C" {
        fn pigpu_init(source: *const u8, len: usize) -> i32;
        fn pigpu_mul(out: *mut u64, a: *const u64, an: usize, b: *const u64, bn: usize) -> i32;
        fn pigpu_merge(
            t1: *const Operand,
            shift: u64,
            q2: *const Operand,
            p1: *const Operand,
            t2: *const Operand,
            p2: *const Operand,
            q1: *const Operand,
            subtract: i32,
            t: *mut u64,
            t_len: usize,
            p: *mut u64,
            p_len: usize,
            q: *mut u64,
            q_len: usize,
        ) -> i32;
        fn pigpu_reserve(limbs: u64);
        fn pigpu_prepare(b: *const u64, bn: usize, log_n: i32) -> *mut std::ffi::c_void;
        fn pigpu_release(prepared: *mut std::ffi::c_void);
        fn pigpu_mul_prepared(
            out: *mut u64,
            a: *const u64,
            an: usize,
            prepared: *mut std::ffi::c_void,
            bn: usize,
            log_n: i32,
        ) -> i32;
    }

    /// An operand transformed once and kept on the GPU, for products with
    /// other operands of up to the length it was prepared for.
    pub struct Prepared {
        handle: *mut std::ffi::c_void,
        len: usize,
        log_n: i32,
    }

    // The handle is a Metal buffer, which any thread may read.
    unsafe impl Send for Prepared {}
    unsafe impl Sync for Prepared {}

    impl Drop for Prepared {
        fn drop(&mut self) {
            unsafe { pigpu_release(self.handle) }
        }
    }

    /// Transforms b for products with operands of up to `other_len` limbs.
    pub fn prepare(b: &[u64], other_len: usize) -> Option<Prepared> {
        if !ready() || b.is_empty() {
            return None;
        }
        // The transform covers the 2 (a + b) - 1 coefficients of a product.
        let coefficients = 2 * (other_len + b.len()) - 1;
        let log_n = coefficients.next_power_of_two().trailing_zeros().max(12) as i32;
        let handle = unsafe { pigpu_prepare(b.as_ptr(), b.len(), log_n) };
        (!handle.is_null()).then_some(Prepared {
            handle,
            len: b.len(),
            log_n,
        })
    }

    /// Writes a times the prepared operand into out (a.len() + its length
    /// limbs). Returns false when the GPU cannot take this product.
    pub fn multiply_prepared(out: &mut [u64], a: &[u64], b: &Prepared) -> bool {
        assert_eq!(out.len(), a.len() + b.len);
        ready()
            && unsafe {
                pigpu_mul_prepared(
                    out.as_mut_ptr(),
                    a.as_ptr(),
                    a.len(),
                    b.handle,
                    b.len,
                    b.log_n,
                ) == 0
            }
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

    /// Computes one merge into t, p and q; see `Merge`. Returns false when
    /// the GPU cannot take it, or when a difference came out negative;
    /// the outputs are then unspecified.
    pub fn merge(m: &Merge, t: &mut [u64], p: &mut [u64], q: &mut [u64]) -> bool {
        let [t1, q2, p1, t2, p2, q1] = [m.t1, m.q2, m.p1, m.t2, m.p2, m.q1].map(Operand::from);
        ready()
            && unsafe {
                pigpu_merge(
                    &t1,
                    m.shift,
                    &q2,
                    &p1,
                    &t2,
                    &p2,
                    &q1,
                    i32::from(m.subtract),
                    t.as_mut_ptr(),
                    t.len(),
                    p.as_mut_ptr(),
                    p.len(),
                    q.as_mut_ptr(),
                    q.len(),
                ) == 0
            }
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

    pub fn merge(_m: &super::Merge, _t: &mut [u64], _p: &mut [u64], _q: &mut [u64]) -> bool {
        false
    }

    pub enum Prepared {}

    pub fn prepare(_b: &[u64], _other_len: usize) -> Option<Prepared> {
        None
    }

    pub fn multiply_prepared(_out: &mut [u64], _a: &[u64], b: &Prepared) -> bool {
        match *b {}
    }
}

/// The magnitudes of one binary-splitting merge: t = (t1 << shift) q2 + p1 t2,
/// or the difference when `subtract` is set, which must not be negative;
/// p = p1 p2, skipped when p2 is empty; and q = q1 q2. The outputs hold
/// t1 + ceil(shift / 64) + q2 + 1 or p1 + t2 + 1 limbs, whichever is more,
/// for t, and the sums of the operand lengths for p and q.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub struct Merge<'a> {
    pub t1: &'a [u64],
    pub shift: u64,
    pub q2: &'a [u64],
    pub p1: &'a [u64],
    pub t2: &'a [u64],
    pub p2: &'a [u64],
    pub q1: &'a [u64],
    pub subtract: bool,
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) use imp::init;
pub use imp::{merge, multiply, multiply_prepared, prepare, ready, start, wait, Prepared};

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
    fn prepared_operand_matches_gmp() {
        if !super::init() {
            return;
        }
        for (i, &(b_limbs, a_limbs)) in [(3000usize, 6000usize), (50_000, 100_000)]
            .iter()
            .enumerate()
        {
            let b = random(b_limbs, 11 + i as u64);
            let bv = b.to_digits::<u64>(Order::Lsf);
            let prepared = super::prepare(&bv, a_limbs).expect("GPU declined to prepare");
            // Operands up to the prepared length, including much shorter ones.
            for a_len in [a_limbs, a_limbs / 2, 7] {
                let a = random(a_len, 21 + a_len as u64);
                let av = a.to_digits::<u64>(Order::Lsf);
                let mut out = vec![0u64; av.len() + bv.len()];
                assert!(super::multiply_prepared(&mut out, &av, &prepared));
                let product = Integer::from_digits(&out, Order::Lsf);
                assert!(
                    product == Integer::from(&a * &b),
                    "{a_len} x {b_limbs} limbs"
                );
            }
            // A longer operand than prepared for is declined.
            let long = vec![1u64; 4 * a_limbs];
            let mut out = vec![0u64; long.len() + bv.len()];
            assert!(!super::multiply_prepared(&mut out, &long, &prepared));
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
