use libmimalloc_sys as mi;
use rug::integer::IntegerExt64;
use rug::Integer;
use std::ffi::{c_void, CStr};
use std::os::raw::{c_char, c_int, c_long};

#[repr(C)]
struct MpzRaw {
    alloc: c_int,
    size: c_int,
    limbs: *mut flint3_sys::ulong,
}

unsafe extern "C" {
    fn fmpz_set_mpz(f: *mut flint3_sys::fmpz, x: *const c_void);
    fn fmpz_get_mpz(x: *mut c_void, f: *const flint3_sys::fmpz);
    fn flint_mpn_get_str(
        res: *mut c_char,
        base: c_int,
        x: *const flint3_sys::ulong,
        xn: c_long,
        negative: c_int,
    ) -> *mut c_char;
    fn _flint_mpn_mul(
        r: *mut flint3_sys::ulong,
        x: *const flint3_sys::ulong,
        xn: c_long,
        y: *const flint3_sys::ulong,
        yn: c_long,
    ) -> flint3_sys::ulong;
    fn _flint_mpn_sqr(
        r: *mut flint3_sys::ulong,
        x: *const flint3_sys::ulong,
        n: c_long,
    ) -> flint3_sys::ulong;
}

struct Fmpz(flint3_sys::fmpz_t);

impl Fmpz {
    fn new() -> Self {
        let mut inner: flint3_sys::fmpz_t = [0];
        unsafe { flint3_sys::fmpz_init(inner.as_mut_ptr()) };
        Self(inner)
    }

    fn from_integer(value: &Integer) -> Self {
        let mut out = Self::new();
        unsafe { fmpz_set_mpz(out.0.as_mut_ptr(), value.as_raw().cast()) };
        out
    }

    fn to_integer(&self) -> Integer {
        let mut out = Integer::new();
        unsafe { fmpz_get_mpz(out.as_raw_mut().cast(), self.0.as_ptr()) };
        out
    }
}

impl Drop for Fmpz {
    fn drop(&mut self) {
        unsafe { flint3_sys::fmpz_clear(self.0.as_mut_ptr()) };
    }
}

unsafe extern "C" fn mi_calloc_compat(count: usize, size: usize) -> *mut c_void {
    match count.checked_mul(size) {
        Some(bytes) => mi::mi_zalloc(bytes),
        None => std::process::abort(),
    }
}

unsafe extern "C" fn mi_aligned_alloc_compat(alignment: usize, size: usize) -> *mut c_void {
    mi::mi_malloc_aligned(size, alignment)
}

extern "C" fn gmp_alloc(size: usize) -> *mut c_void {
    let ptr = unsafe { mi::mi_malloc(size) };
    if ptr.is_null() {
        std::process::abort();
    }
    ptr
}

unsafe extern "C" fn gmp_realloc(ptr: *mut c_void, _old: usize, new: usize) -> *mut c_void {
    let ptr = unsafe { mi::mi_realloc(ptr, new) };
    if ptr.is_null() {
        std::process::abort();
    }
    ptr
}

unsafe extern "C" fn gmp_free(ptr: *mut c_void, _size: usize) {
    unsafe { mi::mi_free(ptr) }
}

// mimalloc's mi_option_purge_delay (v3 option index 15).
const MI_OPTION_PURGE_DELAY: c_int = 15;

unsafe extern "C" {
    fn mi_option_set(option: c_int, value: c_long);
}

pub fn use_mimalloc() {
    unsafe {
        // Huge temporaries are freed and reallocated constantly. With the
        // default 10 ms delay their pages go back to the OS in between and
        // fault in again on the next allocation; keep them for a second.
        mi_option_set(MI_OPTION_PURGE_DELAY, 1000);
        gmp_mpfr_sys::gmp::set_memory_functions(Some(gmp_alloc), Some(gmp_realloc), Some(gmp_free));
        flint3_sys::__flint_set_all_memory_functions(
            Some(mi::mi_malloc),
            Some(mi_calloc_compat),
            Some(mi::mi_realloc),
            Some(mi::mi_free),
            Some(mi_aligned_alloc_compat),
            Some(mi::mi_free),
        );
    }
}

pub fn drop_low_limbs(value: &Integer, limbs: usize) -> Integer {
    nonnegative_from_limbs(value.as_limbs().get(limbs..).unwrap_or_default())
}

pub fn nonnegative_from_limbs(limbs: &[u64]) -> Integer {
    let used = limbs.len() - limbs.iter().rev().take_while(|&&limb| limb == 0).count();
    if used == 0 {
        return Integer::new();
    }
    let len = used;
    let mut out = Integer::with_capacity(len * 64);
    unsafe {
        let raw = &mut *out.as_raw_mut().cast::<MpzRaw>();
        std::ptr::copy_nonoverlapping(limbs.as_ptr(), raw.limbs, used);
        raw.size = len as c_int;
    }
    out
}

pub fn set_workers(workers: usize) {
    unsafe { flint3_sys::flint_set_num_threads(workers as i32) };
}

pub fn use_workers(workers: usize) {
    unsafe { flint3_sys::flint_reset_num_workers(workers.saturating_sub(1) as i32) };
}

pub fn end_thread() {
    unsafe { flint3_sys::flint_cleanup() };
}

fn bit_width_upper(value: &Integer) -> usize {
    // Limb width is a cheap upper bound and, unlike rug::Integer::significant_bits,
    // is not limited to u32 bits.
    value.as_limbs().len() * 64
}

fn profiling() -> bool {
    static PROFILING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROFILING.get_or_init(|| std::env::var_os("PI_CALC_PROFILE").is_some())
}

fn flint_mul(left: &Integer, right: &Integer, workers: usize) -> Integer {
    let profile = profiling();
    let start = profile.then(std::time::Instant::now);
    use_workers(workers);
    let (left, right) = if bit_width_upper(left) >= bit_width_upper(right) {
        (left, right)
    } else {
        (right, left)
    };
    let left_raw = unsafe { &*left.as_raw().cast::<MpzRaw>() };
    let right_raw = unsafe { &*right.as_raw().cast::<MpzRaw>() };
    let xn = left_raw.size.unsigned_abs() as usize;
    let yn = right_raw.size.unsigned_abs() as usize;
    if xn == 0 || yn == 0 {
        return Integer::new();
    }

    let mut out = Integer::with_capacity((xn + yn) * 64);
    let out_raw = unsafe { &mut *out.as_raw_mut().cast::<MpzRaw>() };
    let same = std::ptr::eq(left, right);
    if xn + yn >= GPU_MIN_LIMBS && crate::gpu::ready() && !CPU_ONLY.with(|cpu| cpu.get()) {
        let done = unsafe {
            let dst = std::slice::from_raw_parts_mut(out_raw.limbs, xn + yn);
            let a = std::slice::from_raw_parts(left_raw.limbs, xn);
            let b = if same {
                a
            } else {
                std::slice::from_raw_parts(right_raw.limbs, yn)
            };
            crate::gpu::multiply(dst, a, b)
        };
        if done {
            let mut zn = xn + yn;
            while zn > 1 && unsafe { *out_raw.limbs.add(zn - 1) } == 0 {
                zn -= 1;
            }
            let negative = (left_raw.size < 0) != (right_raw.size < 0);
            out_raw.size = if negative {
                -(zn as c_int)
            } else {
                zn as c_int
            };
            if let Some(start) = start {
                record_gpu(start.elapsed());
            }
            return out;
        }
    }
    let top = unsafe {
        if same && xn == yn {
            _flint_mpn_sqr(out_raw.limbs, left_raw.limbs, xn as c_long)
        } else {
            _flint_mpn_mul(
                out_raw.limbs,
                left_raw.limbs,
                xn as c_long,
                right_raw.limbs,
                yn as c_long,
            )
        }
    };
    let mut zn = xn + yn - usize::from(top == 0);
    while zn > 1 && unsafe { *out_raw.limbs.add(zn - 1) } == 0 {
        zn -= 1;
    }
    let negative = (left_raw.size < 0) != (right_raw.size < 0);
    out_raw.size = if negative {
        -(zn as c_int)
    } else {
        zn as c_int
    };
    if let Some(start) = start {
        record_mul(workers, start.elapsed());
    }
    out
}

// An integer with room for `len` limbs, and those limbs to write into.
fn with_limbs(len: usize) -> (Integer, *mut u64) {
    let mut out = Integer::with_capacity(len.max(1) * 64);
    let limbs = unsafe { (*out.as_raw_mut().cast::<MpzRaw>()).limbs };
    (out, limbs)
}

// Sets the size of an integer whose first `len` limbs were written directly.
fn set_written(out: &mut Integer, len: usize, negative: bool) {
    let raw = unsafe { &mut *out.as_raw_mut().cast::<MpzRaw>() };
    let mut used = len;
    while used > 0 && unsafe { *raw.limbs.add(used - 1) } == 0 {
        used -= 1;
    }
    raw.size = if negative {
        -(used as c_int)
    } else {
        used as c_int
    };
}

/// The products of one binary-splitting merge in a single GPU pass, which
/// shares transforms between them: t = (t1 << shift) q2 + p1 t2, p = p1 p2
/// when p2 is given, and q = q1 q2. Returns None when the GPU does not take
/// them; the caller then multiplies them one by one.
pub fn merge_on_gpu(
    t1: &Integer,
    shift: usize,
    q2: &Integer,
    p1: &Integer,
    t2: &Integer,
    p2: Option<&Integer>,
    q1: &Integer,
) -> Option<(Integer, Integer, Integer)> {
    let [t1v, q2v, p1v, t2v, q1v] = [t1, q2, p1, t2, q1].map(Integer::as_limbs);
    let p2v = p2.map_or(&[][..], Integer::as_limbs);
    if q1v.len() + q2v.len() < GPU_MIN_LIMBS
        || !crate::gpu::ready()
        || CPU_ONLY.with(|cpu| cpu.get())
        || [t1, q2, p1, t2, q1].iter().any(|x| x.is_zero())
        || p2.is_some_and(|p2| p2.is_zero())
    {
        return None;
    }
    let start = profiling().then(std::time::Instant::now);
    let x_negative = t1.is_negative() != q2.is_negative();
    let y_negative = p1.is_negative() != t2.is_negative();
    let t_len = (t1v.len() + shift.div_ceil(64) + q2v.len()).max(p1v.len() + t2v.len()) + 1;
    let p_len = if p2.is_some() {
        p1v.len() + p2v.len()
    } else {
        0
    };
    let q_len = q1v.len() + q2v.len();
    let (mut t, t_limbs) = with_limbs(t_len);
    let (mut p, p_limbs) = with_limbs(p_len);
    let (mut q, q_limbs) = with_limbs(q_len);
    let done = unsafe {
        crate::gpu::merge(
            &crate::gpu::Merge {
                t1: t1v,
                shift: shift as u64,
                q2: q2v,
                p1: p1v,
                t2: t2v,
                p2: p2v,
                q1: q1v,
                subtract: x_negative != y_negative,
            },
            std::slice::from_raw_parts_mut(t_limbs, t_len),
            std::slice::from_raw_parts_mut(p_limbs, p_len),
            std::slice::from_raw_parts_mut(q_limbs, q_len),
        )
    };
    if !done {
        return None;
    }
    set_written(&mut t, t_len, x_negative);
    if let Some(p2) = p2 {
        set_written(&mut p, p_len, p1.is_negative() != p2.is_negative());
    }
    set_written(&mut q, q_len, q1.is_negative() != q2.is_negative());
    if let Some(start) = start {
        record_gpu(start.elapsed());
    }
    Some((t, p, q))
}

/// Transforms `value` on the GPU for repeated products with operands of up
/// to `other_limbs` limbs, when those products are large enough to run there.
pub fn prepare(value: &Integer, other_limbs: usize) -> Option<crate::gpu::Prepared> {
    let limbs = value.as_limbs();
    if limbs.len() + other_limbs < GPU_MIN_LIMBS {
        return None;
    }
    crate::gpu::prepare(limbs, other_limbs)
}

/// left times right, using right's GPU transform when one was prepared.
pub fn multiply_prepared(
    left: &Integer,
    right: &Integer,
    prepared: Option<&crate::gpu::Prepared>,
    workers: usize,
) -> Integer {
    if let Some(prepared) = prepared.filter(|_| !left.is_zero() && !CPU_ONLY.with(|c| c.get())) {
        let start = profiling().then(std::time::Instant::now);
        let a = left.as_limbs();
        let len = a.len() + right.as_limbs().len();
        let (mut out, limbs) = with_limbs(len);
        let out_limbs = unsafe { std::slice::from_raw_parts_mut(limbs, len) };
        if crate::gpu::multiply_prepared(out_limbs, a, prepared) {
            set_written(&mut out, len, left.is_negative() != right.is_negative());
            if let Some(start) = start {
                record_gpu(start.elapsed());
            }
            return out;
        }
    }
    multiply_with_workers(left, right, workers)
}

// Products with at least this many limbs in total go to the GPU. Below it a
// GPU product costs about as much as a FLINT product on one core, and the
// cores are the busier resource while the series leaves are computed.
const GPU_MIN_LIMBS: usize = 6_144;

static GPU_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_gpu(elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    GPU_CALLS.fetch_add(1, Relaxed);
    GPU_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
}

struct MulStats {
    calls: std::sync::atomic::AtomicU64,
    single_worker_calls: std::sync::atomic::AtomicU64,
    time_ns: std::sync::atomic::AtomicU64,
    single_worker_time_ns: std::sync::atomic::AtomicU64,
}

static MUL_STATS: MulStats = MulStats {
    calls: std::sync::atomic::AtomicU64::new(0),
    single_worker_calls: std::sync::atomic::AtomicU64::new(0),
    time_ns: std::sync::atomic::AtomicU64::new(0),
    single_worker_time_ns: std::sync::atomic::AtomicU64::new(0),
};

fn record_mul(workers: usize, elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = elapsed.as_nanos() as u64;
    MUL_STATS.calls.fetch_add(1, Relaxed);
    MUL_STATS.time_ns.fetch_add(ns, Relaxed);
    if workers <= 1 {
        MUL_STATS.single_worker_calls.fetch_add(1, Relaxed);
        MUL_STATS.single_worker_time_ns.fetch_add(ns, Relaxed);
    }
}

pub fn print_mul_stats() {
    if !profiling() {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let calls = MUL_STATS.calls.load(Relaxed);
    let one_calls = MUL_STATS.single_worker_calls.load(Relaxed);
    eprintln!(
        "profile: flint mul calls={calls} total={:.3}s (single-worker {one_calls}/{:.3}s)",
        MUL_STATS.time_ns.load(Relaxed) as f64 / 1e9,
        MUL_STATS.single_worker_time_ns.load(Relaxed) as f64 / 1e9,
    );
    eprintln!(
        "profile: gpu mul calls={} total={:.3}s",
        GPU_CALLS.load(Relaxed),
        GPU_NS.load(Relaxed) as f64 / 1e9
    );
}

pub fn multiply_with_workers(left: &Integer, right: &Integer, workers: usize) -> Integer {
    if bit_width_upper(left).max(bit_width_upper(right)) >= 50_000 {
        flint_mul(left, right, workers)
    } else {
        Integer::from(left * right)
    }
}

/// Multiplies on the CPU with FLINT's thread pool, leaving the GPU free.
pub fn multiply_cpu(left: &Integer, right: &Integer, workers: usize) -> Integer {
    CPU_ONLY.with(|cpu| cpu.set(true));
    let product = multiply_with_workers(left, right, workers);
    CPU_ONLY.with(|cpu| cpu.set(false));
    product
}

thread_local! {
    static CPU_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn multiply(left: &Integer, right: &Integer) -> Integer {
    multiply_with_workers(
        left,
        right,
        std::thread::available_parallelism().map_or(1, usize::from),
    )
}

// Approximates 2^(2p) / D_p, where D_p is d scaled by a power of two to
// exactly p bits, within a few units. Each Newton step doubles the
// precision with one p x p/2 and one p/2 x p/2 product; truncating the
// correction's operands to p - h + 64 bits costs well under one unit.
fn reciprocal(d: &Integer, p: u64) -> Integer {
    let s = d.significant_bits_64();
    let dp = if s >= p {
        Integer::from(d >> (s - p) as usize)
    } else {
        Integer::from(d << (p - s) as usize)
    };
    if p <= 32_768 {
        return (Integer::from(1) << (2 * p) as usize) / dp;
    }
    let h = p / 2 + 64;
    let xh = reciprocal(d, h);
    // 2^(p+h) - D_p X_h is the scaled residual 1 - D x, about 2^p in size.
    let residual = (Integer::from(1) << (p + h) as usize) - multiply(&dp, &xh);
    // X_p = X_h 2^(p-h) + X_h residual / 2^(2h); the correction is about
    // 2^(p-h) and needs only that many bits plus a guard.
    let keep = p - h + 64;
    let x_cut = xh.significant_bits_64().saturating_sub(keep);
    let r_cut = residual.significant_bits_64().saturating_sub(keep);
    let correction = multiply(
        &Integer::from(&xh >> x_cut as usize),
        &Integer::from(&residual >> r_cut as usize),
    );
    let scale = x_cut + r_cut;
    let correction = if scale >= 2 * h {
        correction << (scale - 2 * h) as usize
    } else {
        correction >> (2 * h - scale) as usize
    };
    (xh << (p - h) as usize) + correction
}

/// A reciprocal of d good for quotients of up to `quotient_bits` bits.
pub struct Reciprocal {
    x: Integer,
    p: u64,
    s: u64,
}

pub fn reciprocal_for(d: &Integer, quotient_bits: u64) -> Reciprocal {
    let p = quotient_bits + 64;
    Reciprocal {
        x: reciprocal(d, p),
        p,
        s: d.significant_bits_64(),
    }
}

/// floor(n / d) for positive n, d, possibly one too small or too large.
/// Large products run through `multiply`, so they use the GPU when it is
/// available.
pub fn quotient(n: &Integer, r: &Reciprocal) -> Integer {
    let bn = n.significant_bits_64();
    assert!(
        bn < r.p - 64 + r.s,
        "reciprocal precision too low for quotient"
    );
    // N / D = N 2^(p-s) / D_p ~ N X / 2^(p+s); bits of N below the
    // quotient's precision do not matter.
    let cut = bn.saturating_sub(r.p + 64);
    let product = multiply(&Integer::from(n >> cut as usize), &r.x);
    product >> (r.p + r.s - cut) as usize
}

pub fn gpu_division() -> bool {
    crate::gpu::ready()
}

pub fn divide(left: &Integer, right: &Integer) -> Integer {
    use_workers(std::thread::available_parallelism().map_or(1, usize::from));
    if bit_width_upper(left) < 50_000 {
        return Integer::from(left / right);
    }
    let numerator = Fmpz::from_integer(left);
    let denominator = Fmpz::from_integer(right);
    let mut quotient = Fmpz::new();
    unsafe {
        flint3_sys::fmpz_tdiv_q(
            quotient.0.as_mut_ptr(),
            numerator.0.as_ptr(),
            denominator.0.as_ptr(),
        )
    };
    quotient.to_integer()
}

pub fn decimal_string(value: &Integer) -> String {
    let raw = unsafe { &*value.as_raw().cast::<MpzRaw>() };
    let limbs = raw.size.unsigned_abs() as usize;
    if limbs < 1_400 {
        return value.to_string();
    }
    unsafe {
        let text = flint_mpn_get_str(
            std::ptr::null_mut(),
            10,
            raw.limbs,
            limbs as c_long,
            c_int::from(raw.size < 0),
        );
        let out = CStr::from_ptr(text).to_string_lossy().into_owned();
        flint3_sys::flint_free(text.cast());
        out
    }
}

// X with X / 2^p within a few units in the last place of 1 / sqrt(a). Newton's
// step x' = x + x (1 - a x^2) / 2 doubles the precision, so each level needs
// only half the bits of the next.
fn inverse_sqrt(a: u32, p: u64) -> Integer {
    if p <= 32_768 {
        return ((Integer::from(1) << (2 * p) as usize) / a).sqrt();
    }
    let h = p / 2 + 64;
    let xh = inverse_sqrt(a, h);
    // 2^(2h) - a X_h^2 is the scaled residual 1 - a x^2, about 2^h in size.
    let residual = (Integer::from(1) << (2 * h) as usize) - multiply(&xh, &xh) * a;
    // X_p = X_h 2^(p-h) + X_h residual / 2^(3h+1-p); the correction is about
    // 2^(p-h) and needs only that many bits plus a guard.
    let keep = p - h + 64;
    let x_cut = xh.significant_bits_64().saturating_sub(keep);
    let r_cut = residual.significant_bits_64().saturating_sub(keep);
    let correction = multiply(
        &Integer::from(&xh >> x_cut as usize),
        &Integer::from(&residual >> r_cut as usize),
    );
    let scale = x_cut + r_cut;
    let shift = 3 * h + 1 - p;
    let correction = if scale >= shift {
        correction << (scale - shift) as usize
    } else {
        correction >> (shift - scale) as usize
    };
    (xh << (p - h) as usize) + correction
}

/// floor(sqrt(10005) 2^bits), possibly one too small or too large.
pub fn sqrt_10005(bits: usize, workers: usize) -> Integer {
    // With the GPU, a Newton iteration on its products leaves the CPU to the
    // series; FLINT's square root would take several of its cores. Waiting
    // for GPU setup costs less than running the large products on the CPU.
    if crate::gpu::wait() {
        const GUARD: usize = 80;
        let x = inverse_sqrt(10_005, (bits + GUARD) as u64);
        return (x * 10_005u32) >> GUARD;
    }
    use_workers(workers);
    let mut value: flint3_sys::arb_struct = unsafe { std::mem::zeroed() };
    let mut root = Fmpz::new();
    unsafe {
        flint3_sys::arb_init(&mut value);
        flint3_sys::arb_sqrt_ui(
            &mut value,
            10_005,
            i64::try_from(bits).expect("precision exceeds FLINT") + 128,
        );
        flint3_sys::arb_mul_2exp_si(
            &mut value,
            &value,
            i64::try_from(bits).expect("precision exceeds FLINT"),
        );
        flint3_sys::arf_get_fmpz(root.0.as_mut_ptr(), flint3_sys::arb_mid_ptr(&mut value), 0);
        flint3_sys::arb_clear(&mut value);
    }
    root.to_integer()
}

#[cfg(test)]
mod tests {
    use rug::Integer;

    #[test]
    fn newton_square_root_is_within_one_of_floor() {
        use_mimalloc_once();
        for bits in [1_000usize, 40_000, 300_000, 2_000_000] {
            let x = super::inverse_sqrt(10_005, (bits + 80) as u64);
            let newton = (x * 10_005u32) >> 80;
            // floor(sqrt(10005 * 4^bits)), exactly.
            let exact = (Integer::from(10_005) << (2 * bits)).sqrt();
            let error = Integer::from(&newton - &exact);
            assert!(error.clone().abs() <= 1, "bits {bits}: off by {error}");
        }
    }

    #[test]
    fn newton_quotient_is_within_one_of_floor() {
        use_mimalloc_once();
        let mut x = 0x2545f4914f6cdd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for (n_limbs, d_limbs) in [
            (3usize, 2usize),
            (1200, 700),
            (20_000, 9_000),
            (90_000, 60_000),
        ] {
            let n = Integer::from_digits(
                &(0..n_limbs).map(|_| next()).collect::<Vec<_>>(),
                rug::integer::Order::Lsf,
            );
            let d = Integer::from_digits(
                &(0..d_limbs).map(|_| next()).collect::<Vec<_>>(),
                rug::integer::Order::Lsf,
            );
            let quotient_bits = n.significant_bits() as u64 - d.significant_bits() as u64 + 2;
            let r = super::reciprocal_for(&d, quotient_bits);
            let q = super::quotient(&n, &r);
            let exact = Integer::from(&n / &d);
            let error = Integer::from(&q - &exact).abs();
            assert!(error <= 1, "{n_limbs}/{d_limbs} limbs off by {error}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_merge_matches_separate_products() {
        use_mimalloc_once();
        if !crate::gpu::init() {
            return;
        }
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut random = |limbs: usize| {
            let digits: Vec<u64> = (0..limbs)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x
                })
                .collect();
            Integer::from_digits(&digits, rug::integer::Order::Lsf)
        };
        // Limb counts of t1, q2, p1, t2, p2, q1 and the shift, covering
        // shared and separate transforms for p and q, a dropped p, and
        // sums and differences.
        let cases = [
            ([4000usize, 4000, 2000, 4000, 2000, 4000], 0usize, true),
            ([4000, 4000, 2000, 4000, 2000, 4000], 37, false),
            (
                [30_000, 30_000, 30_000, 30_000, 30_000, 30_000],
                64 * 5 + 13,
                true,
            ),
            (
                [70_000, 60_000, 30_000, 50_000, 30_000, 70_000],
                64 * 900,
                true,
            ),
            ([5000, 9000, 1000, 2000, 1000, 9000], 3, true),
        ];
        for (i, (limbs, shift, need_p)) in cases.into_iter().enumerate() {
            let [t1, q2, p1, t2, p2, q1] = limbs.map(&mut random);
            for (t1_sign, t2_sign) in [(1, 1), (-1, -1), (1, -1), (-1, 1)] {
                let t1 = Integer::from(&t1 * t1_sign);
                // A smaller t2 keeps differences positive, as in the series.
                let t2 = Integer::from(&t2 * t2_sign) >> 64;
                let merged =
                    super::merge_on_gpu(&t1, shift, &q2, &p1, &t2, need_p.then_some(&p2), &q1)
                        .unwrap_or_else(|| panic!("case {i}: GPU declined"));
                let t = (Integer::from(&t1 << shift as u32) * &q2) + Integer::from(&p1 * &t2);
                assert!(merged.0 == t, "case {i} signs {t1_sign} {t2_sign}: t");
                let p = if need_p {
                    Integer::from(&p1 * &p2)
                } else {
                    Integer::new()
                };
                assert!(merged.1 == p, "case {i}: p");
                assert!(merged.2 == Integer::from(&q1 * &q2), "case {i}: q");
            }
            // A negative difference is declined rather than returned wrong.
            let big = Integer::from(&t1 * &q2) << (shift as u32 + 64);
            let negative = super::merge_on_gpu(&t1, shift, &q2, &p1, &-big, None, &q1);
            assert!(negative.is_none(), "case {i}: negative difference");
        }
    }

    fn use_mimalloc_once() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(super::use_mimalloc);
    }
}
