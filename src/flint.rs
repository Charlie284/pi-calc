use libmimalloc_sys as mi;
use rug::integer::IntegerExt64;
use rug::Integer;
use std::ffi::c_void;
use std::os::raw::{c_int, c_long};

#[repr(C)]
struct MpzRaw {
    alloc: c_int,
    size: c_int,
    limbs: *mut flint3_sys::ulong,
}

unsafe extern "C" {
    fn fmpz_set_mpz(f: *mut flint3_sys::fmpz, x: *const c_void);
    fn fmpz_get_mpz(x: *mut c_void, f: *const flint3_sys::fmpz);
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
    // src/cpu_merge.c
    fn pi_cpu_merge(
        merge: *const CpuMerge,
        t: *mut u64,
        t_len: u64,
        p: *mut u64,
        p_len: u64,
        q: *mut u64,
        q_len: u64,
        flipped: *mut c_int,
    ) -> c_int;
}

// struct pi_merge in src/cpu_merge.c.
#[repr(C)]
struct CpuMerge {
    t1: *const u64,
    t1n: u64,
    shift: u64,
    q2: *const u64,
    q2n: u64,
    p1: *const u64,
    p1n: u64,
    t2: *const u64,
    t2n: u64,
    p2: *const u64,
    p2n: u64,
    q1: *const u64,
    q1n: u64,
    subtract: c_int,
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

const PAGE_ALIGN: usize = 16_384;
const ALIGN_MIN_BYTES: usize = 65_536;

extern "C" fn gmp_alloc(size: usize) -> *mut c_void {
    let ptr = unsafe {
        if size >= ALIGN_MIN_BYTES {
            let aligned = (size + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
            mi::mi_malloc_aligned(aligned, PAGE_ALIGN)
        } else {
            mi::mi_malloc(size)
        }
    };
    if ptr.is_null() {
        std::process::abort();
    }
    ptr
}

unsafe extern "C" fn gmp_realloc(ptr: *mut c_void, old: usize, new: usize) -> *mut c_void {
    if new >= ALIGN_MIN_BYTES {
        let aligned = (new + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
        let dst = unsafe { mi::mi_malloc_aligned(aligned, PAGE_ALIGN) };
        if dst.is_null() {
            std::process::abort();
        }
        if !ptr.is_null() && old > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), dst.cast::<u8>(), old.min(new));
                mi::mi_free(ptr);
            }
        }
        dst
    } else {
        let p = unsafe { mi::mi_realloc(ptr, new) };
        if p.is_null() {
            std::process::abort();
        }
        p
    }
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
    let gpu_slot = if xn + yn >= GPU_MIN_LIMBS {
        crate::gpu::claim(workers > 1 || xn + yn >= GPU_ALWAYS_LIMBS)
    } else {
        None
    };
    if let Some(_slot) = gpu_slot {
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
        drop(_slot);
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
pub struct MergeInput<'a> {
    pub t1: &'a Integer,
    pub shift: usize,
    pub q2: &'a Integer,
    pub p1: &'a Integer,
    pub t2: &'a Integer,
    pub p2: Option<&'a Integer>,
    pub q1: &'a Integer,
}

#[allow(clippy::too_many_arguments)]
pub fn merge_on_gpu(
    t1: &Integer,
    shift: usize,
    q2: &Integer,
    p1: &Integer,
    t2: &Integer,
    p2: Option<&Integer>,
    q1: &Integer,
    workers: usize,
) -> Option<(Integer, Integer, Integer)> {
    let [t1v, q2v, p1v, t2v, q1v] = [t1, q2, p1, t2, q1].map(Integer::as_limbs);
    let p2v = p2.map_or(&[][..], Integer::as_limbs);
    let q_sum = q1v.len() + q2v.len();
    if q_sum < GPU_MIN_LIMBS
        || [t1, q2, p1, t2, q1].iter().any(|x| x.is_zero())
        || p2.is_some_and(|p2| p2.is_zero())
    {
        return None;
    }
    let _slot = crate::gpu::claim(workers > 1 || q_sum >= GPU_ALWAYS_LIMBS)?;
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

/// Runs a batch of binary-splitting merges in grouped GPU command buffers.
/// Each entry in the returned vector is `Some((t, p, q))` when handled on GPU,
/// or `None` when the caller should fall back to `combine`.
pub fn merge_batch_on_gpu(items: &[MergeInput<'_>]) -> Vec<Option<(Integer, Integer, Integer)>> {
    struct BatchOut {
        idx: usize,
        t: Integer,
        p: Integer,
        q: Integer,
        t_len: usize,
        p_len: usize,
        q_len: usize,
        x_neg: bool,
        has_p: bool,
        p_neg: bool,
        q_neg: bool,
    }

    if items.is_empty() || !crate::gpu::ready() {
        return vec![None; items.len()];
    }
    let any_eligible = items.iter().any(|m| {
        m.q1.as_limbs().len() + m.q2.as_limbs().len() >= GPU_BATCH_MIN_LIMBS
            && ![m.t1, m.q2, m.p1, m.t2, m.q1].iter().any(|x| x.is_zero())
            && !m.p2.is_some_and(|p2| p2.is_zero())
    });
    if !any_eligible {
        return vec![None; items.len()];
    }
    let Some(_slot) = crate::gpu::claim(false) else {
        return vec![None; items.len()];
    };
    let start = profiling().then(std::time::Instant::now);
    let mut gpu_items = Vec::with_capacity(items.len());
    let mut outs: Vec<BatchOut> = Vec::with_capacity(items.len());

    for (idx, m) in items.iter().enumerate() {
        let [t1v, q2v, p1v, t2v, q1v] = [m.t1, m.q2, m.p1, m.t2, m.q1].map(Integer::as_limbs);
        let p2v = m.p2.map_or(&[][..], Integer::as_limbs);
        if q1v.len() + q2v.len() < GPU_BATCH_MIN_LIMBS
            || [m.t1, m.q2, m.p1, m.t2, m.q1].iter().any(|x| x.is_zero())
            || m.p2.is_some_and(|p2| p2.is_zero())
        {
            continue;
        }
        let x_negative = m.t1.is_negative() != m.q2.is_negative();
        let y_negative = m.p1.is_negative() != m.t2.is_negative();
        let t_len = (t1v.len() + m.shift.div_ceil(64) + q2v.len()).max(p1v.len() + t2v.len()) + 1;
        let p_len = if m.p2.is_some() {
            p1v.len() + p2v.len()
        } else {
            0
        };
        let q_len = q1v.len() + q2v.len();
        let (t, t_limbs) = with_limbs(t_len);
        let (p, p_limbs) = with_limbs(p_len);
        let (q, q_limbs) = with_limbs(q_len);
        let gm = crate::gpu::Merge {
            t1: t1v,
            shift: m.shift as u64,
            q2: q2v,
            p1: p1v,
            t2: t2v,
            p2: p2v,
            q1: q1v,
            subtract: x_negative != y_negative,
        };
        gpu_items.push((gm, t_limbs, t_len, p_limbs, p_len, q_limbs, q_len));
        outs.push(BatchOut {
            idx,
            t,
            p,
            q,
            t_len,
            p_len,
            q_len,
            x_neg: x_negative,
            has_p: m.p2.is_some(),
            p_neg: m
                .p2
                .is_some_and(|p2| m.p1.is_negative() != p2.is_negative()),
            q_neg: m.q1.is_negative() != m.q2.is_negative(),
        });
    }

    let mut results: Vec<Option<(Integer, Integer, Integer)>> = vec![None; items.len()];
    if !gpu_items.is_empty() {
        let ok = crate::gpu::merge_batch(&gpu_items);
        for (done, mut out) in ok.into_iter().zip(outs) {
            if done {
                set_written(&mut out.t, out.t_len, out.x_neg);
                if out.has_p {
                    set_written(&mut out.p, out.p_len, out.p_neg);
                }
                set_written(&mut out.q, out.q_len, out.q_neg);
                results[out.idx] = Some((out.t, out.p, out.q));
            }
        }
        if let Some(start) = start {
            record_gpu(start.elapsed());
        }
    }
    results
}

/// The same products as merge_on_gpu on one CPU thread, sharing FFT
/// transforms between them; see src/cpu_merge.c. Returns None when the
/// operands are too small for transforms to pay off or too large for its
/// transform size; the caller then multiplies them one by one.
pub fn merge_on_cpu(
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
    if q1v.len().min(q2v.len()) < CPU_MERGE_MIN_LIMBS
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
    let merge = CpuMerge {
        t1: t1v.as_ptr(),
        t1n: t1v.len() as u64,
        shift: shift as u64,
        q2: q2v.as_ptr(),
        q2n: q2v.len() as u64,
        p1: p1v.as_ptr(),
        p1n: p1v.len() as u64,
        t2: t2v.as_ptr(),
        t2n: t2v.len() as u64,
        p2: if p2.is_some() {
            p2v.as_ptr()
        } else {
            std::ptr::null()
        },
        p2n: p2v.len() as u64,
        q1: q1v.as_ptr(),
        q1n: q1v.len() as u64,
        subtract: c_int::from(x_negative != y_negative),
    };
    let mut flipped = 0;
    let done = unsafe {
        pi_cpu_merge(
            &merge,
            t_limbs,
            t_len as u64,
            p_limbs,
            p_len as u64,
            q_limbs,
            q_len as u64,
            &mut flipped,
        )
    };
    if done == 0 {
        return None;
    }
    set_written(&mut t, t_len, x_negative != (flipped != 0));
    if let Some(p2) = p2 {
        set_written(&mut p, p_len, p1.is_negative() != p2.is_negative());
    }
    set_written(&mut q, q_len, q1.is_negative() != q2.is_negative());
    if let Some(start) = start {
        record_mul(1, start.elapsed());
    }
    Some((t, p, q))
}

// Merges whose Q operands both have at least this many limbs share
// transforms on the CPU. Below it, separate Toom products are faster.
const CPU_MERGE_MIN_LIMBS: usize = 512;

pub fn mul_limbs_into(out: &mut [u64], a: &[u64], b: &[u64]) {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.is_empty() {
        out.fill(0);
        return;
    }
    debug_assert!(out.len() >= a.len() + b.len());
    unsafe {
        _flint_mpn_mul(
            out.as_mut_ptr(),
            a.as_ptr(),
            a.len() as c_long,
            b.as_ptr(),
            b.len() as c_long,
        );
    }
}

/// Transforms `value` on the GPU for repeated cyclic products with operands
/// of up to `max_a_limbs` limbs.
pub fn prepare_cyclic(value: &Integer, max_a_limbs: usize) -> Option<crate::gpu::Prepared> {
    let limbs = value.as_limbs();
    if max_a_limbs < GPU_DEC_MIN_LIMBS {
        return None;
    }
    crate::gpu::prepare_cyclic(limbs, max_a_limbs)
}

/// Runs a batch of cyclic products against a prepared operand on the GPU,
/// returning each product's limbs `[skip .. skip + keep)` as a nonnegative
/// `Integer`. Returns `None` if the GPU declines.
pub fn multiply_prepared_cyclic_batch(
    inputs: &[(&[u64], usize, usize)],
    prepared: &crate::gpu::Prepared,
) -> Option<Vec<Integer>> {
    let start = profiling().then(std::time::Instant::now);
    let mut results: Vec<Integer> = Vec::with_capacity(inputs.len());
    let mut outs: Vec<*mut u64> = Vec::with_capacity(inputs.len());
    let mut as_: Vec<*const u64> = Vec::with_capacity(inputs.len());
    let mut ans: Vec<usize> = Vec::with_capacity(inputs.len());
    let mut skips: Vec<usize> = Vec::with_capacity(inputs.len());
    let mut keeps: Vec<usize> = Vec::with_capacity(inputs.len());
    let mut active: Vec<usize> = Vec::with_capacity(inputs.len());
    for (i, &(a, skip, keep)) in inputs.iter().enumerate() {
        let used = a.len() - a.iter().rev().take_while(|&&w| w == 0).count();
        if used == 0 || keep == 0 {
            results.push(Integer::new());
            continue;
        }
        let (out, ptr) = with_limbs(keep);
        results.push(out);
        outs.push(ptr);
        as_.push(a.as_ptr());
        ans.push(used);
        skips.push(skip);
        keeps.push(keep);
        active.push(i);
    }
    if !active.is_empty() {
        let ok =
            crate::gpu::multiply_prepared_cyclic_batch(&outs, &as_, &ans, &skips, &keeps, prepared);
        if !ok {
            return None;
        }
        for (&idx, &keep) in active.iter().zip(keeps.iter()) {
            set_written(&mut results[idx], keep, false);
        }
    }
    if let Some(start) = start {
        record_gpu(start.elapsed());
    }
    Some(results)
}

const GPU_DEC_MIN_LIMBS: usize = 600;
// Batched merges amortize dispatch overhead across 16..64 pairs via tg.z, so
// they win on the GPU down to much smaller operand sizes than single merges.
const GPU_BATCH_MIN_LIMBS: usize = 600;
// Products with at least this many limbs in total may go to the GPU when a
// slot is free; when the GPU is already busy, CPU cores run them instead of
// waiting idle.
const GPU_MIN_LIMBS: usize = 6_144;
// Above this size, always run on the GPU even if other work is in flight.
const GPU_ALWAYS_LIMBS: usize = 200_000;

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

// Computes (t1 * q2) << shift + p1 * t2 for small operands without allocating
// a temporary Integer for p1 * t2 or reallocating during the left shift.
pub fn combine_small_t(
    t1: &Integer,
    shift: usize,
    q2: &Integer,
    p1: &Integer,
    t2: &Integer,
) -> Integer {
    use gmp_mpfr_sys::gmp;
    use std::cell::RefCell;

    let [t1v, q2v, p1v, t2v] = [t1, q2, p1, t2].map(Integer::as_limbs);
    if t1v.is_empty() || q2v.is_empty() {
        return small_mul(p1, t2);
    }
    if p1v.is_empty() || t2v.is_empty() {
        let mut t = small_mul(t1, q2);
        t <<= shift;
        return t;
    }
    let sw = shift / 64;
    let sb = (shift % 64) as u32;
    let x_raw_len = t1v.len() + q2v.len();
    let x_cap = sw + x_raw_len + usize::from(sb != 0);
    let y_cap = p1v.len() + t2v.len();
    let out_len = x_cap.max(y_cap) + 1;
    let (mut out, out_ptr) = with_limbs(out_len);
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
    out_slice[..sw].fill(0);
    out_slice[sw + x_raw_len..out_len].fill(0);
    mul_limbs_into(&mut out_slice[sw..sw + x_raw_len], t1v, q2v);
    if sb != 0 {
        let carry =
            unsafe { gmp::mpn_lshift(out_ptr.add(sw), out_ptr.add(sw), x_raw_len as _, sb) };
        out_slice[sw + x_raw_len] = carry;
    }
    let mut xn = x_cap;
    while xn > 0 && out_slice[xn - 1] == 0 {
        xn -= 1;
    }

    thread_local! {
        static SCRATCH: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    }
    let x_neg = t1.is_negative() != q2.is_negative();
    let y_neg = p1.is_negative() != t2.is_negative();
    let result_neg = SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < y_cap {
            buf.resize(y_cap, 0);
        }
        mul_limbs_into(&mut buf[..y_cap], p1v, t2v);
        let mut yn = y_cap;
        while yn > 0 && buf[yn - 1] == 0 {
            yn -= 1;
        }
        if yn == 0 {
            return x_neg;
        }
        if xn == 0 {
            out_slice[..yn].copy_from_slice(&buf[..yn]);
            return y_neg;
        }
        if x_neg == y_neg {
            let (carry, max_n) = unsafe {
                if xn >= yn {
                    (
                        gmp::mpn_add(out_ptr, out_ptr, xn as _, buf.as_ptr(), yn as _),
                        xn,
                    )
                } else {
                    (
                        gmp::mpn_add(out_ptr, buf.as_ptr(), yn as _, out_ptr, xn as _),
                        yn,
                    )
                }
            };
            out_slice[max_n] = carry;
            x_neg
        } else {
            let cmp = if xn != yn {
                xn.cmp(&yn)
            } else {
                let c = unsafe { gmp::mpn_cmp(out_ptr, buf.as_ptr(), xn as _) };
                c.cmp(&0)
            };
            match cmp {
                std::cmp::Ordering::Greater | std::cmp::Ordering::Equal => {
                    unsafe { gmp::mpn_sub(out_ptr, out_ptr, xn as _, buf.as_ptr(), yn as _) };
                    out_slice[xn..out_len].fill(0);
                    x_neg
                }
                std::cmp::Ordering::Less => {
                    unsafe { gmp::mpn_sub(out_ptr, buf.as_ptr(), yn as _, out_ptr, xn as _) };
                    out_slice[yn..out_len].fill(0);
                    y_neg
                }
            }
        }
    });
    set_written(&mut out, out_len, result_neg);
    out
}

pub fn multiply_with_workers(left: &Integer, right: &Integer, workers: usize) -> Integer {
    if bit_width_upper(left).max(bit_width_upper(right)) >= 50_000 {
        flint_mul(left, right, workers)
    } else {
        small_mul(left, right)
    }
}

// FLINT's basecase and Karatsuba products run up to twice as fast as GMP's
// on Apple cores from a few limbs to a couple of hundred.
fn small_mul(left: &Integer, right: &Integer) -> Integer {
    let (a, b) = (left.as_limbs(), right.as_limbs());
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.len() < 2 {
        return Integer::from(left * right);
    }
    let len = a.len() + b.len();
    let (mut out, limbs) = with_limbs(len);
    unsafe {
        _flint_mpn_mul(
            limbs,
            a.as_ptr(),
            a.len() as c_long,
            b.as_ptr(),
            b.len() as c_long,
        );
    }
    set_written(&mut out, len, left.is_negative() != right.is_negative());
    out
}

pub fn multiply(left: &Integer, right: &Integer) -> Integer {
    multiply_with_workers(
        left,
        right,
        std::thread::available_parallelism().map_or(1, usize::from),
    )
}

// 2^n - m for 0 <= m < 2^(n + 1), in m's storage: a Newton residual in one
// pass over m, rather than building 2^n and subtracting.
fn power_minus(mut m: Integer, n: u64) -> Integer {
    debug_assert!(m >= 0 && m.significant_bits_64() <= n + 1);
    if m.get_bit_64(n) {
        m.set_bit_64(n, false);
        -m
    } else {
        // -m - 1 kept to n bits is 2^n - m - 1.
        m = !m;
        m.keep_bits_64_mut(n);
        m + 1u32
    }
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
    let residual = power_minus(multiply(&dp, &xh), p + h);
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
/// For large quotients, stores a half-precision reciprocal and finishes
/// the division with one Karp-Markstein refinement step.
pub struct Reciprocal {
    x: Integer,
    p: u64,
    s: u64,
    half: bool,
    q_bits: u64,
}

pub fn reciprocal_for(d: &Integer, quotient_bits: u64) -> Reciprocal {
    let half = quotient_bits > 65_536;
    let p = if half {
        quotient_bits / 2 + 128
    } else {
        quotient_bits + 64
    };
    Reciprocal {
        x: reciprocal(d, p),
        p,
        s: d.significant_bits_64(),
        half,
        q_bits: quotient_bits,
    }
}

/// floor(n / d) for positive n, d, possibly one too small or too large.
/// Large products run through `multiply`, so they use the GPU when it is
/// available.
pub fn quotient(n: &Integer, d: &Integer, r: &Reciprocal) -> Integer {
    let bn = n.significant_bits_64();
    if !r.half {
        assert!(
            bn < r.p - 64 + r.s,
            "reciprocal precision too low for quotient"
        );
        // N / D = N 2^(p-s) / D_p ~ N X / 2^(p+s); bits of N below the
        // quotient's precision do not matter.
        let cut = bn.saturating_sub(r.p + 64);
        let product = multiply(&Integer::from(n >> cut as usize), &r.x);
        return product >> (r.p + r.s - cut) as usize;
    }
    assert!(
        bn < r.q_bits + r.s,
        "reciprocal precision too low for quotient"
    );
    // Karp-Markstein division using half-precision reciprocal r.x:
    //   q_top = floor(N / (D * 2^shift))           (p/2 x p/2)
    //   rem   = (N >> shift) - q_top * D           (p/2 x p)
    //   q_lo  = rem * 2^shift / D                  (p/2 x p/2)
    let shift = r.q_bits / 2;
    let n_cut = bn.saturating_sub(r.p + 64);
    let q_top =
        multiply(&Integer::from(n >> n_cut as usize), &r.x) >> (r.p + r.s + shift - n_cut) as usize;
    let prod = multiply(&q_top, d);
    let rem = Integer::from(n >> shift as usize) - prod;
    if rem.is_zero() {
        return q_top << shift as usize;
    }
    let neg = rem.is_negative();
    let r_abs = rem.abs();
    let br = r_abs.significant_bits_64();
    if br + shift <= r.s {
        return q_top << shift as usize;
    }
    let r_cut = br.saturating_sub(r.p + 64);
    let q_lo = multiply(&Integer::from(&r_abs >> r_cut as usize), &r.x)
        >> (r.p + r.s - r_cut - shift) as usize;
    let hi = q_top << shift as usize;
    if neg {
        hi - q_lo
    } else {
        hi + q_lo
    }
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
    let residual = power_minus(multiply(&xh, &xh) * a, 2 * h);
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
pub(crate) mod tests {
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
            let q = super::quotient(&n, &d, &r);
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
            // Long enough to split t, p and q past the cyclic length: low
            // products shared with t's, a p of its own, a q longer than the
            // cyclic length, and a dropped p.
            (
                [20_000, 20_000, 9000, 20_000, 9000, 20_000],
                64 * 7 + 5,
                true,
            ),
            ([20_000, 20_000, 16_000, 20_000, 20_000, 20_000], 0, true),
            ([20_000, 20_000, 9000, 20_000, 9000, 26_000], 64 * 3, true),
            (
                [20_000, 20_000, 9000, 20_000, 9000, 20_000],
                64 * 2000,
                false,
            ),
        ];
        for (i, (limbs, shift, need_p)) in cases.into_iter().enumerate() {
            let [t1, q2, p1, t2, p2, q1] = limbs.map(&mut random);
            for (t1_sign, t2_sign) in [(1, 1), (-1, -1), (1, -1), (-1, 1)] {
                let t1 = Integer::from(&t1 * t1_sign);
                // A smaller t2 keeps differences positive, as in the series.
                let t2 = Integer::from(&t2 * t2_sign) >> 64;
                let merged =
                    super::merge_on_gpu(&t1, shift, &q2, &p1, &t2, need_p.then_some(&p2), &q1, 1)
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
            let negative = super::merge_on_gpu(&t1, shift, &q2, &p1, &-big, None, &q1, 1);
            assert!(negative.is_none(), "case {i}: negative difference");
        }
    }

    #[test]
    fn cpu_merge_matches_separate_products() {
        use_mimalloc_once();
        let mut x = 0x6a09e667f3bcc909u64;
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
        // Limb counts of t1, q2, p1, t2, p2, q1 and the shift: the smallest
        // merge taken, uneven operands, word-aligned and unaligned shifts, a
        // dropped p, and sizes past the GPU threshold.
        let cases = [
            ([512usize, 512, 512, 512, 512, 512], 0usize, true),
            ([700, 900, 300, 800, 350, 600], 37, true),
            ([3000, 2500, 1500, 2800, 1400, 2600], 64 * 3, false),
            ([5000, 9000, 1000, 2000, 1000, 9000], 64 * 40 + 63, true),
            ([20_000, 20_000, 9000, 20_000, 9000, 20_000], 5, true),
        ];
        for (i, (limbs, shift, need_p)) in cases.into_iter().enumerate() {
            let [t1, q2, p1, t2, p2, q1] = limbs.map(&mut random);
            for (t1_sign, t2_sign, t2_scale) in [
                (1, 1, 1u32),
                (-1, -1, 1),
                (1, -1, 1),
                (-1, 1, 1),
                // A difference that changes sign.
                (1, -1, 64 * 64),
            ] {
                let t1 = Integer::from(&t1 * t1_sign);
                let t2 = Integer::from(&t2 * t2_sign) << (shift as u32 + t2_scale);
                let merged =
                    super::merge_on_cpu(&t1, shift, &q2, &p1, &t2, need_p.then_some(&p2), &q1)
                        .unwrap_or_else(|| panic!("case {i}: declined"));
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
        }
        let [a, b] = [511, 4000].map(&mut random);
        assert!(super::merge_on_cpu(&b, 0, &a, &b, &b, Some(&b), &b).is_none());
    }

    // Tests share one process, so GMP's allocator must be switched before any
    // test allocates, or a number could be freed by the other allocator.
    pub(crate) fn use_mimalloc_once() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(super::use_mimalloc);
    }
}
