// Metal host side of the mixed-radix three-prime NTT multiplier. Rust owns
// the shader source and calls pigpu_init once, then pigpu_mul / pigpu_merge
// from any thread.
//
// Metal and Foundation are loaded by pigpu_init rather than linked: linking
// them costs about a millisecond at every launch, a large share of a short
// run that never uses the GPU.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static const uint32_t PRIMES[3] = {754974721u, 880803841u, 2013265921u};
static const uint64_t ROOT_ORDER = 15ull << 23; // 125,829,120

enum {
    TBL_STRIDE = 81920,
    FWD_SMALL = 0,
    INV_SMALL = 16384,
    FWD_LO = 32768,
    FWD_HI = 49152,
    INV_LO = 57344,
    INV_HI = 73728,
};

enum { CONTIG_BITS = 12, STRIDED_MAX = 8, CARRY_BLOCK = 32, SCAN_GROUP = 1024 };

// Strictly sorted smooth transform lengths M * 2^k (M in {1, 3, 5, 15}, k >= 12,
// L <= 15 * 2^22). Excludes 15 * 2^k below 15 * 2^20 (only 6.7% smaller than
// single-pass 2^(k+4)) and 15 * 2^21 (4-pass, slower than 3-pass 5 * 2^23).
static const uint64_t SMOOTH_LENS[] = {
    1ull << 12,  1ull << 13,  3ull << 12,  1ull << 14,  5ull << 12,  3ull << 13,
    1ull << 15,  5ull << 13,  3ull << 14,  1ull << 16,  5ull << 14,  3ull << 15,
    1ull << 17,  5ull << 15,  3ull << 16,  1ull << 18,  5ull << 16,  3ull << 17,
    1ull << 19,  5ull << 17,  3ull << 18,  1ull << 20,  5ull << 18,  3ull << 19,
    1ull << 21,  5ull << 19,  3ull << 20,  1ull << 22,  5ull << 20,  3ull << 21,
    1ull << 23,  5ull << 21,  3ull << 22,  15ull << 20, 5ull << 22,  3ull << 23,
    5ull << 23,  15ull << 22,
};
enum { NUM_SMOOTH = sizeof(SMOOTH_LENS) / sizeof(SMOOTH_LENS[0]) };

static _Atomic uint64_t prof_take_ns, prof_copy_in_ns, prof_gpu_ns, prof_wait_ns, prof_copy_out_ns,
    prof_calls, prof_merge_calls, prof_bytes_in, prof_bytes_out;
static _Atomic uint64_t prof_by_idx_calls[NUM_SMOOTH], prof_by_idx_gpu_ns[NUM_SMOOTH],
    prof_by_idx_wall_ns[NUM_SMOOTH];
static double prof_init_ms, prof_reserve_ms, prof_start_ms;

static int prof_enabled(void) {
    static int v = -1;
    if (v < 0) v = getenv("PI_CALC_DETAIL") != NULL;
    return v;
}

static int smooth_index(uint64_t L) {
    for (int i = 0; i < NUM_SMOOTH; i++) {
        if (SMOOTH_LENS[i] == L) return i;
    }
    return -1;
}

uint64_t pigpu_smooth_len(uint64_t coeffs) {
    for (int i = 0; i < NUM_SMOOTH; i++) {
        if (SMOOTH_LENS[i] >= coeffs) return SMOOTH_LENS[i];
    }
    return 0;
}

void pigpu_print_prof(void) {
    if (!prof_enabled()) return;
    fprintf(stderr,
            "gpu_detail: init=%.1fms reserve=%.1fms calls=%llu (merge=%llu) "
            "take=%.1fms copy_in=%.1fms(%.1fGB) wait=%.1fms gpu_exec=%.1fms copy_out=%.1fms(%.1fGB)\n",
            prof_init_ms, prof_reserve_ms,
            (unsigned long long)atomic_load(&prof_calls),
            (unsigned long long)atomic_load(&prof_merge_calls),
            atomic_load(&prof_take_ns) * 1e-6,
            atomic_load(&prof_copy_in_ns) * 1e-6,
            atomic_load(&prof_bytes_in) / 1e9,
            atomic_load(&prof_wait_ns) * 1e-6,
            atomic_load(&prof_gpu_ns) * 1e-6,
            atomic_load(&prof_copy_out_ns) * 1e-6,
            atomic_load(&prof_bytes_out) / 1e9);
    for (int i = 0; i < NUM_SMOOTH; i++) {
        uint64_t c = atomic_load(&prof_by_idx_calls[i]);
        if (c) {
            uint64_t L = SMOOTH_LENS[i];
            int tz = __builtin_ctzll(L);
            uint64_t m = L >> tz;
            fprintf(stderr, "  L=%2llu*2^%2d (%8llu): calls=%4llu gpu=%6.1fms (avg %.3fms) wall=%7.1fms\n",
                    (unsigned long long)m, tz, (unsigned long long)L,
                    (unsigned long long)c,
                    atomic_load(&prof_by_idx_gpu_ns[i]) * 1e-6,
                    atomic_load(&prof_by_idx_gpu_ns[i]) * 1e-6 / c,
                    atomic_load(&prof_by_idx_wall_ns[i]) * 1e-6);
        }
    }
}

typedef struct {
    uint32_t stride;
    uint32_t nq;
    uint32_t inner_s;
    uint32_t s_bits;
    uint32_t exp_step;
    uint32_t r_exp_step;
    uint32_t in_words;
    uint32_t flags;
    uint32_t nw;
    uint32_t nblocks;
    uint32_t scale[3];
    uint32_t raw_words;
    uint32_t shift_words;
    uint32_t shift_bits;
} Params;

enum {
    FLAG_INPUT = 1,
    FLAG_SQUARE = 2,
    FLAG_ADD = 4,
    FLAG_SUB = 8,
    FLAG_SIGNED = 16,
    FLAG_SCALE = 64,
    FLAG_BATCH = 128,
};

typedef struct {
    uint32_t data_off;
    uint32_t in_off;
    uint32_t aux1_off;
    uint32_t aux2_off;
    uint32_t in_words;
    uint32_t raw_words;
    uint32_t shift_words;
    uint32_t shift_bits;
    uint32_t flags_or;
    uint32_t _pad;
} BatchItem;

static id<MTLDevice> device;
static id<MTLComputePipelineState> fwd_strided[STRIDED_MAX + 1], inv_strided[STRIDED_MAX + 1];
static id<MTLComputePipelineState> fwd_m3[5], inv_m3[5], fwd_m5[5], inv_m5[5];
static id<MTLComputePipelineState> fwd_contig, mul_contig, prod_contig, crt_carry, carry_scan,
    carry_groups, carry_resolve;
static id<MTLBuffer> tables;
static NSArray<id<MTLCommandQueue>> *queues;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<id<MTLBuffer>> *reserved;
static uint64_t pool_bytes;
static uint64_t pool_limit = 6ull << 30;

static void copy(void *dst, const void *src, size_t bytes) {
    const size_t chunk = 4u << 20;
    if (bytes < 2 * chunk) {
        memcpy(dst, src, bytes);
        return;
    }
    size_t parts = (bytes + chunk - 1) / chunk;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        size_t start = i * chunk;
        size_t len = bytes - start < chunk ? bytes - start : chunk;
        memcpy((char *)dst + start, (const char *)src + start, len);
    });
}

static uint64_t pow_mod(uint64_t b, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    b %= p;
    while (e) {
        if (e & 1) r = r * b % p;
        b = b * b % p;
        e >>= 1;
    }
    return r;
}

static uint32_t generator(uint32_t p) {
    static const uint32_t factors[4] = {2, 3, 5, 7};
    for (uint32_t g = 2;; g++) {
        int ok = 1;
        for (int i = 0; i < 4; i++)
            if ((p - 1) % factors[i] == 0 && pow_mod(g, (p - 1) / factors[i], p) == 1) ok = 0;
        if (ok) return g;
    }
}

static void fill_tables(uint32_t *t, uint32_t p) {
    uint64_t w = pow_mod(generator(p), (p - 1) / ROOT_ORDER, p);
    uint64_t wi = pow_mod(w, p - 2, p);
    for (int dir = 0; dir < 2; dir++) {
        uint64_t root = dir ? wi : w;
        uint32_t *small = t + (dir ? INV_SMALL : FWD_SMALL);
        for (uint32_t h = 1; h <= 4096; h <<= 1) {
            uint64_t step = pow_mod(root, ROOT_ORDER / (2 * h), p);
            uint64_t v = 1;
            for (uint32_t j = 0; j < h; j++) {
                small[2 * (h + j)] = (uint32_t)v;
                small[2 * (h + j) + 1] = (uint32_t)((v << 32) / p);
                v = v * step % p;
            }
        }
        uint32_t *lo = t + (dir ? INV_LO : FWD_LO);
        uint32_t *hi = t + (dir ? INV_HI : FWD_HI);
        uint64_t big = pow_mod(root, 16384, p);
        uint64_t a = 1, b = 1;
        for (uint32_t i = 0; i < 16384; i++) {
            lo[i] = (uint32_t)((a << 32) % p);
            a = a * root % p;
        }
        for (uint32_t i = 0; i < 7680; i++) {
            hi[i] = (uint32_t)((b << 32) % p);
            b = b * big % p;
        }
    }
}

static NSString *string(const char *text) {
    return [[objc_getClass("NSString") alloc] initWithUTF8String:text];
}

static NSMutableArray *array(void) { return [objc_getClass("NSMutableArray") new]; }

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:string(name)];
    if (!fn) return nil;
    return [device newComputePipelineStateWithFunction:fn error:&err];
}

int pigpu_init(const char *source, size_t len, const uint8_t *metallib, size_t metallib_len) {
    double t0 = now_ms();
    if (!prof_start_ms) prof_start_ms = t0;
    if (!dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_LAZY))
        return -1;
    void *metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
    void *(*copy_devices)(void) = metal ? (void *(*)(void))dlsym(metal, "MTLCopyAllDevices") : NULL;
    id<MTLDevice> (*create_device)(void) =
        metal ? (id<MTLDevice>(*)(void))dlsym(metal, "MTLCreateSystemDefaultDevice") : NULL;
    if (!copy_devices && !create_device) return -1;
    uint64_t memsize = 0;
    size_t memsize_len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &memsize_len, NULL, 0) == 0 && memsize > 0) {
        uint64_t third = memsize / 3;
        if (third < (4ull << 30)) third = 4ull << 30;
        if (third > (16ull << 30)) third = 16ull << 30;
        pool_limit = third;
    }
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devices =
            copy_devices ? (__bridge_transfer NSArray<id<MTLDevice>> *)copy_devices() : nil;
        device = devices.count ? devices[0] : (create_device ? create_device() : nil);
        if (!device) return -1;
        double ti1 = now_ms();
        NSError *err = nil;
        id<MTLLibrary> lib = nil;
        int used_lib = 0;
        if (metallib && metallib_len > 0) {
            dispatch_data_t data = dispatch_data_create(
                metallib, metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            lib = [device newLibraryWithData:data error:&err];
            if (lib) used_lib = 1;
        }
        if (!lib) {
            NSString *src = [[objc_getClass("NSString") alloc] initWithBytes:source
                                                                      length:len
                                                                    encoding:NSUTF8StringEncoding];
            MTLCompileOptions *opts = [objc_getClass("MTLCompileOptions") new];
            opts.mathMode = MTLMathModeSafe;
            lib = [device newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) {
            fprintf(stderr, "pigpu: shader compile failed: %s\n",
                    err.localizedDescription.UTF8String);
            return -2;
        }
        double ti2 = now_ms();
        static const char *const names[] = {
            "fwd_strided_1",    "inv_strided_1",    "fwd_strided_2",    "inv_strided_2",
            "fwd_strided_3",    "inv_strided_3",    "fwd_strided_4",    "inv_strided_4",
            "fwd_strided_5",    "inv_strided_5",    "fwd_strided_6",    "inv_strided_6",
            "fwd_strided_7",    "inv_strided_7",    "fwd_strided_8",    "inv_strided_8",
            "fwd_strided_m3_0", "inv_strided_m3_0", "fwd_strided_m3_1", "inv_strided_m3_1",
            "fwd_strided_m3_2", "inv_strided_m3_2", "fwd_strided_m3_3", "inv_strided_m3_3",
            "fwd_strided_m3_4", "inv_strided_m3_4", "fwd_strided_m5_0", "inv_strided_m5_0",
            "fwd_strided_m5_1", "inv_strided_m5_1", "fwd_strided_m5_2", "inv_strided_m5_2",
            "fwd_strided_m5_3", "inv_strided_m5_3", "fwd_strided_m5_4", "inv_strided_m5_4",
            "fwd_contig",       "mul_contig",       "prod_contig",      "crt_carry",
            "carry_scan",       "carry_groups",     "carry_resolve",
        };
        const size_t n_pipes = sizeof(names) / sizeof(names[0]);
        __strong id<MTLComputePipelineState> pipes[sizeof(names) / sizeof(names[0])];
        __strong id<MTLComputePipelineState> *pipes_ptr = pipes;
        dispatch_apply(n_pipes, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t i) {
                           @autoreleasepool {
                               pipes_ptr[i] = pipeline(lib, names[i]);
                           }
                       });
        for (size_t i = 0; i < n_pipes; i++) {
            if (!pipes[i]) {
                fprintf(stderr, "pigpu: missing pipeline %s\n", names[i]);
                return -3;
            }
        }
        size_t idx = 0;
        for (int rb = 1; rb <= STRIDED_MAX; rb++) {
            fwd_strided[rb] = pipes[idx++];
            inv_strided[rb] = pipes[idx++];
        }
        for (int rb = 0; rb <= 4; rb++) {
            fwd_m3[rb] = pipes[idx++];
            inv_m3[rb] = pipes[idx++];
        }
        for (int rb = 0; rb <= 4; rb++) {
            fwd_m5[rb] = pipes[idx++];
            inv_m5[rb] = pipes[idx++];
        }
        fwd_contig = pipes[idx++];
        mul_contig = pipes[idx++];
        prod_contig = pipes[idx++];
        crt_carry = pipes[idx++];
        carry_scan = pipes[idx++];
        carry_groups = pipes[idx++];
        carry_resolve = pipes[idx++];
        tables = [device newBufferWithLength:3 * TBL_STRIDE * 4
                                     options:MTLResourceStorageModeShared];
        for (int i = 0; i < 3; i++)
            fill_tables((uint32_t *)tables.contents + i * TBL_STRIDE, PRIMES[i]);
        NSMutableArray *qs = array();
        for (int i = 0; i < 16; i++) [qs addObject:[device newCommandQueue]];
        queues = qs;
        reserved = array();
        prof_init_ms = now_ms() - t0;
        if (prof_enabled()) {
            fprintf(stderr, "  init_breakdown: dev=%.1fms lib(pre=%d)=%.1fms pipes+rest=%.1fms\n",
                    ti1 - t0, used_lib, ti2 - ti1, now_ms() - ti2);
        }
        return 0;
    }
}

static uint64_t size_class(uint64_t bytes) {
    uint64_t len = 16384;
    while (len < bytes) len <<= 1;
    if (len <= 16384) return len;
    uint64_t step = len / 16;
    return (bytes + step - 1) / step * step;
}

enum { POOL_CLASSES = 256 };
static NSMutableArray<id<MTLBuffer>> *buckets[POOL_CLASSES];

static int class_index(uint64_t len) {
    if (len <= 16384) return 0;
    int octave = 63 - __builtin_clzll(len - 1) + 1;
    uint64_t step = (1ull << octave) / 16;
    int index = 1 + (octave - 15) * 8 + (int)(len / step) - 9;
    return index < POOL_CLASSES ? index : -1;
}

static id<MTLBuffer> take(uint64_t bytes) {
    bytes = size_class(bytes);
    id<MTLBuffer> buf = nil;
    pthread_mutex_lock(&pool_lock);
    for (NSUInteger i = 0; i < reserved.count; i++) {
        if (reserved[i].length == bytes) {
            buf = reserved[i];
            pool_bytes -= buf.length;
            [reserved removeObjectAtIndex:i];
            break;
        }
    }
    int index = class_index(bytes);
    // Reuse a warm pooled buffer up to ~2x larger (8 classes = 1 octave) rather
    // than allocating and zero-faulting a fresh buffer on the critical path.
    for (int k = 0; !buf && index >= 0 && k < 9 && index + k < POOL_CLASSES; k++) {
        NSMutableArray<id<MTLBuffer>> *bucket = buckets[index + k];
        if (bucket.count) {
            buf = bucket.lastObject;
            [bucket removeLastObject];
            pool_bytes -= buf.length;
        }
    }
    pthread_mutex_unlock(&pool_lock);
    if (!buf) buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return buf;
}

static void give(id<MTLBuffer> buf) {
    if (!buf || buf.length > pool_limit) return;
    int index = class_index(buf.length);
    if (index < 0) return;
    pthread_mutex_lock(&pool_lock);
    for (int i = POOL_CLASSES - 1; i >= 0 && pool_bytes + buf.length > pool_limit; i--) {
        NSMutableArray<id<MTLBuffer>> *bucket = buckets[i];
        while (i != index && bucket.count && pool_bytes + buf.length > pool_limit) {
            pool_bytes -= bucket[0].length;
            [bucket removeObjectAtIndex:0];
        }
    }
    if (!buckets[index]) buckets[index] = array();
    [buckets[index] addObject:buf];
    pool_bytes += buf.length;
    pthread_mutex_unlock(&pool_lock);
}

void pigpu_reserve(uint64_t limbs) {
    double t0 = now_ms();
    uint64_t L = pigpu_smooth_len(2 * limbs - 1);
    if (L == 0) L = SMOOTH_LENS[NUM_SMOOTH - 1];
    // Only pre-map huge top-level transform buffers (>= 120MB each); smaller
    // runs (e.g. 10M digits) finish faster without paying blit contention.
    if (L < (5ull << 21)) return;
    @autoreleasepool {
        NSMutableArray<id<MTLBuffer>> *bufs = array();
        uint64_t total = 0;
        uint64_t bytes = size_class(3ull * L * 4);
        for (int i = 0; i < 4; i++) {
            if (total + bytes > pool_limit / 2) break;
            id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
            if (!buf) return;
            [bufs addObject:buf];
            total += bytes;
        }
        if (!bufs.count) return;
        id<MTLCommandBuffer> cmd = [queues[15] commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        for (id<MTLBuffer> buf in bufs) [blit fillBuffer:buf range:NSMakeRange(0, buf.length) value:0];
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        pthread_mutex_lock(&pool_lock);
        [reserved addObjectsFromArray:bufs];
        pool_bytes += total;
        pthread_mutex_unlock(&pool_lock);
        prof_reserve_ms = now_ms() - t0;
    }
}

enum { PAGE_BYTES = 16384, ZEROCOPY_IN_MIN = 4u << 20 };

typedef struct {
    __strong id<MTLBuffer> buf;
    NSUInteger off;
    int pooled;
} View;

static View wrap_input(const void *ptr, size_t bytes) {
    if (bytes >= ZEROCOPY_IN_MIN) {
        uintptr_t addr = (uintptr_t)ptr;
        uintptr_t aligned = addr & ~(uintptr_t)(PAGE_BYTES - 1);
        NSUInteger off = (NSUInteger)(addr - aligned);
        size_t len = (off + bytes + PAGE_BYTES - 1) & ~(size_t)(PAGE_BYTES - 1);
        id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:(void *)aligned
                                                      length:len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (buf) return (View){buf, off, 0};
    }
    id<MTLBuffer> buf = take(bytes);
    copy(buf.contents, ptr, bytes);
    return (View){buf, 0, 1};
}

static View wrap_output(void *ptr, size_t bytes) {
    (void)ptr;
    return (View){take(bytes), 0, 1};
}

static void finish_output(View *v, void *dst, size_t bytes, int status) {
    if (v->pooled) {
        if (status == 0 && bytes > 0) copy(dst, v->buf.contents, bytes);
        give(v->buf);
    }
    v->buf = nil;
}

static void release_view(View *v) {
    if (v->pooled) give(v->buf);
    v->buf = nil;
}

static void dispatch_offs(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                          Params *pp, __unsafe_unretained id<MTLBuffer> bufs[6],
                          const NSUInteger offs[6], uint32_t groups, uint32_t prime_count,
                          uint32_t threads) {
    for (int i = 0; i < 6; i++)
        if (bufs[i]) [enc setBuffer:bufs[i] offset:offs[i] atIndex:i];
    [enc setComputePipelineState:ps];
    [enc setBytes:pp length:sizeof(Params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, prime_count, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

static void dispatch_off(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                         Params *pp, __unsafe_unretained id<MTLBuffer> bufs[6], NSUInteger off1,
                         uint32_t groups, uint32_t prime_count, uint32_t threads) {
    NSUInteger offs[6] = {0, off1, 0, 0, 0, 0};
    dispatch_offs(enc, ps, pp, bufs, offs, groups, prime_count, threads);
}

static void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                     Params *pp, __unsafe_unretained id<MTLBuffer> bufs[6], uint32_t groups,
                     uint32_t prime_count, uint32_t threads) {
    dispatch_off(enc, ps, pp, bufs, 0, groups, prime_count, threads);
}

static void dispatch_batch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                           Params *pp, __unsafe_unretained id<MTLBuffer> bufs[6],
                           id<MTLBuffer> meta, NSUInteger meta_off, uint32_t gx, uint32_t gy,
                           uint32_t gz, uint32_t threads) {
    for (int i = 0; i < 6; i++)
        if (bufs[i]) [enc setBuffer:bufs[i] offset:0 atIndex:i];
    [enc setBuffer:meta offset:meta_off atIndex:6];
    [enc setComputePipelineState:ps];
    [enc setBytes:pp length:sizeof(Params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

typedef struct {
    uint32_t m;          // 1, 3, or 5
    uint32_t rb;         // 1..8 for m==1, 0..4 for m==3,5
    uint32_t nq;         // block length handled by this pass
    uint32_t inner_s;    // row stride
    uint32_t s_bits;     // log2(inner_s) if power of two, else 0 (outermost block=0)
    uint32_t exp_step;   // ROOT_ORDER / nq
    uint32_t r_exp_step; // ROOT_ORDER / (m << rb)
    uint32_t groups;
    uint32_t threads;
} Pass;

typedef struct {
    int count;
    Pass pass[4];
} Plan;

static void add_pass(Plan *plan, uint64_t L, uint32_t m, uint32_t rb, uint64_t nq) {
    Pass *p = &plan->pass[plan->count++];
    uint64_t R = (uint64_t)m << rb;
    uint64_t inner_s = nq / R;
    p->m = m;
    p->rb = rb;
    p->nq = (uint32_t)nq;
    p->inner_s = (uint32_t)inner_s;
    p->s_bits = (inner_s & (inner_s - 1)) == 0 ? (uint32_t)__builtin_ctzll(inner_s) : 0u;
    p->exp_step = (uint32_t)(ROOT_ORDER / nq);
    p->r_exp_step = (uint32_t)(ROOT_ORDER / R);
    if (m == 1) {
        p->groups = (uint32_t)(L / (32ull << rb));
        p->threads = rb > 4 ? (2u << rb) : 32u;
    } else if (rb == 0) {
        p->groups = (uint32_t)(L / (128ull * m));
        p->threads = 128u;
    } else {
        p->groups = (uint32_t)(L / (32ull * R));
        p->threads = m * 32u;
    }
}

static Plan plan_for_len(uint64_t L) {
    Plan plan = {0};
    uint32_t k = (uint32_t)__builtin_ctzll(L);
    uint32_t M = (uint32_t)(L >> k);
    uint32_t rem = k - CONTIG_BITS;
    uint64_t nq = L;
    if (M == 15) {
        uint32_t rb0, rb1;
        if (rem <= 8) {
            rb0 = rem / 2;
            rb1 = rem - rb0;
        } else {
            // Leave 6 bits for the m=1 pass (highest bandwidth) instead of rb=1..2.
            uint32_t m_rem = rem >= 6 ? rem - 6 : 0;
            rb0 = m_rem / 2;
            rb1 = m_rem - rb0;
        }
        add_pass(&plan, L, 3, rb0, nq);
        nq /= (3ull << rb0);
        rem -= rb0;
        add_pass(&plan, L, 5, rb1, nq);
        nq /= (5ull << rb1);
        rem -= rb1;
    } else if (M == 3 || M == 5) {
        uint32_t rb0;
        if (rem <= 4) {
            rb0 = rem;
        } else if (rem <= 10) {
            // Leave 6 bits for the m=1 pass (highest bandwidth) when possible.
            rb0 = rem >= 6 ? rem - 6 : 0;
            if (rb0 > 4) rb0 = 4;
        } else {
            rb0 = 4;
        }
        add_pass(&plan, L, M, rb0, nq);
        nq /= ((uint64_t)M << rb0);
        rem -= rb0;
    }
    if (rem > 0) {
        int passes = (rem + STRIDED_MAX - 1) / STRIDED_MAX;
        for (int i = 0; i < passes; i++) {
            uint32_t rb = (rem + (passes - i) - 1) / (passes - i);
            add_pass(&plan, L, 1, rb, nq);
            nq >>= rb;
            rem -= rb;
        }
    }
    return plan;
}

static id<MTLComputePipelineState> fwd_pipe(const Pass *p) {
    if (p->m == 1) return fwd_strided[p->rb];
    if (p->m == 3) return fwd_m3[p->rb];
    return fwd_m5[p->rb];
}

static id<MTLComputePipelineState> inv_pipe(const Pass *p) {
    if (p->m == 1) return inv_strided[p->rb];
    if (p->m == 3) return inv_m3[p->rb];
    return inv_m5[p->rb];
}

static void barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void fill_pass_params(Params *pp, const Pass *p) {
    pp->nq = p->nq;
    pp->inner_s = p->inner_s;
    pp->s_bits = p->s_bits;
    pp->exp_step = p->exp_step;
    pp->r_exp_step = p->r_exp_step;
}

static void fwd_strided_pass(id<MTLComputeCommandEncoder> c, id<MTLBuffer> work,
                             const View *input, uint32_t words, const Plan *plan, int pass_idx,
                             Params base) {
    __unsafe_unretained id<MTLBuffer> bufs[6] = {work, input->buf, tables, nil, nil, nil};
    const Pass *p = &plan->pass[pass_idx];
    Params pp = base;
    fill_pass_params(&pp, p);
    pp.in_words = words;
    if (pp.raw_words == 0) pp.raw_words = words;
    pp.flags = pass_idx == 0 ? FLAG_INPUT : 0;
    dispatch_off(c, fwd_pipe(p), &pp, bufs, input->off, p->groups, 3, p->threads);
}

static void fwd_contig_pass(id<MTLComputeCommandEncoder> c, id<MTLBuffer> work,
                            const View *input, uint32_t words, const Plan *plan, Params base,
                            id<MTLComputePipelineState> last, id<MTLBuffer> other,
                            id<MTLBuffer> acc) {
    __unsafe_unretained id<MTLBuffer> bufs[6] = {work, input->buf, tables, nil, other, acc};
    Params pp = base;
    pp.in_words = words;
    if (pp.raw_words == 0) pp.raw_words = words;
    pp.flags |= plan->count == 0 ? (FLAG_INPUT | FLAG_SCALE) : 0;
    dispatch_off(c, last, &pp, bufs, input->off, base.stride >> CONTIG_BITS, 3, 256);
}

static void inv_strided_pass(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> work,
                             const Plan *plan, int pass_idx, Params base) {
    __unsafe_unretained id<MTLBuffer> ibufs[6] = {work, nil, tables, nil, nil, nil};
    const Pass *p = &plan->pass[pass_idx];
    Params pp = base;
    fill_pass_params(&pp, p);
    pp.flags = pass_idx == plan->count - 1 ? FLAG_SCALE : 0;
    dispatch(enc, inv_pipe(p), &pp, ibufs, p->groups, 3, p->threads);
}

static void forward(id<MTLComputeCommandEncoder> c, id<MTLBuffer> work, const View *input,
                    uint32_t words, const Plan *plan, Params base,
                    id<MTLComputePipelineState> last, id<MTLBuffer> other, id<MTLBuffer> acc) {
    for (int i = 0; i < plan->count; i++) {
        fwd_strided_pass(c, work, input, words, plan, i, base);
        barrier(c);
    }
    fwd_contig_pass(c, work, input, words, plan, base, last, other, acc);
}

static void inverse_passes(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> work,
                           const Plan *plan, Params base) {
    for (int i = plan->count - 1; i >= 0; i--) {
        barrier(enc);
        inv_strided_pass(enc, work, plan, i, base);
    }
}

static void recombine(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> work, Params base,
                      id<MTLBuffer> outw, id<MTLBuffer> carry, id<MTLBuffer> totals) {
    __unsafe_unretained id<MTLBuffer> cbufs[6] = {work, outw, carry, nil, totals, nil};
    uint32_t groups = (base.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
    uint32_t simd_tgs = (base.nblocks + 7) / 8;
    dispatch(enc, crt_carry, &base, cbufs, simd_tgs, 1, 256);
    barrier(enc);
    dispatch(enc, carry_scan, &base, cbufs, groups, 1, SCAN_GROUP);
    barrier(enc);
    if (groups > 1) {
        dispatch(enc, carry_groups, &base, cbufs, 1, 1, 32);
        barrier(enc);
    }
    dispatch(enc, carry_resolve, &base, cbufs, simd_tgs, 1, 256);
}

static void inverse(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> work, const Plan *plan,
                    Params base, id<MTLBuffer> outw, id<MTLBuffer> carry, id<MTLBuffer> totals) {
    inverse_passes(enc, work, plan, base);
    barrier(enc);
    recombine(enc, work, base, outw, carry, totals);
}

static Params params_for_len(uint64_t L, uint64_t nw, uint32_t flags) {
    Params base = {0};
    base.stride = (uint32_t)L;
    base.nw = (uint32_t)nw;
    base.flags = flags;
    base.nblocks = (uint32_t)((nw + CARRY_BLOCK - 1) / CARRY_BLOCK);
    for (int i = 0; i < 3; i++) {
        uint64_t p = PRIMES[i];
        base.scale[i] = (uint32_t)(pow_mod(L % p, p - 2, p) * pow_mod(2, 64, p) % p);
    }
    return base;
}

static id<MTLCommandQueue> next_queue(void) {
    static _Atomic uint32_t next;
    return queues[next++ % queues.count];
}

int pigpu_mul(uint64_t *out, const uint64_t *a, size_t an, const uint64_t *b, size_t bn) {
    if (!device || an == 0 || bn == 0) return -1;
    uint64_t na = 2 * (uint64_t)an, nb = 2 * (uint64_t)bn, nw = na + nb;
    uint64_t L = pigpu_smooth_len(nw - 1);
    if (L == 0) return -1;
    int square = a == b && an == bn;
    int sidx = smooth_index(L);
    @autoreleasepool {
        Params base = params_for_len(L, nw, 0);
        uint32_t groups = (base.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        double t0 = prof_enabled() ? now_ms() : 0;
        id<MTLBuffer> work_a = square ? nil : take(3 * L * 4);
        id<MTLBuffer> work_b = take(3 * L * 4);
        id<MTLBuffer> carry = take((uint64_t)base.nblocks * 4);
        id<MTLBuffer> totals = take((uint64_t)(groups + 1) * 4);
        double t1 = prof_enabled() ? now_ms() : 0;
        View in_a = wrap_input(a, an * 8);
        View in_b = square ? (View){nil, 0, 0} : wrap_input(b, bn * 8);
        View outw = wrap_output(out, nw * 4);
        double t2 = prof_enabled() ? now_ms() : 0;

        Plan plan = plan_for_len(L);
        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (square) {
            Params sq = base;
            sq.flags = FLAG_SQUARE;
            for (int i = 0; i < plan.count; i++) {
                fwd_strided_pass(enc, work_b, &in_a, (uint32_t)na, &plan, i, sq);
                barrier(enc);
            }
            fwd_contig_pass(enc, work_b, &in_a, (uint32_t)na, &plan, sq, mul_contig, work_b, nil);
        } else {
            for (int i = 0; i < plan.count; i++) {
                fwd_strided_pass(enc, work_a, &in_a, (uint32_t)na, &plan, i, base);
                fwd_strided_pass(enc, work_b, &in_b, (uint32_t)nb, &plan, i, base);
                barrier(enc);
            }
            fwd_contig_pass(enc, work_a, &in_a, (uint32_t)na, &plan, base, fwd_contig, nil, nil);
            barrier(enc);
            fwd_contig_pass(enc, work_b, &in_b, (uint32_t)nb, &plan, base, mul_contig, work_a, nil);
        }
        inverse(enc, work_b, &plan, base, outw.buf, carry, totals);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double t3 = prof_enabled() ? now_ms() : 0;
        int status = cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
        finish_output(&outw, out, nw * 4, status);
        if (prof_enabled()) {
            double t4 = now_ms();
            atomic_fetch_add(&prof_calls, 1);
            atomic_fetch_add(&prof_take_ns, (uint64_t)((t1 - t0) * 1e6));
            atomic_fetch_add(&prof_copy_in_ns, (uint64_t)((t2 - t1) * 1e6));
            atomic_fetch_add(&prof_wait_ns, (uint64_t)((t3 - t2) * 1e6));
            atomic_fetch_add(&prof_gpu_ns, (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
            atomic_fetch_add(&prof_copy_out_ns, (uint64_t)((t4 - t3) * 1e6));
            atomic_fetch_add(&prof_bytes_in, an * 8 + (square ? 0 : bn * 8));
            atomic_fetch_add(&prof_bytes_out, nw * 4);
            if (sidx >= 0) {
                atomic_fetch_add(&prof_by_idx_calls[sidx], 1);
                atomic_fetch_add(&prof_by_idx_gpu_ns[sidx],
                                 (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
                atomic_fetch_add(&prof_by_idx_wall_ns[sidx], (uint64_t)((t4 - t0) * 1e6));
            }
        }
        release_view(&in_a);
        release_view(&in_b);
        give(work_a);
        give(work_b);
        give(carry);
        give(totals);
        return status;
    }
}

void *pigpu_prepare(const uint64_t *b, size_t bn, uint64_t L) {
    if (!device || bn == 0 || smooth_index(L) < 0) return NULL;
    uint64_t nb = 2 * (uint64_t)bn;
    @autoreleasepool {
        id<MTLBuffer> work = [device newBufferWithLength:3ull * L * 4
                                                 options:MTLResourceStorageModeShared];
        if (!work) return NULL;
        View in_b = wrap_input(b, bn * 8);
        Params base = params_for_len(L, 0, 0);
        Plan plan = plan_for_len(L);
        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        forward(enc, work, &in_b, (uint32_t)nb, &plan, base, fwd_contig, nil, nil);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        release_view(&in_b);
        if (cmd.status != MTLCommandBufferStatusCompleted) return NULL;
        return (__bridge_retained void *)work;
    }
}

void pigpu_release(void *prepared) {
    if (prepared) (void)(__bridge_transfer id<MTLBuffer>)prepared;
}

int pigpu_mul_prepared(uint64_t *out, const uint64_t *a, size_t an, void *prepared, size_t bn,
                       uint64_t L) {
    if (!device || !prepared || an == 0 || smooth_index(L) < 0) return -1;
    uint64_t na = 2 * (uint64_t)an, nw = na + 2 * (uint64_t)bn;
    if (nw - 1 > L) return -1;
    id<MTLBuffer> other = (__bridge id<MTLBuffer>)prepared;
    int sidx = smooth_index(L);
    @autoreleasepool {
        Params base = params_for_len(L, nw, 0);
        uint32_t groups = (base.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        double t0 = prof_enabled() ? now_ms() : 0;
        id<MTLBuffer> work = take(3ull * L * 4);
        id<MTLBuffer> carry = take((uint64_t)base.nblocks * 4);
        id<MTLBuffer> totals = take((uint64_t)(groups + 1) * 4);
        double t1 = prof_enabled() ? now_ms() : 0;
        View in_a = wrap_input(a, an * 8);
        View outw = wrap_output(out, nw * 4);
        double t2 = prof_enabled() ? now_ms() : 0;
        Plan plan = plan_for_len(L);
        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        forward(enc, work, &in_a, (uint32_t)na, &plan, base, mul_contig, other, nil);
        inverse(enc, work, &plan, base, outw.buf, carry, totals);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double t3 = prof_enabled() ? now_ms() : 0;
        int status = cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
        finish_output(&outw, out, nw * 4, status);
        if (prof_enabled()) {
            double t4 = now_ms();
            atomic_fetch_add(&prof_calls, 1);
            atomic_fetch_add(&prof_take_ns, (uint64_t)((t1 - t0) * 1e6));
            atomic_fetch_add(&prof_copy_in_ns, (uint64_t)((t2 - t1) * 1e6));
            atomic_fetch_add(&prof_wait_ns, (uint64_t)((t3 - t2) * 1e6));
            atomic_fetch_add(&prof_gpu_ns, (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
            atomic_fetch_add(&prof_copy_out_ns, (uint64_t)((t4 - t3) * 1e6));
            atomic_fetch_add(&prof_bytes_in, an * 8);
            atomic_fetch_add(&prof_bytes_out, nw * 4);
            if (sidx >= 0) {
                atomic_fetch_add(&prof_by_idx_calls[sidx], 1);
                atomic_fetch_add(&prof_by_idx_gpu_ns[sidx],
                                 (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
                atomic_fetch_add(&prof_by_idx_wall_ns[sidx], (uint64_t)((t4 - t0) * 1e6));
            }
        }
        release_view(&in_a);
        give(work);
        give(carry);
        give(totals);
        return status;
    }
}

static size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

int pigpu_mul_prepared_cyclic_batch(uint64_t *const *outs, const uint64_t *const *as,
                                    const size_t *ans, const size_t *skip_limbs,
                                    const size_t *keep_limbs, size_t count, void *prepared,
                                    uint64_t L) {
    int sidx = smooth_index(L);
    if (!device || !prepared || count == 0 || sidx < 0) return -1;
    for (size_t k = 0; k < count; k++) {
        uint64_t na = 2 * (uint64_t)ans[k];
        uint64_t nw = 2 * (uint64_t)(skip_limbs[k] + keep_limbs[k]);
        if (ans[k] == 0 || na > L || nw > L) return -1;
    }
    id<MTLBuffer> other = (__bridge id<MTLBuffer>)prepared;
    Plan plan = plan_for_len(L);
    size_t work_stride = (size_t)(3 * L * 4);
    size_t max_batch = (size_t)((24ull << 20) / work_stride);
    if (max_batch < 1) max_batch = 1;
    if (max_batch > 256) max_batch = 256;

    typedef struct {
        id<MTLCommandBuffer> cmd;
        id<MTLBuffer> work, in_buf, out_buf, carry, totals, meta;
        size_t base_i, b;
        size_t out_off[256];
        double t0, t1, t2;
        uint64_t bin, bout;
    } Slot;
    Slot slots[2] = {{0}, {0}};
    int status = 0;
    int slot_idx = 0;
    Params base_p = params_for_len(L, 0, 0);

    for (size_t base_i = 0; base_i < count || slots[0].cmd || slots[1].cmd;) {
        Slot *s = &slots[slot_idx];
        if (s->cmd) {
            [s->cmd waitUntilCompleted];
            double t3 = prof_enabled() ? now_ms() : 0;
            int st = s->cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
            if (st == 0) {
                const char *obase = (const char *)s->out_buf.contents;
                for (size_t k = 0; k < s->b; k++) {
                    size_t idx = s->base_i + k;
                    copy(outs[idx],
                         (const uint64_t *)(obase + s->out_off[k]) + skip_limbs[idx],
                         keep_limbs[idx] * 8);
                }
            } else if (status == 0) {
                status = st;
            }
            if (prof_enabled()) {
                double t4 = now_ms();
                atomic_fetch_add(&prof_calls, 1);
                atomic_fetch_add(&prof_take_ns, (uint64_t)((s->t1 - s->t0) * 1e6));
                atomic_fetch_add(&prof_copy_in_ns, (uint64_t)((s->t2 - s->t1) * 1e6));
                atomic_fetch_add(&prof_wait_ns, (uint64_t)((t3 - s->t2) * 1e6));
                atomic_fetch_add(&prof_gpu_ns,
                                 (uint64_t)((s->cmd.GPUEndTime - s->cmd.GPUStartTime) * 1e9));
                atomic_fetch_add(&prof_copy_out_ns, (uint64_t)((t4 - t3) * 1e6));
                atomic_fetch_add(&prof_bytes_in, s->bin);
                atomic_fetch_add(&prof_bytes_out, s->bout);
                atomic_fetch_add(&prof_by_idx_calls[sidx], 1);
                atomic_fetch_add(&prof_by_idx_gpu_ns[sidx],
                                 (uint64_t)((s->cmd.GPUEndTime - s->cmd.GPUStartTime) * 1e9));
                atomic_fetch_add(&prof_by_idx_wall_ns[sidx], (uint64_t)((t4 - s->t0) * 1e6));
            }
            give(s->work);
            give(s->in_buf);
            give(s->out_buf);
            give(s->carry);
            give(s->totals);
            give(s->meta);
            s->cmd = nil;
            s->work = s->in_buf = s->out_buf = s->carry = s->totals = s->meta = nil;
        }
        if (base_i < count && status == 0) {
            size_t b = count - base_i < max_batch ? count - base_i : max_batch;
            @autoreleasepool {
                s->base_i = base_i;
                s->b = b;
                s->t0 = prof_enabled() ? now_ms() : 0;
                uint32_t bna[256], bnw[256], bnblocks[256];
                size_t in_off[256], carry_off[256], tot_off[256];
                size_t in_total = 0, out_total = 0, carry_total = 0, tot_total = 0;
                uint32_t max_tgs = 0, max_groups = 0;
                uint64_t bin = 0, bout = 0;
                for (size_t k = 0; k < b; k++) {
                    size_t idx = base_i + k;
                    uint64_t nw = 2 * (uint64_t)(skip_limbs[idx] + keep_limbs[idx]);
                    uint32_t nb = (uint32_t)((nw + CARRY_BLOCK - 1) / CARRY_BLOCK);
                    uint32_t grps = (nb + SCAN_GROUP - 1) / SCAN_GROUP;
                    uint32_t tgs = (nb + 7) / 8;
                    if (tgs > max_tgs) max_tgs = tgs;
                    if (grps > max_groups) max_groups = grps;
                    bna[k] = (uint32_t)(2 * ans[idx]);
                    bnw[k] = (uint32_t)nw;
                    bnblocks[k] = nb;
                    in_off[k] = in_total;
                    in_total += align256(ans[idx] * 8);
                    s->out_off[k] = out_total;
                    out_total += align256(nw * 4);
                    carry_off[k] = carry_total;
                    carry_total += align256((size_t)nb * 4);
                    tot_off[k] = tot_total;
                    tot_total += align256((size_t)(grps + 1) * 4);
                    bin += ans[idx] * 8;
                    bout += keep_limbs[idx] * 8;
                }
                size_t meta_half = align256(b * sizeof(BatchItem));
                s->bin = bin;
                s->bout = bout;
                s->work = take(b * work_stride);
                s->in_buf = take(in_total);
                s->out_buf = take(out_total);
                s->carry = take(carry_total);
                s->totals = take(tot_total);
                s->meta = take(2 * meta_half);
                s->t1 = prof_enabled() ? now_ms() : 0;
                char *ibase = (char *)s->in_buf.contents;
                BatchItem *bi_ntt = (BatchItem *)s->meta.contents;
                BatchItem *bi_crt = (BatchItem *)((char *)s->meta.contents + meta_half);
                for (size_t k = 0; k < b; k++) {
                    size_t idx = base_i + k;
                    copy(ibase + in_off[k], as[idx], ans[idx] * 8);
                    bi_ntt[k] = (BatchItem){
                        .data_off = (uint32_t)((k * work_stride) >> 2),
                        .in_off = (uint32_t)(in_off[k] >> 2),
                        .aux1_off = 0,
                        .aux2_off = 0,
                        .in_words = bna[k],
                        .raw_words = bna[k],
                        .shift_words = 0,
                        .shift_bits = 0,
                        .flags_or = 0,
                    };
                    bi_crt[k] = (BatchItem){
                        .data_off = (uint32_t)((k * work_stride) >> 2),
                        .in_off = (uint32_t)(s->out_off[k] >> 2),
                        .aux1_off = (uint32_t)(carry_off[k] >> 2),
                        .aux2_off = (uint32_t)(tot_off[k] >> 2),
                        .in_words = bnw[k],
                        .raw_words = bnblocks[k],
                        .shift_words = 0,
                        .shift_bits = 0,
                        .flags_or = 0,
                    };
                }
                s->t2 = prof_enabled() ? now_ms() : 0;
                id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc =
                    [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                uint32_t bz = (uint32_t)b;
                for (int pi = 0; pi < plan.count; pi++) {
                    const Pass *ps = &plan.pass[pi];
                    __unsafe_unretained id<MTLBuffer> bufs[6] = {s->work, s->in_buf, tables, nil,
                                                                 nil, nil};
                    Params pp = base_p;
                    fill_pass_params(&pp, ps);
                    pp.flags = FLAG_BATCH | (pi == 0 ? FLAG_INPUT : 0);
                    dispatch_batch(enc, fwd_pipe(ps), &pp, bufs, s->meta, 0, ps->groups, 3, bz,
                                   ps->threads);
                    barrier(enc);
                }
                {
                    __unsafe_unretained id<MTLBuffer> bufs[6] = {s->work, s->in_buf, tables, nil,
                                                                 other, nil};
                    Params pp = base_p;
                    pp.flags = FLAG_BATCH | (plan.count == 0 ? (FLAG_INPUT | FLAG_SCALE) : 0);
                    dispatch_batch(enc, mul_contig, &pp, bufs, s->meta, 0,
                                   base_p.stride >> CONTIG_BITS, 3, bz, 256);
                }
                for (int pi = plan.count - 1; pi >= 0; pi--) {
                    barrier(enc);
                    const Pass *ps = &plan.pass[pi];
                    __unsafe_unretained id<MTLBuffer> bufs[6] = {s->work, nil, tables, nil, nil,
                                                                 nil};
                    Params pp = base_p;
                    fill_pass_params(&pp, ps);
                    pp.flags = FLAG_BATCH | (pi == plan.count - 1 ? FLAG_SCALE : 0);
                    dispatch_batch(enc, inv_pipe(ps), &pp, bufs, s->meta, 0, ps->groups, 3, bz,
                                   ps->threads);
                }
                barrier(enc);
                {
                    __unsafe_unretained id<MTLBuffer> cb[6] = {s->work, s->out_buf, s->carry, nil,
                                                               s->totals, nil};
                    Params pp = base_p;
                    pp.flags = FLAG_BATCH;
                    dispatch_batch(enc, crt_carry, &pp, cb, s->meta, meta_half, max_tgs, 1, bz,
                                   256);
                    barrier(enc);
                    dispatch_batch(enc, carry_scan, &pp, cb, s->meta, meta_half, max_groups, 1, bz,
                                   SCAN_GROUP);
                    barrier(enc);
                    if (max_groups > 1) {
                        dispatch_batch(enc, carry_groups, &pp, cb, s->meta, meta_half, 1, 1, bz,
                                       32);
                        barrier(enc);
                    }
                    dispatch_batch(enc, carry_resolve, &pp, cb, s->meta, meta_half, max_tgs, 1, bz,
                                   256);
                }
                [enc endEncoding];
                [cmd commit];
                s->cmd = cmd;
            }
            base_i += b;
        }
        slot_idx ^= 1;
    }
    return status;
}

static uint64_t words_for(size_t limbs, uint64_t shift) {
    return shift / 32 + 2 * (uint64_t)limbs + (shift % 32 ? 1 : 0);
}

typedef struct {
    const uint64_t *limbs;
    size_t len;
} Operand;

// One binary-splitting merge: t = (t1 << shift) q2 +- p1 t2, p = p1 p2 and
// q = q1 q2 on magnitudes, with p skipped when p2 is empty.
int pigpu_merge(const Operand *t1, uint64_t shift, const Operand *q2, const Operand *p1,
                const Operand *t2, const Operand *p2, const Operand *q1, int subtract,
                uint64_t *t, size_t t_len, uint64_t *p, size_t p_len, uint64_t *q,
                size_t q_len) {
    if (!device || !t1->len || !q2->len || !p1->len || !t2->len || !q1->len) return -1;
    int need_p = p2->len != 0;
    uint64_t w_t1 = words_for(t1->len, shift), w_q2 = 2 * (uint64_t)q2->len,
             w_p1 = 2 * (uint64_t)p1->len, w_t2 = 2 * (uint64_t)t2->len,
             w_p2 = 2 * (uint64_t)p2->len, w_q1 = 2 * (uint64_t)q1->len;
    uint64_t c_x = w_t1 + w_q2 - 1, c_y = w_p1 + w_t2 - 1;
    uint64_t c_t = c_x > c_y ? c_x : c_y;
    uint64_t Lt = pigpu_smooth_len(c_t);
    uint64_t Lp = need_p ? pigpu_smooth_len(w_p1 + w_p2 - 1) : Lt;
    uint64_t Lq = pigpu_smooth_len(w_q1 + w_q2 - 1);
    if (Lt == 0 || Lp == 0 || Lq == 0) return -1;
    // Share q2's and p1's transforms with t whenever p or q fits in Lt and is at least
    // half of Lt (sharing saves an entire forward transform of p1/q2).
    if (need_p && Lp < Lt && Lp * 2 >= Lt) Lp = Lt;
    if (Lq < Lt && Lq * 2 >= Lt) Lq = Lt;
    int share_p = need_p && Lp == Lt, share_q = Lq == Lt;
    uint64_t nw_t = 2 * (uint64_t)t_len, nw_p = 2 * (uint64_t)p_len, nw_q = 2 * (uint64_t)q_len;
    uint64_t Lmax = Lt;
    if (Lp > Lmax) Lmax = Lp;
    if (Lq > Lmax) Lmax = Lq;
    int sidx = smooth_index(Lt);
    @autoreleasepool {
        Params rt = params_for_len(Lt, nw_t, subtract ? FLAG_SIGNED : 0);
        Params rp = params_for_len(Lp, nw_p, 0);
        Params rq = params_for_len(Lq, nw_q, 0);
        uint32_t groups_t = (rt.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        uint32_t groups_p = (rp.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        uint32_t groups_q = (rq.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;

        double pt0 = prof_enabled() ? now_ms() : 0;
        int full_conc = Lmax <= (5ull << 16);
        id<MTLBuffer> fq2 = take(3 * Lmax * 4), fp1 = take(3 * Lmax * 4),
                      wa = take(3 * Lmax * 4), wb = take(3 * Lmax * 4);
        id<MTLBuffer> wq = full_conc ? take(3 * Lq * 4) : nil;
        id<MTLBuffer> wp = full_conc && need_p ? take(3 * Lp * 4) : nil;
        id<MTLBuffer> wq2 = full_conc && !share_q ? take(3 * Lq * 4) : nil;
        id<MTLBuffer> wp1 = full_conc && need_p && !share_p ? take(3 * Lp * 4) : nil;
        uint32_t nblocks = rt.nblocks > rp.nblocks ? rt.nblocks : rp.nblocks;
        if (rq.nblocks > nblocks) nblocks = rq.nblocks;
        id<MTLBuffer> carry = take((uint64_t)nblocks * 4);
        id<MTLBuffer> carry_p = full_conc && need_p ? take((uint64_t)rp.nblocks * 4) : nil;
        id<MTLBuffer> carry_q = take((uint64_t)rq.nblocks * 4);
        id<MTLBuffer> tot_t = take((groups_t + 1) * 4), tot_p = take((groups_p + 1) * 4),
                      tot_q = take((groups_q + 1) * 4);
        double pt1 = prof_enabled() ? now_ms() : 0;
        View in_t1 = wrap_input(t1->limbs, t1->len * 8);
        View in_q2 = wrap_input(q2->limbs, q2->len * 8);
        View in_p1 = wrap_input(p1->limbs, p1->len * 8);
        View in_t2 = wrap_input(t2->limbs, t2->len * 8);
        View in_q1 = wrap_input(q1->limbs, q1->len * 8);
        View in_p2 = need_p ? wrap_input(p2->limbs, p2->len * 8) : (View){nil, 0, 0};
        View out_t = wrap_output(t, nw_t * 4);
        View out_p = need_p ? wrap_output(p, nw_p * 4) : (View){nil, 0, 0};
        View out_q = wrap_output(q, nw_q * 4);
        double pt2 = prof_enabled() ? now_ms() : 0;

        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        Params tc = params_for_len(Lt, 0, 0);
        Params tc_t1 = tc;
        tc_t1.raw_words = (uint32_t)(2 * t1->len);
        tc_t1.shift_words = (uint32_t)(shift / 32);
        tc_t1.shift_bits = (uint32_t)(shift % 32);
        Plan plan_c = plan_for_len(Lt);
        Params pc = params_for_len(Lp, 0, 0);
        Plan plan_p = plan_for_len(Lp);
        Params qc = params_for_len(Lq, 0, 0);
        Plan plan_q = plan_for_len(Lq);
        Params acc = tc;
        acc.flags = subtract ? FLAG_SUB : FLAG_ADD;

        if (full_conc) {
            int max_s = plan_c.count;
            if (need_p && plan_p.count > max_s) max_s = plan_p.count;
            if (plan_q.count > max_s) max_s = plan_q.count;
            for (int i = 0; i < max_s; i++) {
                if (i < plan_c.count) {
                    fwd_strided_pass(enc, fq2, &in_q2, (uint32_t)w_q2, &plan_c, i, tc);
                    fwd_strided_pass(enc, wa, &in_t1, (uint32_t)w_t1, &plan_c, i, tc_t1);
                    fwd_strided_pass(enc, fp1, &in_p1, (uint32_t)w_p1, &plan_c, i, tc);
                    fwd_strided_pass(enc, wb, &in_t2, (uint32_t)w_t2, &plan_c, i, tc);
                }
                if (i < plan_q.count) {
                    fwd_strided_pass(enc, wq, &in_q1, (uint32_t)w_q1, &plan_q, i, qc);
                    if (!share_q) fwd_strided_pass(enc, wq2, &in_q2, (uint32_t)w_q2, &plan_q, i, qc);
                }
                if (need_p && i < plan_p.count) {
                    fwd_strided_pass(enc, wp, &in_p2, (uint32_t)w_p2, &plan_p, i, pc);
                    if (!share_p) fwd_strided_pass(enc, wp1, &in_p1, (uint32_t)w_p1, &plan_p, i, pc);
                }
                barrier(enc);
            }
            fwd_contig_pass(enc, fq2, &in_q2, (uint32_t)w_q2, &plan_c, tc, fwd_contig, nil, nil);
            fwd_contig_pass(enc, fp1, &in_p1, (uint32_t)w_p1, &plan_c, tc, fwd_contig, nil, nil);
            if (!share_q)
                fwd_contig_pass(enc, wq2, &in_q2, (uint32_t)w_q2, &plan_q, qc, fwd_contig, nil, nil);
            if (need_p && !share_p)
                fwd_contig_pass(enc, wp1, &in_p1, (uint32_t)w_p1, &plan_p, pc, fwd_contig, nil, nil);
            barrier(enc);
            fwd_contig_pass(enc, wa, &in_t1, (uint32_t)w_t1, &plan_c, tc_t1, prod_contig, fq2, nil);
            fwd_contig_pass(enc, wq, &in_q1, (uint32_t)w_q1, &plan_q, qc, mul_contig,
                            share_q ? fq2 : wq2, nil);
            if (need_p)
                fwd_contig_pass(enc, wp, &in_p2, (uint32_t)w_p2, &plan_p, pc, mul_contig,
                                share_p ? fp1 : wp1, nil);
            barrier(enc);
            fwd_contig_pass(enc, wb, &in_t2, (uint32_t)w_t2, &plan_c, acc, mul_contig, fp1, wa);
            if (plan_q.count > 0) inv_strided_pass(enc, wq, &plan_q, plan_q.count - 1, qc);
            if (need_p && plan_p.count > 0)
                inv_strided_pass(enc, wp, &plan_p, plan_p.count - 1, pc);
            int max_inv = plan_c.count;
            if (plan_q.count - 1 > max_inv) max_inv = plan_q.count - 1;
            if (need_p && plan_p.count - 1 > max_inv) max_inv = plan_p.count - 1;
            for (int i = 0; i < max_inv; i++) {
                barrier(enc);
                int ti = plan_c.count - 1 - i;
                if (ti >= 0) inv_strided_pass(enc, wb, &plan_c, ti, tc);
                int qi = plan_q.count - 2 - i;
                if (qi >= 0) inv_strided_pass(enc, wq, &plan_q, qi, qc);
                int pi = plan_p.count - 2 - i;
                if (need_p && pi >= 0) inv_strided_pass(enc, wp, &plan_p, pi, pc);
            }
            barrier(enc);
            __unsafe_unretained id<MTLBuffer> bt[6] = {wb, out_t.buf, carry, nil, tot_t, nil};
            __unsafe_unretained id<MTLBuffer> bq[6] = {wq, out_q.buf, carry_q, nil, tot_q, nil};
            __unsafe_unretained id<MTLBuffer> bp[6] = {wp, out_p.buf, carry_p, nil, tot_p, nil};
            uint32_t tgs_t = (rt.nblocks + 7) / 8, tgs_q = (rq.nblocks + 7) / 8,
                     tgs_p = (rp.nblocks + 7) / 8;
            dispatch(enc, crt_carry, &rt, bt, tgs_t, 1, 256);
            dispatch(enc, crt_carry, &rq, bq, tgs_q, 1, 256);
            if (need_p) dispatch(enc, crt_carry, &rp, bp, tgs_p, 1, 256);
            barrier(enc);
            dispatch(enc, carry_scan, &rt, bt, groups_t, 1, SCAN_GROUP);
            dispatch(enc, carry_scan, &rq, bq, groups_q, 1, SCAN_GROUP);
            if (need_p) dispatch(enc, carry_scan, &rp, bp, groups_p, 1, SCAN_GROUP);
            barrier(enc);
            if (groups_t > 1 || groups_q > 1 || (need_p && groups_p > 1)) {
                if (groups_t > 1) dispatch(enc, carry_groups, &rt, bt, 1, 1, 32);
                if (groups_q > 1) dispatch(enc, carry_groups, &rq, bq, 1, 1, 32);
                if (need_p && groups_p > 1) dispatch(enc, carry_groups, &rp, bp, 1, 1, 32);
                barrier(enc);
            }
            dispatch(enc, carry_resolve, &rt, bt, tgs_t, 1, 256);
            dispatch(enc, carry_resolve, &rq, bq, tgs_q, 1, 256);
            if (need_p) dispatch(enc, carry_resolve, &rp, bp, tgs_p, 1, 256);
        } else {
            // Large merge: 4 main transform buffers (fq2, fp1, wa, wb).
            // Overlap all 4 forward transforms of t, then after t finishes,
            // run p (in wa) and q (in wb) concurrently when both share fq2/fp1.
            for (int i = 0; i < plan_c.count; i++) {
                fwd_strided_pass(enc, fq2, &in_q2, (uint32_t)w_q2, &plan_c, i, tc);
                fwd_strided_pass(enc, wa, &in_t1, (uint32_t)w_t1, &plan_c, i, tc_t1);
                fwd_strided_pass(enc, fp1, &in_p1, (uint32_t)w_p1, &plan_c, i, tc);
                fwd_strided_pass(enc, wb, &in_t2, (uint32_t)w_t2, &plan_c, i, tc);
                barrier(enc);
            }
            fwd_contig_pass(enc, fq2, &in_q2, (uint32_t)w_q2, &plan_c, tc, fwd_contig, nil, nil);
            fwd_contig_pass(enc, fp1, &in_p1, (uint32_t)w_p1, &plan_c, tc, fwd_contig, nil, nil);
            barrier(enc);
            fwd_contig_pass(enc, wa, &in_t1, (uint32_t)w_t1, &plan_c, tc_t1, prod_contig, fq2, nil);
            barrier(enc);
            fwd_contig_pass(enc, wb, &in_t2, (uint32_t)w_t2, &plan_c, acc, mul_contig, fp1, wa);
            // wa is now free; overlap p's forward passes (if share_p) or q's forward passes
            // (if !need_p && share_q) with t's inverse passes!
            int overlap_p = need_p && share_p;
            int overlap_q = !need_p && share_q;
            for (int i = 0; i < plan_c.count; i++) {
                barrier(enc);
                int ti = plan_c.count - 1 - i;
                inv_strided_pass(enc, wb, &plan_c, ti, tc);
                if (overlap_p) fwd_strided_pass(enc, wa, &in_p2, (uint32_t)w_p2, &plan_c, i, tc);
                if (overlap_q) fwd_strided_pass(enc, wa, &in_q1, (uint32_t)w_q1, &plan_c, i, tc);
            }
            barrier(enc);
            // Recombine t while running p's (or q's) mul_contig + inverse!
            if (overlap_p) {
                fwd_contig_pass(enc, wa, &in_p2, (uint32_t)w_p2, &plan_c, tc, mul_contig, fp1, nil);
            } else if (overlap_q) {
                fwd_contig_pass(enc, wa, &in_q1, (uint32_t)w_q1, &plan_c, tc, mul_contig, fq2, nil);
            }
            __unsafe_unretained id<MTLBuffer> bt[6] = {wb, out_t.buf, carry, nil, tot_t, nil};
            uint32_t tgs_t = (rt.nblocks + 7) / 8;
            dispatch(enc, crt_carry, &rt, bt, tgs_t, 1, 256);
            barrier(enc);
            dispatch(enc, carry_scan, &rt, bt, groups_t, 1, SCAN_GROUP);
            if ((overlap_p || overlap_q) && plan_c.count > 0) {
                inv_strided_pass(enc, wa, &plan_c, plan_c.count - 1, tc);
            }
            barrier(enc);
            if (groups_t > 1) {
                dispatch(enc, carry_groups, &rt, bt, 1, 1, 32);
                if ((overlap_p || overlap_q) && plan_c.count > 1) {
                    inv_strided_pass(enc, wa, &plan_c, plan_c.count - 2, tc);
                }
                barrier(enc);
            } else if ((overlap_p || overlap_q) && plan_c.count > 1) {
                inv_strided_pass(enc, wa, &plan_c, plan_c.count - 2, tc);
                barrier(enc);
            }
            dispatch(enc, carry_resolve, &rt, bt, tgs_t, 1, 256);
            if (overlap_p || overlap_q) {
                for (int pi = plan_c.count - 3; pi >= 0; pi--) {
                    inv_strided_pass(enc, wa, &plan_c, pi, tc);
                    barrier(enc);
                }
            }
            barrier(enc);

            if (overlap_p && share_q) {
                // wa holds inverse-transformed p; wb is free for q!
                // Overlap q's forward passes with p's recombine!
                __unsafe_unretained id<MTLBuffer> bp[6] = {wa, out_p.buf, carry, nil, tot_p, nil};
                uint32_t tgs_p = (rp.nblocks + 7) / 8;
                dispatch(enc, crt_carry, &rp, bp, tgs_p, 1, 256);
                if (plan_c.count > 0)
                    fwd_strided_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, 0, tc);
                barrier(enc);
                dispatch(enc, carry_scan, &rp, bp, groups_p, 1, SCAN_GROUP);
                if (plan_c.count > 1)
                    fwd_strided_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, 1, tc);
                barrier(enc);
                if (groups_p > 1) {
                    dispatch(enc, carry_groups, &rp, bp, 1, 1, 32);
                    if (plan_c.count > 2)
                        fwd_strided_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, 2, tc);
                    barrier(enc);
                } else if (plan_c.count > 2) {
                    fwd_strided_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, 2, tc);
                    barrier(enc);
                }
                dispatch(enc, carry_resolve, &rp, bp, tgs_p, 1, 256);
                for (int pi = 3; pi < plan_c.count; pi++) {
                    fwd_strided_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, pi, tc);
                    barrier(enc);
                }
                fwd_contig_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, tc, mul_contig, fq2, nil);
                inverse(enc, wb, &plan_c, rq, out_q.buf, carry_q, tot_q);
            } else if (overlap_q) {
                recombine(enc, wa, rq, out_q.buf, carry_q, tot_q);
            } else {
                // Non-shared fallback for p and/or q.
                if (need_p) {
                    if (overlap_p) {
                        recombine(enc, wa, rp, out_p.buf, carry, tot_p);
                        barrier(enc);
                    } else {
                        for (int i = 0; i < plan_p.count; i++) {
                            fwd_strided_pass(enc, wb, &in_p1, (uint32_t)w_p1, &plan_p, i, pc);
                            fwd_strided_pass(enc, wa, &in_p2, (uint32_t)w_p2, &plan_p, i, pc);
                            barrier(enc);
                        }
                        fwd_contig_pass(enc, wb, &in_p1, (uint32_t)w_p1, &plan_p, pc, fwd_contig,
                                        nil, nil);
                        barrier(enc);
                        fwd_contig_pass(enc, wa, &in_p2, (uint32_t)w_p2, &plan_p, pc, mul_contig,
                                        wb, nil);
                        inverse(enc, wa, &plan_p, rp, out_p.buf, carry, tot_p);
                        barrier(enc);
                    }
                }
                if (share_q) {
                    forward(enc, wb, &in_q1, (uint32_t)w_q1, &plan_c, tc, mul_contig, fq2, nil);
                } else {
                    for (int i = 0; i < plan_q.count; i++) {
                        fwd_strided_pass(enc, wa, &in_q2, (uint32_t)w_q2, &plan_q, i, qc);
                        fwd_strided_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_q, i, qc);
                        barrier(enc);
                    }
                    fwd_contig_pass(enc, wa, &in_q2, (uint32_t)w_q2, &plan_q, qc, fwd_contig, nil,
                                    nil);
                    barrier(enc);
                    fwd_contig_pass(enc, wb, &in_q1, (uint32_t)w_q1, &plan_q, qc, mul_contig, wa,
                                    nil);
                }
                inverse(enc, wb, &plan_q, rq, out_q.buf, carry_q, tot_q);
            }
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double pt3 = prof_enabled() ? now_ms() : 0;
        int status = cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
        if (status == 0 && ((uint32_t *)tot_t.contents)[groups_t] != 1) status = 1;
        finish_output(&out_t, t, nw_t * 4, status);
        if (need_p) finish_output(&out_p, p, nw_p * 4, status);
        finish_output(&out_q, q, nw_q * 4, status);
        if (prof_enabled()) {
            double pt4 = now_ms();
            atomic_fetch_add(&prof_calls, 1);
            atomic_fetch_add(&prof_merge_calls, 1);
            atomic_fetch_add(&prof_take_ns, (uint64_t)((pt1 - pt0) * 1e6));
            atomic_fetch_add(&prof_copy_in_ns, (uint64_t)((pt2 - pt1) * 1e6));
            atomic_fetch_add(&prof_wait_ns, (uint64_t)((pt3 - pt2) * 1e6));
            atomic_fetch_add(&prof_gpu_ns, (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
            atomic_fetch_add(&prof_copy_out_ns, (uint64_t)((pt4 - pt3) * 1e6));
            atomic_fetch_add(&prof_bytes_in,
                             (w_t1 + w_q2 + w_p1 + w_t2 + w_q1 + (need_p ? w_p2 : 0)) * 4);
            atomic_fetch_add(&prof_bytes_out, (nw_t + (need_p ? nw_p : 0) + nw_q) * 4);
            if (sidx >= 0) {
                atomic_fetch_add(&prof_by_idx_calls[sidx], 1);
                atomic_fetch_add(&prof_by_idx_gpu_ns[sidx],
                                 (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
                atomic_fetch_add(&prof_by_idx_wall_ns[sidx], (uint64_t)((pt4 - pt0) * 1e6));
            }
            if (Lt >= (1ull << 21)) {
                int tz = __builtin_ctzll(Lt);
                fprintf(stderr,
                        "  big_merge L=%llu*2^%d (Lp=%llu Lq=%llu need_p=%d) "
                        "t=%.1fms take=%.1fms cin=%.1fms wait=%.1fms gpu=%.1fms cout=%.1fms @%.1fms\n",
                        (unsigned long long)(Lt >> tz), tz, (unsigned long long)Lp,
                        (unsigned long long)Lq, need_p, pt4 - pt0, pt1 - pt0, pt2 - pt1, pt3 - pt2,
                        (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3, pt4 - pt3, pt0 - prof_start_ms);
            }
        }
        release_view(&in_t1);
        release_view(&in_q2);
        release_view(&in_p1);
        release_view(&in_t2);
        release_view(&in_q1);
        release_view(&in_p2);
        id<MTLBuffer> used[] = {fq2, fp1, wa, wb, wq, wp, wq2, wp1,
                                carry, carry_p, carry_q, tot_t, tot_p, tot_q};
        for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) give(used[i]);
        return status;
    }
}

typedef struct {
    Operand t1, q2, p1, t2, p2, q1;
    uint64_t shift;
    int subtract;
    uint64_t *t, *p, *q;
    size_t t_len, p_len, q_len;
} BatchMerge;

// Runs a batch of binary-splitting merges, grouping small/medium merges
// (L <= 5 * 2^16 = 327,680) with the same smooth transform length into a
// single concurrent command buffer with 5 contiguous buffers.
int pigpu_merge_batch(const BatchMerge *items, int *statuses, size_t count) {
    if (!device || count == 0) return -1;
    size_t buckets_idx[NUM_SMOOTH][256];
    size_t buckets_len[NUM_SMOOTH] = {0};

    for (size_t k = 0; k < count; k++) {
        const BatchMerge *m = &items[k];
        statuses[k] = -1;
        if (!m->t1.len || !m->q2.len || !m->p1.len || !m->t2.len || !m->q1.len) continue;
        int need_p = m->p2.len != 0;
        uint64_t w_t1 = words_for(m->t1.len, m->shift), w_q2 = 2 * (uint64_t)m->q2.len,
                 w_p1 = 2 * (uint64_t)m->p1.len, w_t2 = 2 * (uint64_t)m->t2.len,
                 w_p2 = 2 * (uint64_t)m->p2.len, w_q1 = 2 * (uint64_t)m->q1.len;
        uint64_t c_x = w_t1 + w_q2 - 1, c_y = w_p1 + w_t2 - 1;
        uint64_t c_t = c_x > c_y ? c_x : c_y;
        uint64_t Lt = pigpu_smooth_len(c_t);
        uint64_t Lq = pigpu_smooth_len(w_q1 + w_q2 - 1);
        uint64_t Lp = need_p ? pigpu_smooth_len(w_p1 + w_p2 - 1) : Lt;
        uint64_t L = Lt;
        if (Lq > L) L = Lq;
        if (Lp > L) L = Lp;
        int sidx = smooth_index(L);
        if (Lt > 0 && Lq > 0 && Lp > 0 && sidx >= 0 && L <= (5ull << 16) &&
            buckets_len[sidx] < 256) {
            buckets_idx[sidx][buckets_len[sidx]++] = k;
        } else {
            statuses[k] = pigpu_merge(&m->t1, m->shift, &m->q2, &m->p1, &m->t2, &m->p2, &m->q1,
                                      m->subtract, m->t, m->t_len, m->p, m->p_len, m->q, m->q_len);
        }
    }

    for (int sidx = 0; sidx < NUM_SMOOTH; sidx++) {
        size_t n = buckets_len[sidx];
        if (n == 0) continue;
        if (n == 1) {
            size_t k = buckets_idx[sidx][0];
            const BatchMerge *m = &items[k];
            statuses[k] = pigpu_merge(&m->t1, m->shift, &m->q2, &m->p1, &m->t2, &m->p2, &m->q1,
                                      m->subtract, m->t, m->t_len, m->p, m->p_len, m->q, m->q_len);
            continue;
        }
        uint64_t L = SMOOTH_LENS[sidx];
        size_t buf_bytes = (size_t)(3 * L * 4);
        size_t max_b = (size_t)((36ull << 20) / (6 * buf_bytes));
        if (max_b < 2) max_b = 2;
        if (max_b > 128) max_b = 128;
        Plan plan_c = plan_for_len(L);
        Params tc = params_for_len(L, 0, 0);

        for (size_t base = 0; base < n; base += max_b) {
            size_t b = n - base < max_b ? n - base : max_b;
            @autoreleasepool {
                double pt0 = prof_enabled() ? now_ms() : 0;
                Params rt[128], rp[128], rq[128];
                uint32_t gt[128], gp[128], gq[128];
                uint32_t wt1[128], wq2[128], wp1[128], wt2[128], wp2[128], wq1[128];
                int need_p[128];
                size_t off_in[128][6], off_out[128][3], off_car[128][3], off_tot[128][3];
                size_t in_total = 0, out_total = 0, car_total = 0, tot_total = 0;
                uint32_t max_tgs = 0, max_groups = 0;
                uint64_t bin = 0, bout = 0;

                for (size_t j = 0; j < b; j++) {
                    const BatchMerge *m = &items[buckets_idx[sidx][base + j]];
                    need_p[j] = m->p2.len != 0;
                    wt1[j] = (uint32_t)words_for(m->t1.len, m->shift);
                    wq2[j] = (uint32_t)(2 * m->q2.len);
                    wp1[j] = (uint32_t)(2 * m->p1.len);
                    wt2[j] = (uint32_t)(2 * m->t2.len);
                    wp2[j] = (uint32_t)(2 * m->p2.len);
                    wq1[j] = (uint32_t)(2 * m->q1.len);
                    rt[j] = params_for_len(L, 2 * (uint64_t)m->t_len,
                                           m->subtract ? FLAG_SIGNED : 0);
                    rp[j] = params_for_len(L, 2 * (uint64_t)m->p_len, 0);
                    rq[j] = params_for_len(L, 2 * (uint64_t)m->q_len, 0);
                    gt[j] = (rt[j].nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
                    gp[j] = (rp[j].nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
                    gq[j] = (rq[j].nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
                    uint32_t tt = (rt[j].nblocks + 7) / 8;
                    uint32_t tp = (rp[j].nblocks + 7) / 8;
                    uint32_t tq = (rq[j].nblocks + 7) / 8;
                    if (tt > max_tgs) max_tgs = tt;
                    if (tq > max_tgs) max_tgs = tq;
                    if (need_p[j] && tp > max_tgs) max_tgs = tp;
                    if (gt[j] > max_groups) max_groups = gt[j];
                    if (gq[j] > max_groups) max_groups = gq[j];
                    if (need_p[j] && gp[j] > max_groups) max_groups = gp[j];

                    size_t lens[6] = {m->t1.len * 8, m->q2.len * 8, m->p1.len * 8,
                                      m->t2.len * 8, m->q1.len * 8, need_p[j] ? m->p2.len * 8 : 0};
                    for (int s = 0; s < 6; s++) {
                        off_in[j][s] = in_total;
                        in_total += align256(lens[s]);
                        bin += lens[s];
                    }
                    off_out[j][0] = out_total;
                    out_total += align256(m->t_len * 8);
                    off_out[j][1] = out_total;
                    out_total += need_p[j] ? align256(m->p_len * 8) : 0;
                    off_out[j][2] = out_total;
                    out_total += align256(m->q_len * 8);
                    bout += (m->t_len + (need_p[j] ? m->p_len : 0) + m->q_len) * 8;

                    off_car[j][0] = car_total;
                    car_total += align256((size_t)rt[j].nblocks * 4);
                    off_car[j][1] = car_total;
                    car_total += need_p[j] ? align256((size_t)rp[j].nblocks * 4) : 0;
                    off_car[j][2] = car_total;
                    car_total += align256((size_t)rq[j].nblocks * 4);

                    off_tot[j][0] = tot_total;
                    tot_total += align256((size_t)(gt[j] + 1) * 4);
                    off_tot[j][1] = tot_total;
                    tot_total += need_p[j] ? align256((size_t)(gp[j] + 1) * 4) : 0;
                    off_tot[j][2] = tot_total;
                    tot_total += align256((size_t)(gq[j] + 1) * 4);
                }

                // Meta sub-arrays (all 256-byte aligned inside one pooled buffer):
                // 0: fwd_all (<= 6b), 1: fc_q2p1 (2b), 2: prod_t1 (b),
                // 3: mul_qp (<= 2b), 4: mul_t2 (b), 5: inv_t (b), 6: crt_all (<= 3b).
                size_t m_off[7], m_total = 0;
                size_t m_caps[7] = {6 * b, 2 * b, b, 2 * b, b, b, 3 * b};
                for (int w = 0; w < 7; w++) {
                    m_off[w] = m_total;
                    m_total += align256(m_caps[w] * sizeof(BatchItem));
                }

                id<MTLBuffer> work = take(b * 6 * buf_bytes);
                id<MTLBuffer> in_buf = take(in_total);
                id<MTLBuffer> out_buf = take(out_total);
                id<MTLBuffer> car_buf = take(car_total);
                id<MTLBuffer> tot_buf = take(tot_total);
                id<MTLBuffer> meta_buf = take(m_total);
                double pt1 = prof_enabled() ? now_ms() : 0;

                char *ibase = (char *)in_buf.contents;
                char *mbase = (char *)meta_buf.contents;
                BatchItem *bi_fwd = (BatchItem *)(mbase + m_off[0]);
                BatchItem *bi_fc = (BatchItem *)(mbase + m_off[1]);
                BatchItem *bi_prod = (BatchItem *)(mbase + m_off[2]);
                BatchItem *bi_mqp = (BatchItem *)(mbase + m_off[3]);
                BatchItem *bi_mt = (BatchItem *)(mbase + m_off[4]);
                BatchItem *bi_invt = (BatchItem *)(mbase + m_off[5]);
                BatchItem *bi_crt = (BatchItem *)(mbase + m_off[6]);
                uint32_t n_fwd = 0, n_fc = 0, n_prod = 0, n_mqp = 0, n_mt = 0, n_invt = 0,
                         n_crt = 0;

#define WOFFW(j, slot) ((uint32_t)((((j) * 6 + (slot)) * buf_bytes) >> 2))
                for (size_t j = 0; j < b; j++) {
                    const BatchMerge *m = &items[buckets_idx[sidx][base + j]];
                    memcpy(ibase + off_in[j][0], m->t1.limbs, m->t1.len * 8);
                    memcpy(ibase + off_in[j][1], m->q2.limbs, m->q2.len * 8);
                    memcpy(ibase + off_in[j][2], m->p1.limbs, m->p1.len * 8);
                    memcpy(ibase + off_in[j][3], m->t2.limbs, m->t2.len * 8);
                    memcpy(ibase + off_in[j][4], m->q1.limbs, m->q1.len * 8);
                    if (need_p[j]) memcpy(ibase + off_in[j][5], m->p2.limbs, m->p2.len * 8);

                    const uint32_t wds[6] = {wq2[j], wp1[j], wt1[j], wt2[j], wq1[j], wp2[j]};
                    const int in_idx[6] = {1, 2, 0, 3, 4, 5};
                    int slots_n = need_p[j] ? 6 : 5;
                    for (int sl = 0; sl < slots_n; sl++) {
                        bi_fwd[n_fwd++] = (BatchItem){
                            .data_off = WOFFW(j, sl),
                            .in_off = (uint32_t)(off_in[j][in_idx[sl]] >> 2),
                            .in_words = wds[sl],
                            .raw_words = (sl == 2) ? (uint32_t)(2 * m->t1.len) : wds[sl],
                            .shift_words = (sl == 2) ? (uint32_t)(m->shift / 32) : 0,
                            .shift_bits = (sl == 2) ? (uint32_t)(m->shift % 32) : 0,
                        };
                    }
                    bi_fc[n_fc++] = (BatchItem){
                        .data_off = WOFFW(j, 0),
                        .in_off = (uint32_t)(off_in[j][1] >> 2),
                        .in_words = wq2[j],
                        .raw_words = wq2[j],
                    };
                    bi_fc[n_fc++] = (BatchItem){
                        .data_off = WOFFW(j, 1),
                        .in_off = (uint32_t)(off_in[j][2] >> 2),
                        .in_words = wp1[j],
                        .raw_words = wp1[j],
                    };
                    bi_prod[n_prod++] = (BatchItem){
                        .data_off = WOFFW(j, 2),
                        .in_off = (uint32_t)(off_in[j][0] >> 2),
                        .aux1_off = WOFFW(j, 0),
                        .in_words = wt1[j],
                        .raw_words = (uint32_t)(2 * m->t1.len),
                        .shift_words = (uint32_t)(m->shift / 32),
                        .shift_bits = (uint32_t)(m->shift % 32),
                    };
                    bi_mqp[n_mqp++] = (BatchItem){
                        .data_off = WOFFW(j, 4),
                        .in_off = (uint32_t)(off_in[j][4] >> 2),
                        .aux1_off = WOFFW(j, 0),
                        .in_words = wq1[j],
                        .raw_words = wq1[j],
                    };
                    if (need_p[j]) {
                        bi_mqp[n_mqp++] = (BatchItem){
                            .data_off = WOFFW(j, 5),
                            .in_off = (uint32_t)(off_in[j][5] >> 2),
                            .aux1_off = WOFFW(j, 1),
                            .in_words = wp2[j],
                            .raw_words = wp2[j],
                        };
                    }
                    bi_mt[n_mt++] = (BatchItem){
                        .data_off = WOFFW(j, 3),
                        .in_off = (uint32_t)(off_in[j][3] >> 2),
                        .aux1_off = WOFFW(j, 1),
                        .aux2_off = WOFFW(j, 2),
                        .in_words = wt2[j],
                        .raw_words = wt2[j],
                        .flags_or = m->subtract ? FLAG_SUB : FLAG_ADD,
                    };
                    bi_invt[n_invt++] = (BatchItem){
                        .data_off = WOFFW(j, 3),
                    };
                    bi_crt[n_crt++] = (BatchItem){
                        .data_off = WOFFW(j, 3),
                        .in_off = (uint32_t)(off_out[j][0] >> 2),
                        .aux1_off = (uint32_t)(off_car[j][0] >> 2),
                        .aux2_off = (uint32_t)(off_tot[j][0] >> 2),
                        .in_words = rt[j].nw,
                        .raw_words = rt[j].nblocks,
                        .flags_or = m->subtract ? FLAG_SIGNED : 0,
                    };
                    bi_crt[n_crt++] = (BatchItem){
                        .data_off = WOFFW(j, 4),
                        .in_off = (uint32_t)(off_out[j][2] >> 2),
                        .aux1_off = (uint32_t)(off_car[j][2] >> 2),
                        .aux2_off = (uint32_t)(off_tot[j][2] >> 2),
                        .in_words = rq[j].nw,
                        .raw_words = rq[j].nblocks,
                    };
                    if (need_p[j]) {
                        bi_crt[n_crt++] = (BatchItem){
                            .data_off = WOFFW(j, 5),
                            .in_off = (uint32_t)(off_out[j][1] >> 2),
                            .aux1_off = (uint32_t)(off_car[j][1] >> 2),
                            .aux2_off = (uint32_t)(off_tot[j][1] >> 2),
                            .in_words = rp[j].nw,
                            .raw_words = rp[j].nblocks,
                        };
                    }
                }
#undef WOFFW
                double pt2 = prof_enabled() ? now_ms() : 0;

                id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc =
                    [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                __unsafe_unretained id<MTLBuffer> fbufs[6] = {work, in_buf, tables, nil, work,
                                                              work};
                for (int pi = 0; pi < plan_c.count; pi++) {
                    const Pass *ps = &plan_c.pass[pi];
                    Params pp = tc;
                    fill_pass_params(&pp, ps);
                    pp.flags = FLAG_BATCH | (pi == 0 ? FLAG_INPUT : 0);
                    dispatch_batch(enc, fwd_pipe(ps), &pp, fbufs, meta_buf, m_off[0], ps->groups, 3,
                                   n_fwd, ps->threads);
                    barrier(enc);
                }

                uint32_t c_grps = tc.stride >> CONTIG_BITS;
                uint32_t c_in_flag = plan_c.count == 0 ? (FLAG_INPUT | FLAG_SCALE) : 0;
                uint32_t c_in_only = plan_c.count == 0 ? FLAG_INPUT : 0;
                {
                    Params pp = tc;
                    pp.flags = FLAG_BATCH | c_in_only;
                    dispatch_batch(enc, fwd_contig, &pp, fbufs, meta_buf, m_off[1], c_grps, 3, n_fc,
                                   256);
                }
                barrier(enc);
                {
                    Params pt = tc;
                    pt.flags = FLAG_BATCH | c_in_only;
                    dispatch_batch(enc, prod_contig, &pt, fbufs, meta_buf, m_off[2], c_grps, 3,
                                   n_prod, 256);
                    Params pq = tc;
                    pq.flags = FLAG_BATCH | c_in_flag;
                    dispatch_batch(enc, mul_contig, &pq, fbufs, meta_buf, m_off[3], c_grps, 3,
                                   n_mqp, 256);
                }
                barrier(enc);
                {
                    Params pt2 = tc;
                    pt2.flags = FLAG_BATCH | c_in_flag;
                    dispatch_batch(enc, mul_contig, &pt2, fbufs, meta_buf, m_off[4], c_grps, 3,
                                   n_mt, 256);
                    if (plan_c.count > 0) {
                        const Pass *ps = &plan_c.pass[plan_c.count - 1];
                        Params ip = tc;
                        fill_pass_params(&ip, ps);
                        ip.flags = FLAG_BATCH | FLAG_SCALE;
                        dispatch_batch(enc, inv_pipe(ps), &ip, fbufs, meta_buf, m_off[3],
                                       ps->groups, 3, n_mqp, ps->threads);
                    }
                }
                for (int i = 0; i < plan_c.count; i++) {
                    barrier(enc);
                    int ti = plan_c.count - 1 - i;
                    int qi = plan_c.count - 2 - i;
                    const Pass *tps = &plan_c.pass[ti];
                    Params ip = tc;
                    fill_pass_params(&ip, tps);
                    ip.flags = FLAG_BATCH | (ti == plan_c.count - 1 ? FLAG_SCALE : 0);
                    dispatch_batch(enc, inv_pipe(tps), &ip, fbufs, meta_buf, m_off[5], tps->groups,
                                   3, n_invt, tps->threads);
                    if (qi >= 0) {
                        const Pass *qps = &plan_c.pass[qi];
                        Params qip = tc;
                        fill_pass_params(&qip, qps);
                        qip.flags = FLAG_BATCH;
                        dispatch_batch(enc, inv_pipe(qps), &qip, fbufs, meta_buf, m_off[3],
                                       qps->groups, 3, n_mqp, qps->threads);
                    }
                }
                barrier(enc);
                {
                    __unsafe_unretained id<MTLBuffer> cb[6] = {work, out_buf, car_buf, nil, tot_buf,
                                                               nil};
                    Params cp = tc;
                    cp.flags = FLAG_BATCH;
                    dispatch_batch(enc, crt_carry, &cp, cb, meta_buf, m_off[6], max_tgs, 1, n_crt,
                                   256);
                    barrier(enc);
                    dispatch_batch(enc, carry_scan, &cp, cb, meta_buf, m_off[6], max_groups, 1,
                                   n_crt, SCAN_GROUP);
                    barrier(enc);
                    if (max_groups > 1) {
                        dispatch_batch(enc, carry_groups, &cp, cb, meta_buf, m_off[6], 1, 1, n_crt,
                                       32);
                        barrier(enc);
                    }
                    dispatch_batch(enc, carry_resolve, &cp, cb, meta_buf, m_off[6], max_tgs, 1,
                                   n_crt, 256);
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                double pt3 = prof_enabled() ? now_ms() : 0;
                int ok = cmd.status == MTLCommandBufferStatusCompleted;
                const char *obase = (const char *)out_buf.contents;
                const char *tbase = (const char *)tot_buf.contents;
                for (size_t j = 0; j < b; j++) {
                    size_t idx = buckets_idx[sidx][base + j];
                    const BatchMerge *m = &items[idx];
                    if (!ok) {
                        statuses[idx] = -2;
                        continue;
                    }
                    const uint32_t *tot_t_ptr = (const uint32_t *)(tbase + off_tot[j][0]);
                    if (tot_t_ptr[gt[j]] != 1) {
                        statuses[idx] = 1;
                        continue;
                    }
                    statuses[idx] = 0;
                    memcpy(m->t, obase + off_out[j][0], m->t_len * 8);
                    if (need_p[j]) memcpy(m->p, obase + off_out[j][1], m->p_len * 8);
                    memcpy(m->q, obase + off_out[j][2], m->q_len * 8);
                }
                if (prof_enabled()) {
                    double pt4 = now_ms();
                    atomic_fetch_add(&prof_calls, 1);
                    atomic_fetch_add(&prof_merge_calls, b);
                    atomic_fetch_add(&prof_take_ns, (uint64_t)((pt1 - pt0) * 1e6));
                    atomic_fetch_add(&prof_copy_in_ns, (uint64_t)((pt2 - pt1) * 1e6));
                    atomic_fetch_add(&prof_wait_ns, (uint64_t)((pt3 - pt2) * 1e6));
                    atomic_fetch_add(&prof_gpu_ns,
                                     (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
                    atomic_fetch_add(&prof_copy_out_ns, (uint64_t)((pt4 - pt3) * 1e6));
                    atomic_fetch_add(&prof_bytes_in, bin);
                    atomic_fetch_add(&prof_bytes_out, bout);
                    atomic_fetch_add(&prof_by_idx_calls[sidx], 1);
                    atomic_fetch_add(&prof_by_idx_gpu_ns[sidx],
                                     (uint64_t)((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9));
                    atomic_fetch_add(&prof_by_idx_wall_ns[sidx], (uint64_t)((pt4 - pt0) * 1e6));
                }
                give(work);
                give(in_buf);
                give(out_buf);
                give(car_buf);
                give(tot_buf);
                give(meta_buf);
            }
        }
    }
    return 0;
}
