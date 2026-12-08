// Metal host side of the NTT multiplier. Rust owns the shader source and
// calls pigpu_init once, then pigpu_mul from any thread.
//
// Metal and Foundation are loaded by pigpu_init rather than linked: linking
// them costs about a millisecond at every launch, a large share of a short
// run that never uses the GPU. So this file references their classes and
// functions only through the runtime, never as link-time symbols or constant
// strings; the headers supply types and selectors.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t PRIMES[3] = {469762049u, 1811939329u, 2013265921u};
enum {
    TBL_STRIDE = 65536,
    FWD_SMALL = 0,
    INV_SMALL = 16384,
    FWD_LO = 32768,
    FWD_HI = 40960,
    INV_LO = 49152,
    INV_HI = 57344,
};
// Every prime has a root W of order 2^ROOT_BITS, the longest transform.
enum { ROOT_BITS = 26, CONTIG_BITS = 12, STRIDED_MAX = 8, CARRY_BLOCK = 16, SCAN_GROUP = 1024 };

typedef struct {
    uint32_t log_n, log_nq, rb, stride, in_words, flags, nw, nblocks;
    uint32_t scale[3];
} Params;

enum { FLAG_INPUT = 1, FLAG_SQUARE = 2, FLAG_ADD = 4, FLAG_SUB = 8, FLAG_SIGNED = 16 };

static id<MTLDevice> device;
static id<MTLComputePipelineState> fwd_strided[STRIDED_MAX + 1], inv_strided[STRIDED_MAX + 1];
static id<MTLComputePipelineState> fwd_contig, mul_contig, prod_contig, crt_carry, carry_scan,
    carry_groups, carry_resolve;
static id<MTLBuffer> tables;
static NSArray<id<MTLCommandQueue>> *queues;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<id<MTLBuffer>> *pool;
// Transform buffers prepared for the largest products; never evicted.
static NSMutableArray<id<MTLBuffer>> *reserved;
static uint64_t pool_bytes;
static const uint64_t POOL_LIMIT = 6ull << 30;
// Copies large buffers on several cores. Single-threaded copies of the
// biggest operands, and the page faults of a freshly allocated destination,
// otherwise leave the GPU idle for tens of milliseconds per product.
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
    // The odd parts of p - 1 are 7, 27 and 15, so its prime factors are 2, 3, 5, 7.
    static const uint32_t factors[4] = {2, 3, 5, 7};
    for (uint32_t g = 2;; g++) {
        int ok = 1;
        for (int i = 0; i < 4; i++)
            if ((p - 1) % factors[i] == 0 && pow_mod(g, (p - 1) / factors[i], p) == 1) ok = 0;
        if (ok) return g;
    }
}

static void fill_tables(uint32_t *t, uint32_t p) {
    const uint64_t order = 1ull << ROOT_BITS;
    uint64_t w = pow_mod(generator(p), (p - 1) / order, p);
    uint64_t wi = pow_mod(w, p - 2, p);
    for (int dir = 0; dir < 2; dir++) {
        uint64_t root = dir ? wi : w;
        uint32_t *small = t + (dir ? INV_SMALL : FWD_SMALL);
        for (uint32_t h = 1; h <= 4096; h <<= 1) {
            uint64_t step = pow_mod(root, order / (2 * h), p);
            uint64_t v = 1;
            for (uint32_t j = 0; j < h; j++) {
                small[2 * (h + j)] = (uint32_t)v;
                small[2 * (h + j) + 1] = (uint32_t)((v << 32) / p);
                v = v * step % p;
            }
        }
        uint32_t *lo = t + (dir ? INV_LO : FWD_LO);
        uint32_t *hi = t + (dir ? INV_HI : FWD_HI);
        uint64_t big = pow_mod(root, 8192, p);
        uint64_t a = 1, b = 1;
        for (uint32_t i = 0; i < 8192; i++) {
            lo[i] = (uint32_t)((a << 32) % p);
            hi[i] = (uint32_t)((b << 32) % p);
            a = a * root % p;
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

int pigpu_init(const char *source, size_t len) {
    if (!dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_LAZY))
        return -1;
    void *metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
    id<MTLDevice> (*create_device)(void) =
        metal ? (id<MTLDevice>(*)(void))dlsym(metal, "MTLCreateSystemDefaultDevice") : NULL;
    if (!create_device) return -1;
    @autoreleasepool {
        device = create_device();
        if (!device) return -1;
        NSString *src = [[objc_getClass("NSString") alloc] initWithBytes:source
                                                                  length:len
                                                                encoding:NSUTF8StringEncoding];
        MTLCompileOptions *opts = [objc_getClass("MTLCompileOptions") new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "pigpu: shader compile failed: %s\n",
                    err.localizedDescription.UTF8String);
            return -2;
        }
        for (int rb = 1; rb <= STRIDED_MAX; rb++) {
            char name[32];
            snprintf(name, sizeof name, "fwd_strided_%d", rb);
            fwd_strided[rb] = pipeline(lib, name);
            snprintf(name, sizeof name, "inv_strided_%d", rb);
            inv_strided[rb] = pipeline(lib, name);
            if (!fwd_strided[rb] || !inv_strided[rb]) return -3;
        }
        fwd_contig = pipeline(lib, "fwd_contig");
        mul_contig = pipeline(lib, "mul_contig");
        prod_contig = pipeline(lib, "prod_contig");
        crt_carry = pipeline(lib, "crt_carry");
        carry_scan = pipeline(lib, "carry_scan");
        carry_groups = pipeline(lib, "carry_groups");
        carry_resolve = pipeline(lib, "carry_resolve");
        if (!fwd_contig || !mul_contig || !prod_contig || !crt_carry || !carry_scan ||
            !carry_groups || !carry_resolve)
            return -3;
        tables = [device newBufferWithLength:3 * TBL_STRIDE * 4
                                     options:MTLResourceStorageModeShared];
        for (int i = 0; i < 3; i++)
            fill_tables((uint32_t *)tables.contents + i * TBL_STRIDE, PRIMES[i]);
        NSMutableArray *qs = array();
        for (int i = 0; i < 16; i++) [qs addObject:[device newCommandQueue]];
        queues = qs;
        pool = array();
        reserved = array();
        return 0;
    }
}

// Buffer sizes round up to eight steps per octave, so a pooled buffer wastes
// at most an eighth of its length; transform buffers are 3 * 2^n bytes and
// power-of-two classes would waste a third of the largest allocations.
static uint64_t size_class(uint64_t bytes) {
    uint64_t len = 16384;
    while (len < bytes) len <<= 1;
    if (len <= 16384) return len;
    uint64_t step = len / 16;
    return (bytes + step - 1) / step * step;
}

static id<MTLBuffer> take(uint64_t bytes) {
    bytes = size_class(bytes);
    pthread_mutex_lock(&pool_lock);
    for (NSUInteger i = 0; i < reserved.count; i++) {
        if (reserved[i].length == bytes) {
            id<MTLBuffer> buf = reserved[i];
            pool_bytes -= buf.length;
            [reserved removeObjectAtIndex:i];
            pthread_mutex_unlock(&pool_lock);
            return buf;
        }
    }
    NSUInteger best = NSNotFound;
    for (NSUInteger i = 0; i < pool.count; i++) {
        uint64_t len = pool[i].length;
        if (len >= bytes && len <= bytes + bytes / 4 &&
            (best == NSNotFound || len < pool[best].length))
            best = i;
    }
    id<MTLBuffer> buf = nil;
    if (best != NSNotFound) {
        buf = pool[best];
        pool_bytes -= buf.length;
        [pool removeObjectAtIndex:best];
    }
    pthread_mutex_unlock(&pool_lock);
    if (!buf) buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return buf;
}

// Returns a buffer to the pool. Past the limit the oldest pooled buffers
// are released, so the large buffers of the current phase stay cached.
static void give(id<MTLBuffer> buf) {
    if (!buf || buf.length > POOL_LIMIT) return;
    pthread_mutex_lock(&pool_lock);
    while (pool_bytes + buf.length > POOL_LIMIT && pool.count) {
        pool_bytes -= pool[0].length;
        [pool removeObjectAtIndex:0];
    }
    [pool addObject:buf];
    pool_bytes += buf.length;
    pthread_mutex_unlock(&pool_lock);
}

// Allocates the transform buffers of the largest products, up to `limbs`
// limbs in all, and touches them on the GPU. A command buffer that first uses
// a fresh buffer waits while the system maps its pages: 15 ms to over 100 ms
// for the largest ones, depending on memory pressure. Those products run one
// at a time at the top of the series and in the division, so the wait would
// add to the total. Called while the GPU is otherwise idle.
void pigpu_reserve(uint64_t limbs) {
    uint32_t log_n = CONTIG_BITS;
    while ((1ull << log_n) < 2 * limbs - 1) log_n++;
    if (log_n > ROOT_BITS) log_n = ROOT_BITS;
    // The top merge of the series holds three transform buffers at once; the
    // products below it run with two each, up to two halves and four
    // quarters at a time.
    static const int counts[] = {3, 4, 8};
    @autoreleasepool {
        NSMutableArray<id<MTLBuffer>> *bufs = array();
        uint64_t total = 0;
        for (int level = 0; level < 3 && log_n - level >= 20; level++) {
            uint64_t bytes = size_class(3ull << (log_n - level + 2));
            for (int i = 0; i < counts[level]; i++) {
                id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                                        options:MTLResourceStorageModeShared];
                if (!buf) return;
                [bufs addObject:buf];
                total += bytes;
            }
        }
        if (!bufs.count) return;
        id<MTLCommandBuffer> cmd = [queues[0] commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        for (id<MTLBuffer> buf in bufs) [blit fillBuffer:buf range:NSMakeRange(0, buf.length) value:0];
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        pthread_mutex_lock(&pool_lock);
        [reserved addObjectsFromArray:bufs];
        pool_bytes += total;
        pthread_mutex_unlock(&pool_lock);
    }
}

// Buffers bound at indices 0..5 for every dispatch; nil entries stay unbound.
static void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> ps,
                     Params *pp, __unsafe_unretained id<MTLBuffer> bufs[6], uint32_t groups,
                     uint32_t prime_count, uint32_t threads) {
    for (int i = 0; i < 6; i++)
        if (bufs[i]) [enc setBuffer:bufs[i] offset:0 atIndex:i];
    [enc setComputePipelineState:ps];
    [enc setBytes:pp length:sizeof(Params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, prime_count, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

typedef struct {
    int count;
    uint32_t rb[4];
    uint32_t log_nq[4];
} Plan;

static Plan plan_for(uint32_t log_n) {
    Plan plan = {0};
    uint32_t rem = log_n - CONTIG_BITS;
    int passes = (rem + STRIDED_MAX - 1) / STRIDED_MAX;
    uint32_t nq = log_n;
    for (int i = 0; i < passes; i++) {
        uint32_t rb = (rem + (passes - i) - 1) / (passes - i);
        plan.rb[i] = rb;
        plan.log_nq[i] = nq;
        nq -= rb;
        rem -= rb;
    }
    plan.count = passes;
    return plan;
}

static uint32_t strided_threads(uint32_t rb) { return rb > 4 ? 2u << rb : 32u; }

static uint32_t strided_groups(uint32_t stride, uint32_t rb) { return stride >> (rb + 5); }

// Transforms `words` raw input words into work. The last pass runs `last`:
// fwd_contig alone, or fused with a pointwise product with other (and acc).
static void forward(id<MTLComputeCommandEncoder> c, id<MTLBuffer> work, id<MTLBuffer> input,
                    uint32_t words, const Plan *plan, Params base,
                    id<MTLComputePipelineState> last, id<MTLBuffer> other, id<MTLBuffer> acc) {
    __unsafe_unretained id<MTLBuffer> bufs[6] = {work, input, tables, nil, other, acc};
    // The first pass reads the raw input words.
    int first = 1;
    for (int i = 0; i < plan->count; i++) {
        Params pp = base;
        pp.log_nq = plan->log_nq[i];
        pp.rb = plan->rb[i];
        pp.in_words = words;
        pp.flags = first ? FLAG_INPUT : 0;
        first = 0;
        dispatch(c, fwd_strided[pp.rb], &pp, bufs, strided_groups(base.stride, pp.rb), 3,
                 strided_threads(pp.rb));
    }
    Params pp = base;
    pp.log_nq = CONTIG_BITS;
    pp.rb = CONTIG_BITS;
    pp.in_words = words;
    pp.flags |= first ? FLAG_INPUT : 0;
    dispatch(c, last, &pp, bufs, base.stride >> CONTIG_BITS, 3, 256);
}

// The inverse passes after mul_contig, then recombination and carries into
// outw. totals needs one more entry than there are scan groups: the last
// receives the carry state out of the top word.
static void inverse(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> work, const Plan *plan,
                    Params base, id<MTLBuffer> outw, id<MTLBuffer> carry, id<MTLBuffer> totals) {
    __unsafe_unretained id<MTLBuffer> ibufs[6] = {work, nil, tables, nil, nil, nil};
    for (int i = plan->count - 1; i >= 0; i--) {
        Params pp = base;
        pp.log_nq = plan->log_nq[i];
        pp.rb = plan->rb[i];
        dispatch(enc, inv_strided[pp.rb], &pp, ibufs, strided_groups(base.stride, pp.rb), 3,
                 strided_threads(pp.rb));
    }
    __unsafe_unretained id<MTLBuffer> cbufs[6] = {work, outw, carry, nil, totals, nil};
    uint32_t tg = 256;
    uint32_t groups = (base.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
    dispatch(enc, crt_carry, &base, cbufs, (base.nblocks + tg - 1) / tg, 1, tg);
    dispatch(enc, carry_scan, &base, cbufs, groups, 1, SCAN_GROUP);
    dispatch(enc, carry_groups, &base, cbufs, 1, 1, 32);
    dispatch(enc, carry_resolve, &base, cbufs, (base.nblocks + tg - 1) / tg, 1, tg);
}

// Smallest supported log2 transform length for `coefficients` points, or -1.
static int transform_bits(uint64_t coefficients) {
    int log_n = CONTIG_BITS;
    while ((1ull << log_n) < coefficients) log_n++;
    return log_n > ROOT_BITS ? -1 : log_n;
}

// Parameters for a transform of 2^log_n points whose result has nw words.
static Params params_for(int log_n, uint64_t nw) {
    Params base = {0};
    uint64_t L = 1ull << log_n;
    base.log_n = (uint32_t)log_n;
    base.stride = (uint32_t)L;
    base.nw = (uint32_t)nw;
    base.nblocks = (uint32_t)((nw + CARRY_BLOCK - 1) / CARRY_BLOCK);
    for (int i = 0; i < 3; i++) {
        uint64_t p = PRIMES[i];
        base.scale[i] = (uint32_t)(pow_mod(L % p, p - 2, p) * pow_mod(2, 64, p) % p);
    }
    return base;
}

static id<MTLCommandQueue> next_queue(void) {
    // Separate queues let products from different threads run concurrently.
    static _Atomic uint32_t next;
    return queues[next++ % queues.count];
}

// out receives an + bn limbs. Returns 0 on success, nonzero when the size is
// unsupported or the GPU failed; the caller then multiplies on the CPU.
int pigpu_mul(uint64_t *out, const uint64_t *a, size_t an, const uint64_t *b, size_t bn) {
    if (!device || an == 0 || bn == 0) return -1;
    uint64_t na = 2 * (uint64_t)an, nb = 2 * (uint64_t)bn, nw = na + nb;
    int log_n = transform_bits(nw - 1);
    if (log_n < 0) return -1;
    uint64_t L = 1ull << log_n;
    int square = a == b && an == bn;
    @autoreleasepool {
        Params base = params_for(log_n, nw);
        uint32_t groups = (base.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        id<MTLBuffer> in_a = take(na * 4);
        id<MTLBuffer> in_b = square ? nil : take(nb * 4);
        id<MTLBuffer> work_a = square ? nil : take(3 * L * 4);
        id<MTLBuffer> work_b = take(3 * L * 4);
        id<MTLBuffer> outw = take(nw * 4);
        id<MTLBuffer> carry = take((uint64_t)base.nblocks * 4);
        id<MTLBuffer> totals = take((uint64_t)(groups + 1) * 4);
        copy(in_a.contents, a, an * 8);
        if (!square) copy(in_b.contents, b, bn * 8);

        Plan plan = plan_for(log_n);
        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (square) {
            Params sq = base;
            sq.flags = FLAG_SQUARE;
            forward(enc, work_b, in_a, (uint32_t)na, &plan, sq, mul_contig, work_b, nil);
        } else {
            forward(enc, work_a, in_a, (uint32_t)na, &plan, base, fwd_contig, nil, nil);
            forward(enc, work_b, in_b, (uint32_t)nb, &plan, base, mul_contig, work_a, nil);
        }
        inverse(enc, work_b, &plan, base, outw, carry, totals);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int status = cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
        if (status == 0) copy(out, outw.contents, nw * 4);
        give(in_a);
        give(in_b);
        give(work_a);
        give(work_b);
        give(outw);
        give(carry);
        give(totals);
        return status;
    }
}

// Transforms b at length 2^log_n and keeps it on the GPU for any number of
// pigpu_mul_prepared calls, until pigpu_release. Returns NULL on failure.
void *pigpu_prepare(const uint64_t *b, size_t bn, int log_n) {
    if (!device || bn == 0 || log_n < CONTIG_BITS || log_n > ROOT_BITS) return NULL;
    uint64_t nb = 2 * (uint64_t)bn;
    @autoreleasepool {
        id<MTLBuffer> in_b = take(nb * 4);
        id<MTLBuffer> work = [device newBufferWithLength:3ull << (log_n + 2)
                                                 options:MTLResourceStorageModeShared];
        if (!work) {
            give(in_b);
            return NULL;
        }
        copy(in_b.contents, b, bn * 8);
        Params base = params_for(log_n, 0);
        Plan plan = plan_for(log_n);
        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        forward(enc, work, in_b, (uint32_t)nb, &plan, base, fwd_contig, nil, nil);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        give(in_b);
        if (cmd.status != MTLCommandBufferStatusCompleted) return NULL;
        return (__bridge_retained void *)work;
    }
}

void pigpu_release(void *prepared) {
    if (prepared) (void)(__bridge_transfer id<MTLBuffer>)prepared;
}

// out receives an + bn limbs: a times the bn-limb operand prepared at length
// 2^log_n, which must fit the product. Returns 0 on success.
int pigpu_mul_prepared(uint64_t *out, const uint64_t *a, size_t an, void *prepared, size_t bn,
                       int log_n) {
    if (!device || !prepared || an == 0) return -1;
    uint64_t na = 2 * (uint64_t)an, nw = na + 2 * (uint64_t)bn;
    if (nw - 1 > (1ull << log_n)) return -1;
    id<MTLBuffer> other = (__bridge id<MTLBuffer>)prepared;
    @autoreleasepool {
        Params base = params_for(log_n, nw);
        uint32_t groups = (base.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        id<MTLBuffer> in_a = take(na * 4);
        id<MTLBuffer> work = take(3ull << (log_n + 2));
        id<MTLBuffer> outw = take(nw * 4);
        id<MTLBuffer> carry = take((uint64_t)base.nblocks * 4);
        id<MTLBuffer> totals = take((uint64_t)(groups + 1) * 4);
        copy(in_a.contents, a, an * 8);
        Plan plan = plan_for(log_n);
        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        forward(enc, work, in_a, (uint32_t)na, &plan, base, mul_contig, other, nil);
        inverse(enc, work, &plan, base, outw, carry, totals);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int status = cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
        if (status == 0) copy(out, outw.contents, nw * 4);
        give(in_a);
        give(work);
        give(outw);
        give(carry);
        give(totals);
        return status;
    }
}

// 32-bit words of a `limbs`-limb operand shifted left by `shift` bits.
static uint64_t words_for(size_t limbs, uint64_t shift) {
    return shift / 32 + 2 * (uint64_t)limbs + (shift % 32 ? 1 : 0);
}

// Writes the operand shifted left by `shift` bits as words_for(len, shift)
// 32-bit words at dst.
static void copy_shifted(uint32_t *dst, const uint64_t *limbs, size_t len, uint64_t shift) {
    uint64_t skip = shift / 32;
    uint32_t bits = shift % 32;
    if (skip) memset(dst, 0, skip * 4);
    dst += skip;
    if (!bits) {
        copy(dst, limbs, len * 8);
        return;
    }
    const uint32_t *src = (const uint32_t *)limbs;
    uint64_t n = 2 * (uint64_t)len;
    const uint64_t chunk = 1u << 20;
    size_t parts = (size_t)((n + chunk - 1) / chunk);
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        uint64_t end = (i + 1) * chunk < n ? (i + 1) * chunk : n;
        for (uint64_t j = i * chunk; j < end; j++)
            dst[j] = (src[j] << bits) | (j ? src[j - 1] >> (32 - bits) : 0);
    });
    dst[n] = src[n - 1] >> (32 - bits);
}

typedef struct {
    const uint64_t *limbs;
    size_t len;
} Operand;

// One binary-splitting merge: t = (t1 << shift) q2 +- p1 t2, p = p1 p2 and
// q = q1 q2 on magnitudes, with p skipped when p2 is empty. The products
// share transforms: q2's serves t and q, p1's serves t and p, and t's two
// products are summed before a single inverse transform. p and q take their
// own transforms when theirs differ in length from t's.
//
// Outputs receive t_len, p_len and q_len limbs. With subtract set, t is the
// difference, which must not be negative. Returns 0 on success, 1 when the
// difference was negative, and another nonzero value when the GPU declined.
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
    int lt = transform_bits(c_x > c_y ? c_x : c_y);
    int lp = need_p ? transform_bits(w_p1 + w_p2 - 1) : 0;
    int lq = transform_bits(w_q1 + w_q2 - 1);
    if (lt < 0 || lp < 0 || lq < 0) return -1;
    uint64_t nw_t = 2 * (uint64_t)t_len, nw_p = 2 * (uint64_t)p_len, nw_q = 2 * (uint64_t)q_len;
    // Buffers fit the longest transform; q's can be longer than t's.
    int longest = lt > lp ? lt : lp;
    if (lq > longest) longest = lq;
    uint64_t L = 1ull << longest;
    @autoreleasepool {
        Params bt = params_for(lt, nw_t);
        bt.flags = subtract ? FLAG_SIGNED : 0;
        Params bp = params_for(lp ? lp : lt, nw_p);
        Params bq = params_for(lq, nw_q);
        Plan plan_t = plan_for(lt), plan_p = plan_for(bp.log_n), plan_q = plan_for(lq);
        uint32_t groups_t = (bt.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        uint32_t groups_p = (bp.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;
        uint32_t groups_q = (bq.nblocks + SCAN_GROUP - 1) / SCAN_GROUP;

        id<MTLBuffer> in_t1 = take(w_t1 * 4), in_q2 = take(w_q2 * 4), in_p1 = take(w_p1 * 4),
                      in_t2 = take(w_t2 * 4), in_q1 = take(w_q1 * 4);
        id<MTLBuffer> in_p2 = need_p ? take(w_p2 * 4) : nil;
        // p1's transform reuses q2's buffer once t1's product has consumed it,
        // unless q still needs it; the root merge then holds three buffers.
        int share_q = lq == lt;
        id<MTLBuffer> fq2 = take(3 * L * 4), fp1 = share_q ? take(3 * L * 4) : fq2,
                      wa = take(3 * L * 4), wb = take(3 * L * 4);
        id<MTLBuffer> out_t = take(nw_t * 4), out_p = need_p ? take(nw_p * 4) : nil,
                      out_q = take(nw_q * 4);
        uint32_t nblocks = bt.nblocks > bp.nblocks ? bt.nblocks : bp.nblocks;
        if (bq.nblocks > nblocks) nblocks = bq.nblocks;
        id<MTLBuffer> carry = take((uint64_t)nblocks * 4);
        id<MTLBuffer> tot_t = take((groups_t + 1) * 4), tot_p = take((groups_p + 1) * 4),
                      tot_q = take((groups_q + 1) * 4);
        copy_shifted(in_t1.contents, t1->limbs, t1->len, shift);
        copy(in_q2.contents, q2->limbs, q2->len * 8);
        copy(in_p1.contents, p1->limbs, p1->len * 8);
        copy(in_t2.contents, t2->limbs, t2->len * 8);
        copy(in_q1.contents, q1->limbs, q1->len * 8);
        if (need_p) copy(in_p2.contents, p2->limbs, p2->len * 8);

        id<MTLCommandBuffer> cmd = [next_queue() commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        // t: wa holds the pointwise product of t1 and q2, which the product of
        // p1 and t2 in wb is added to or subtracted from.
        forward(enc, fq2, in_q2, (uint32_t)w_q2, &plan_t, bt, fwd_contig, nil, nil);
        forward(enc, wa, in_t1, (uint32_t)w_t1, &plan_t, bt, prod_contig, fq2, nil);
        forward(enc, fp1, in_p1, (uint32_t)w_p1, &plan_t, bt, fwd_contig, nil, nil);
        Params acc = bt;
        acc.flags = subtract ? FLAG_SUB : FLAG_ADD;
        forward(enc, wb, in_t2, (uint32_t)w_t2, &plan_t, acc, mul_contig, fp1, wa);
        inverse(enc, wb, &plan_t, bt, out_t, carry, tot_t);
        if (need_p) {
            if (lp == lt) {
                forward(enc, wa, in_p2, (uint32_t)w_p2, &plan_t, bp, mul_contig, fp1, nil);
            } else {
                forward(enc, wb, in_p1, (uint32_t)w_p1, &plan_p, bp, fwd_contig, nil, nil);
                forward(enc, wa, in_p2, (uint32_t)w_p2, &plan_p, bp, mul_contig, wb, nil);
            }
            inverse(enc, wa, &plan_p, bp, out_p, carry, tot_p);
        }
        if (share_q) {
            forward(enc, wb, in_q1, (uint32_t)w_q1, &plan_t, bq, mul_contig, fq2, nil);
        } else {
            forward(enc, wa, in_q2, (uint32_t)w_q2, &plan_q, bq, fwd_contig, nil, nil);
            forward(enc, wb, in_q1, (uint32_t)w_q1, &plan_q, bq, mul_contig, wa, nil);
        }
        inverse(enc, wb, &plan_q, bq, out_q, carry, tot_q);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int status = cmd.status == MTLCommandBufferStatusCompleted ? 0 : -2;
        // Carry state 0 out of the top word is a borrow: the difference was
        // negative.
        if (status == 0 && ((uint32_t *)tot_t.contents)[groups_t] != 1) status = 1;
        if (status == 0) {
            copy(t, out_t.contents, nw_t * 4);
            if (need_p) copy(p, out_p.contents, nw_p * 4);
            copy(q, out_q.contents, nw_q * 4);
        }
        id<MTLBuffer> used[] = {in_t1, in_q2, in_p1, in_t2, in_q1, in_p2, fq2, wa, wb,
                                out_t, out_p, out_q, carry, tot_t, tot_p, tot_q,
                                share_q ? fp1 : nil};
        for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) give(used[i]);
        return status;
    }
}
