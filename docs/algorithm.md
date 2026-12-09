# Algorithm and implementation

`pi-calc` computes pi with the [Chudnovsky formula](https://en.wikipedia.org/wiki/Chudnovsky_algorithm), the same family of rapidly convergent series used for record-setting pi computations.

## Formula

The program evaluates

\[
\pi = \frac{426880\sqrt{10005}}{\displaystyle\sum_{k=0}^{\infty} T_k}
\]

where

\[
T_k = \frac{(6k)!\,(13591409 + 545140134k)}
{(3k)!\,(k!)^3\,(-640320)^{3k}}.
\]

Each term contributes about 14.181 decimal digits. The number of terms is
`ceil(scale / 14.181) + 2`, where `scale` includes the requested digits and
the guard digits used to verify decimal truncation.

## Binary splitting over exact integers

The series is summed with binary splitting, the same technique used by
record-setting Chudnovsky programs. For a term range \([a,b)\) the recursion
returns a triple \((P, Q, T)\) of `rug::Integer`s with

\[
P = \prod_{k=a}^{b-1} p(k), \qquad
Q = \prod_{k=a}^{b-1} q(k), \qquad
\frac{T}{Q} = \sum_{k=a}^{b-1} (-1)^k (Ak + B)\prod_{j=a}^{k}\frac{p(j)}{q(j)},
\]

where \(A = 545140134\), \(B = 13591409\), and

\[
p(k) = (6k-5)(2k-1)(6k-1), \qquad
q(k) = k^3\,\frac{640320^3}{24}.
\]

The factorial contribution to each term is obtained from the previous one
by multiplying by \(p(k)/q(k)\). The sign and linear factor \(Ak+B\) are
applied separately, with \(p(0)=q(0)=1\). Adjacent ranges merge by

\[
P = P_1P_2, \qquad Q = Q_1Q_2, \qquad T = T_1Q_2 + P_1T_2.
\]

If \(g\) divides both \(P_1\) and \(Q_2\), it divides all three merge
results. The implementation divides those two inputs by \(g\) before
multiplying, preserving \(P/Q\) and \(T/Q\) while keeping the operands
smaller. A sieve, built in parallel segments, supplies odd prime factors,
which are collected once per 64-term block and merged in sorted order. Since
\(P\) is always odd, powers of two in \(Q\) are kept as a shift count.
Cancellation is used only in ranges of at most 2048 terms and only for primes
up to 4096; above those bounds, the exact divisions and factor bookkeeping
cost more CPU time than the smaller operands save.

Ranges of up to eight terms are not split. They accumulate one term at a time,
\(P' = P\,p(k)\), \(Q' = Q\,q(k)\) and \(T' = T\,q(k) \pm P'(Ak+B)\),
using single-word products on fixed limb arrays, which avoids the allocations
of a merge tree at the leaves. \(T\) keeps the sign of its first term, because
\(q(k)/p(k)\) exceeds \(10^{14}\), so each step only adds to or subtracts from its
magnitude.

For parallelism the series is cut into about sixteen chunks per thread, with
cut points chosen so chunks carry about the same number of bits rather than
the same number of terms. The chunks are the leaves of a binary merge tree.
Two threads per core take chunks in order, and whichever thread finishes
the second half of a tree node merges it. A thread slowed by an efficiency
core or other load takes fewer chunks rather than holding up every merge above
a fixed share of the work. At any moment a fair share of the threads wait on
GPU products, so with one thread per core several cores would sit idle; GPU
setup runs at a raised priority so the extra threads do not delay it. Ranges
too short for the GPU multiply with FLINT, whose basecase and Karatsuba
products run up to twice as fast as GMP's on Apple cores at these sizes.

Merges below the GPU threshold whose \(Q\) operands both have at least 512
limbs share transforms on the CPU the same way the GPU merge below does: six
forward and three inverse transforms instead of eight and four
(`src/cpu_merge.c`). The transforms, coefficient splitting and CRT constants
are those of FLINT's four-prime small-prime FFT, reached through its
`fft_small.h` header; the pointwise products and the CRT recombination are
the program's own. A signed \(T\) is recombined into separate positive and
negative sums that are subtracted at the end. On one M4 Max core such a merge
runs 1.1 to 1.3 times as fast as four separate FLINT products from about 500
limbs up; below that, Toom products win.

## GPU multiplication

On macOS, single products whose operands total at least 6,144 limbs and
batched binary-splitting merges from 600 limbs up run on the GPU through
Metal (`src/gpu`). Operands are cut into 32-bit coefficients and multiplied
by mixed-radix number-theoretic transforms modulo the primes
\(45\cdot2^{24}+1 = 754{,}974{,}721\), \(105\cdot2^{23}+1 = 880{,}803{,}841\),
and \(15\cdot2^{27}+1 = 2{,}013{,}265{,}921\). All three share a primitive root
of order \(15\cdot2^{23}\), supporting smooth transform lengths \(M\cdot2^k\)
(\(M \in \{1,3,5,15\}\)) up to \(15\cdot2^{22} = 62{,}914{,}560\) coefficients.
A convolution of \(L \le 15\cdot2^{22}\) coefficients is exact after Chinese
remaindering because every coefficient is below
\(L\,2^{64} < p_0p_1p_2 \approx 2^{90.1}\).

A transform of \(M\cdot2^k\) points runs as strided radix-\(2^r\), radix-3,
and radix-5 (Winograd) passes over the outer factors followed by one contiguous
4096-point radix-2 pass. Each contiguous thread keeps sixteen points in
registers and applies four radix-2 stages between threadgroup-memory exchanges,
with lazy \([0,2p)\) Harvey butterflies for the two primes below \(2^{30}\).
The forward transform is decimation in frequency into bit-reversed order and
the inverse is decimation in time back to natural order, so no permutation pass
is needed. The second operand's last forward pass, the pointwise product, and
the first inverse pass are fused into one kernel. Recombination writes 32-bit
words in blocks; each block's carry behaviour is a map from carry-in to
carry-out, and a parallel prefix composition of those maps resolves carries
even across long runs of all-ones or all-zero words.

A series merge runs its products as one GPU pass that shares transforms.
\(Q_2\)'s transform serves both \(T_1Q_2\) and \(Q_1Q_2\), and \(P_1\)'s
serves both \(P_1T_2\) and \(P_1P_2\). The two products of \(T\) are added
or subtracted pointwise before a single inverse transform, with \(T_1\)
shifted by \(Q_2\)'s power of two on the fly as the kernel loads it. A merge
then takes six forward and three inverse transforms instead of eight and four.
Small and medium merges within a chunk are grouped by smooth transform length
and dispatched together across the grid's `z` dimension (`FLAG_BATCH`), so an
entire level of merges executes in a handful of Metal dispatches. When the two
terms of \(T\) have opposite signs, coefficients may be negative: a residue
above \(p_0p_1p_2/2\) stands for a negative value, and carries between blocks
then range from \(-1\) to \(3\). If the difference were ever negative, the GPU
would report a borrow out of the top word and the merge would rerun on the CPU.

Decimal conversion multiplies every fraction at one tree level by the same
power of five (keeping factors of two as limb shifts), so each power's forward
transform is computed once while the series runs, and all products at a level
run in double-buffered `z`-batched cyclic transforms on the GPU.

GPU buffers are pooled in buckets by size class, eight per octave, reusing warm
buffers up to one octave larger so adjacent smooth sizes avoid reallocations.
For the largest runs, transform buffers for the root merge are allocated and
touched during startup so they are already mapped before the top merge arrives.
Large inputs are zero-copy mapped directly from page-aligned mimalloc buffers,
and large host copies run across multiple cores.

Smaller products, and every product when the GPU is unavailable or the size
exceeds \(15\cdot2^{22}\) coefficients, use FLINT on the CPU. Metal shaders
are precompiled to a `.metallib` at build time when `xcrun` is available, and
Metal and Foundation are loaded with `dlopen` when GPU setup starts rather than
linked, avoiding launch overhead on short CPU-only runs. The device comes from
`MTLCopyAllDevices`, skipping the display setup of `MTLCreateSystemDefaultDevice`.

## Precision and output

For a binary scale of \(b\) bits, the calculator forms the fixed-point approximation

\[
x =
\left\lfloor
\frac{426880\,\left\lfloor\sqrt{10005\cdot 2^{2b}}\right\rfloor Q}{T}
\right\rfloor.
\]

The square root runs alongside the series. With the GPU it is a Newton
iteration for \(1/\sqrt{10005}\) whose products run on the GPU, since
FLINT's square root would take several CPU cores while the series needs
them; without the GPU it is FLINT's. The series
alternates, with \(|T_1/T_0| < 2\cdot10^{-14}\) and
\(|T_k/T_{k-1}| < 10^{-14.181}\) for \(k\ge2\). The first omitted term
bounds the tail, so the two extra terms put the resulting error in pi
well below one binary unit at the requested precision plus guard digits.
The root is within two units of exact before multiplication by
\(426880Q/T < 0.032\). The final division uses a Newton reciprocal of
\(T\) whose products run on the GPU, and returns a quotient within one unit
of the exact floor; without the GPU, FLINT's division loses less than one unit.
The numerator \(426880\,\text{root}\cdot Q\) is formed on the GPU alongside the
reciprocal; on the CPU it took several times as long and slowed the
reciprocal's own CPU work. Each Newton step forms its residual
\(2^n - m\) in \(m\)'s storage, from the bits of \(m\) below \(2^n\),
rather than building \(2^n\) and subtracting.
Before division, Q and T are both truncated past three limbs beyond the
output precision; that common rescaling changes the quotient by orders of
magnitude less than one ulp. Together, these bounds keep the error below
three units in the bit position corresponding to the requested precision plus
guard digits. If the limb-aligned scale \(b\) is larger than that requested
precision, the additional low bits are representation padding. They make
chunk extraction cheaper, but the series-tail bound is not claimed at that
padded scale.

Decimal conversion uses a binary tree whose top levels run in parallel. The
output is divided into fixed-width chunks of 2,048 digits (4,096 above two
million digits) and the powers \(5^k, 5^{2k}, 5^{4k}, \ldots\) are computed
once, overlapping the series (the matching powers of two are exact limb shifts).
At each tree level, multiplication by the appropriate power of five separates
the lower half of the remaining digits without division; the upper and lower
halves then convert independently. Each leaf recursively splits power-of-two
chunks down to 256 digits on stack arrays using precomputed small powers of
five, then multiplies by \(10^{19}\) one word at a time: each product carries
the next 19 digits out of its top word, and the low words that can no longer
reach the remaining digits are dropped as they go.

The first pass uses 32 decimal digits' worth of extra binary precision
and checks 16 extra decimal digits before truncating. A suffix of all
zeros or all nines triggers a retry at higher precision, since the
fixed-point error could cross a truncation boundary. The calculator
prints the integer part and exactly the requested number of fractional
digits.

`--quiet` sends only the pi value to standard output. In normal mode the pi
value goes to standard output, with timing and iteration details on standard
error. This lets scripts pipe the digits directly while keeping performance
information visible.

## Complexity and bounds

There is no fixed digit limit. Precision and term indexes use machine-word-sized
integers, with overflow checked before computation. The GMP backend also limits
any single integer to 2,147,483,647 limbs; the calculator validates the largest
intermediate against that bound before starting. Practical requests are bounded
by available memory, address space, backend representation, and time. Runtime grows with the number of Chudnovsky terms and the cost of multiplying,
dividing, and converting large integers.

The implementation uses [GMP](https://gmplib.org/) through the
[`rug`](https://docs.rs/rug/) crate for the series representation and small arithmetic.
Large multiplications run on the GPU where available and otherwise call FLINT's small-prime
FFT directly on GMP limbs; the square root and the final division use Newton iterations
built on those products (FLINT's division without the GPU). FLINT worker threads are sized from the available parallelism, with each
concurrent task given a bounded worker share. GMP, FLINT, and Rust allocations use mimalloc,
which keeps freed memory for a second before returning it to the system, so large
temporaries are not faulted in again; FLINT thread-local FFT caches are cleaned up before
worker threads exit.
