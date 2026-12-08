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
using in-place products by single words, which avoids the allocations of a
merge tree at the leaves.

For parallelism the series is cut into about sixteen chunks per thread, with
cut points chosen so chunks carry about the same number of bits rather than
the same number of terms. The chunks are the leaves of a binary merge tree.
One thread per core takes chunks in order, and whichever thread finishes
the second half of a tree node merges it. A thread slowed by an efficiency
core or other load takes fewer chunks rather than holding up every merge above
a fixed share of the work. More threads than cores would add no balance and
would starve the work that starts alongside the series, such as GPU setup.

## GPU multiplication

On macOS, products whose operands total at least 6144 limbs run on the GPU
through Metal (`src/gpu`). Operands are cut into 32-bit coefficients and multiplied by
number-theoretic transforms modulo the primes \(7\cdot2^{26}+1\),
\(27\cdot2^{26}+1\) and \(15\cdot2^{27}+1\), each below \(2^{31}\).
A cyclic convolution of \(L \le 2^{26}\) coefficients is exact after
Chinese remaindering because every coefficient is below
\(L\,2^{64} < p_0p_1p_2 \approx 2^{90.5}\).

A transform of \(2^n\) points runs as strided passes over the top
\(n-12\) bits and one contiguous 4096-point pass. Each thread keeps sixteen
points in registers and applies four radix-2 stages between threadgroup-memory
exchanges; the register networks are written out in full because the Metal
compiler spills looped versions to memory. The forward transform is
decimation in frequency into bit-reversed order and the inverse is decimation
in time back to natural order, so no permutation pass is needed. The second
operand's last forward pass, the pointwise product and the first inverse pass
are fused into one kernel. Recombination writes 32-bit words in blocks; each
block's carry behaviour is a map from carry-in to carry-out, and a parallel
prefix composition of those maps resolves carries even across long runs of
all-ones or all-zero words.

A series merge runs its products as one GPU pass that shares transforms.
\(Q_2\)'s transform serves both \(T_1Q_2\) and \(Q_1Q_2\), and \(P_1\)'s
serves both \(P_1T_2\) and \(P_1P_2\). The two products of \(T\) are added
or subtracted pointwise before a single inverse transform, with \(T_1\)
shifted by \(Q_2\)'s power of two as it is copied in. A merge then takes
six forward and three inverse transforms instead of eight and four; \(P\)
or \(Q\) takes its own transforms when its product needs a different
length from \(T\)'s. The sum stays exact because each product's coefficients
are below \(L\,2^{63}\). When the two terms of \(T\) have opposite signs, which happens whenever the
left range has an odd number of terms, coefficients may be negative:
a residue above \(p_0p_1p_2/2\) stands for a negative value, and carries
between blocks then range from \(-1\) to \(3\). The left term dominates, so
the difference is never negative in practice; if it were, the GPU would
report a borrow out of the top word and the merge would rerun on the CPU.

Decimal conversion multiplies every fraction at one tree level by the same
power of ten, so each power's forward transform is computed once, while
the series runs, and kept on the GPU for those products.

GPU buffers are pooled by size class. A command buffer that first touches a
freshly allocated buffer waits while the system maps its pages, which can
take tens of milliseconds for the largest transforms, so the transform buffers
for the largest products are allocated and touched during the first few
hundred milliseconds, while the GPU is otherwise idle. Large operands are
copied in and out of GPU buffers on several cores.

Smaller products, and every product when the GPU is unavailable or the size
exceeds \(2^{26}\) coefficients, use FLINT on the CPU. Metal and Foundation
are loaded with `dlopen` when GPU setup starts rather than linked, since
linking them adds about a millisecond to every launch, including the short
runs that never use the GPU.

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
Before division, Q and T are both truncated past three limbs beyond the
output precision; that common rescaling changes the quotient by orders of
magnitude less than one ulp. Together, these bounds keep the error below
three units in the bit position corresponding to the requested precision plus
guard digits. If the limb-aligned scale \(b\) is larger than that requested
precision, the additional low bits are representation padding. They make
chunk extraction cheaper, but the series-tail bound is not claimed at that
padded scale.

Decimal conversion uses a binary tree whose top levels run in parallel. The
output is divided into fixed-width chunks of at most 12,288 digits and the
powers \(10^k,10^{2k},10^{4k},\ldots\) are computed once, overlapping the
series. At each tree level, multiplication by the appropriate power separates
the lower half of the remaining digits without division; the upper and lower
halves then convert independently. FLINT's radix
conversion formats the extracted integers, and chunks are zero-padded to their
fixed widths.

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
built on those products (FLINT's division without the GPU), and decimal strings of each chunk use FLINT's radix
conversion. FLINT worker threads are sized from the available parallelism, with each
concurrent task given a bounded worker share. GMP, FLINT, and Rust allocations use mimalloc,
which keeps freed memory for a second before returning it to the system, so large
temporaries are not faulted in again; FLINT thread-local FFT caches are cleaned up before
worker threads exit.
