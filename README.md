# pi-calc

A fast pi calculator using the Chudnovsky algorithm. Written in Rust.

Computes pi to arbitrary precision without a fixed digit ceiling.

## Usage

```
pi-calc [FLAGS] [DIGITS]
```

- `DIGITS` -- number of decimal digits (default: 1000; limited only by memory, backend representation, and time)
- `-q, --quiet` -- suppress timing info, output only the digits
- `-h, --help` -- print help

### Examples

```
pi-calc           # 1000 digits
pi-calc 100       # 100 digits
pi-calc -q 10000  # 10000 digits, quiet mode
```

## How it works

Uses the [Chudnovsky algorithm](https://en.wikipedia.org/wiki/Chudnovsky_algorithm), the same method used for world-record pi computations. Each iteration yields ~14.18 digits.

The series is summed by binary splitting over GMP integers. On macOS, large products run
on the GPU through Metal as three-prime number-theoretic transforms, alongside FLINT's
vectorized CPU arithmetic for smaller ones; the square root and the final division are
Newton iterations built on those products. Elsewhere, or with `PI_CALC_NO_GPU=1`,
everything runs on FLINT. GMP and FLINT allocations go through mimalloc. Decimal digits
are extracted as a binary tree using precomputed powers of ten. See [docs/algorithm.md](docs/algorithm.md).

## Performance

Release-build wall time on an Apple M4 Max (14-core CPU, 32-core GPU) with Rust 1.96.1,
with stdout redirected away from the terminal. Medians of interleaved runs (nine at 1 and
10 million, fifteen at 100 million, two at 200 million). The two builds produce
byte-identical digits.

| Decimal digits | CPU only (FLINT, `8a11424`) | CPU + GPU | Speedup |
| ---: | ---: | ---: | ---: |
| 1,000,000 | 0.024 s | 0.024 s | 1.0× |
| 10,000,000 | 0.224 s | 0.193 s | 1.2× |
| 100,000,000 | 2.92 s | 1.56 s | 1.9× |
| 200,000,000 | 6.37 s | 3.27 s | 1.9× |

Below eight million digits the GPU is not used: the run finishes before the GPU's setup
pays off. At 100 million digits peak resident memory is 2.43 GB (1.97 GB CPU only); the peak
memory footprint, which also counts GPU buffers, is 5.9 GB.

To measure the release build on your machine without including terminal output time:

```sh
cargo build --release
/usr/bin/time -p target/release/pi-calc --quiet 100000 > /dev/null
```

## Build

Requires Rust 1.85+, autotools, and GMP/MPFR dev libraries. On macOS the Xcode command
line tools provide the Metal framework; the GPU kernels compile at startup, so no separate
Metal toolchain is needed.

```bash
# Debian/Ubuntu
sudo apt install autoconf automake libtool libgmp-dev libmpfr-dev libmpc-dev

cargo build --release
```

## Test

The integration suite verifies output digits and CLI error handling:

```sh
cargo test
cargo clippy --all-targets --all-features -- -D warnings
```

## License

MIT
