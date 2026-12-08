# ReckTEK fork of jixel 0.5.15

This is `awxkee/jixel` at tag `0.5.15` (commit `3549a56`) with the changes below, for Tessera. The aim is one rule: **the same bytes on every
target and with any number of threads**. We do not track upstream; a new upstream version is a new fork branch, and it has to pass the
tests in `tests/recktek.rs` and the golden files of Tessera again.

What was measured on the unpatched crate (29 pictures, 4 efforts, 3 qualities, 348 encodes): the encoder gave other bytes on every
instruction set (246 of 348 files differed between AVX2 with FMA and plain scalar code; SSE4.1 against scalar 251; wasm simd128 against scalar
265), and other bytes on Windows and on Linux even with the same instruction set (about 32 of 348), because of the platform's maths library.

## Changes

* **No fused multiply-add.** `fmla` and `f_fmla` are `a * b + c` on every target. They were fused on AArch64 and in builds with `fma` on, which would have given other bytes there.
* **No upstream instruction-set code.** The features `avx`, `sse`, `neon` and `wasm` and the directories `src/avx`, `src/sse`, `src/neon`,
  `src/wasm` and the SIMD files in `src/simd` are gone. `src/simd/scaled_add.rs` and `src/simd/rgb8_blend.rs` are kept as pure scalar helpers;
  `src/splines.rs` gates its AArch64 NEON hooks behind `feature = "neon"`. `msssim-lite` is depended on with `default-features = false` (no SIMD).
  The `cfg` conditions that named the removed features in the rest of the source are now always false and are left alone (the `unexpected_cfgs`
  lint is allowed for them). The scalar code gives the same bytes on Windows, Linux and wasm32.
* **AVX2 kernels that give the scalar bits (`src/vector.rs`).** Chosen at run time on x86-64 when the CPU has AVX2; every other target, and a
  build that turns `fma` on for the scalar code too, runs the scalar code. The scalar functions stay where they were as the reference. The
  kernels: the forward transforms 8 x 8, 16 x 16 and 32 x 32, the inverse transforms of the same sizes, the coefficient scoring kernel
  (`sse_and_rate`, with and without levels) and the reconstruction quantizer (`recon_quantize`). The rules that keep the bits: the same
  operations in the same order for each value, a multiply and an add where the scalar code has `a * b + c` (never a fused multiply-add),
  rounding half away from zero found from the truncated value (exact), and every sum added up one value at a time in the scalar order (the
  vector code finds the values, the adds stay in order, and a value that is not scored adds +0.0). The scalar code's table of
  `numerator / q` quotients is a table of correctly rounded divisions, so the vector code divides. The `unsafe` of the intrinsics is only in `src/vector.rs`, each block with a `SAFETY` line.
  The hidden module `recktek_kernels` (not part of the API) switches the kernels off and on and runs a kernel on either code, for the tests.
* **No `extraslow` feature** (and no `cvvdp-lite` or `ssimu2-lite`, which carry instruction-set code of their own). `Speed::ExtraSlow` encodes
  as `Speed::Slow`.
* **Maths through `libm`.** Every `powf`, `exp`, `exp2`, `ln`, `log2`, `sin`, `cos`, `atan`, `atan2`, `cbrt` and `hypot` (and `tanh`, `ln_1p` in tests)
  is called as a method of the `Lm` trait in `src/lm.rs` (`powf_lm`, `exp_lm`...), which calls the `libm` crate. That includes
  `distance_from_quality`. `mul_add`, `sqrt`, `powi` and the rounding functions are exact on every target and stay.
* **A NaN quality is an error.** `distance_from_quality(NaN)` returns NaN instead of panicking; every encoder entry point refuses a NaN distance
  with `EncodeError::InvalidDistance`.
* **Threads are lent, never started.** `src/thread_pool.rs` starts no thread. `EncodeConfig::parallel`, `JpegTranscodeConfig::parallel`, and
  `FlMeta::parallel` take a `SharedParallel` (a `Parallel` the host implements: `run(count, job)` calls `job(i)` once for each `i` and returns
  when all are done). `num_threads` is now the most lanes the work is split into (default 1, no call to `available_parallelism`); without a host
  the lanes run in order on the calling thread. Work found inside a lane runs in that lane. The bytes do not depend on lanes or on the host's threads.
* **No environment reads.** (There were none; `thread_pool::tests::the_encoder_starts_no_thread` keeps it so, and keeps `thread::spawn`,
  `available_parallelism` and `std::env` out of the library.)
* **Lossless with upsampling on a grey picture** (a flat grey picture was found to be an upscaled copy and the downsampling read planes it
  does not have) no longer panics: grey pictures are written at full size.
* The workspace members (`app`, `stats`, `tuner`, `meanstats`) and `tools` are removed; `Cargo.lock` is committed.

## Tests of the fork

`cargo test --test recktek` (lent threads give the same bytes as none for 3 efforts with and without alpha; many lanes without a host run in
order; NaN quality; the quality curve equals `libm`'s; flat grey pictures with upsampling; each AVX2 kernel gives the scalar bits over zeros of
both signs, ties, tiny and huge values, levels past `i32` and noise; whole files at 5 efforts, 5 qualities, 4 sizes, 1 and 4 lanes, grey and
alpha are the same bytes with the AVX2 kernels on and off) and `cargo test --lib thread_pool`.

Two of upstream's tests changed with the behaviour they check, both in `src/encode_image.rs`:

* `srgb_linearization_uses_requested_threads` lends its own four threads: without a host the lanes run in order, and its barrier would wait forever.
* `quality_nan_panics` became `quality_nan_stays_nan`.
