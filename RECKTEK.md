# ReckTEK fork of jixel 0.5.6

This is `awxkee/jixel` at tag `0.5.6` (commit `80d3aa28`) with the changes below, for Tessera. The aim is one rule: **the same bytes on every
target and with any number of threads**. We do not track upstream; a new upstream version is a new fork branch, and it has to pass the
tests in `tests/recktek.rs` and the golden files of Tessera again.

What was measured on the unpatched crate (29 pictures, 4 efforts, 3 qualities, 348 encodes): the encoder gave other bytes on every
instruction set (246 of 348 files differed between AVX2 with FMA and plain scalar code; SSE4.1 against scalar 251; wasm simd128 against scalar
265), and other bytes on Windows and on Linux even with the same instruction set (about 32 of 348), because of the platform's maths library.

## Changes

* **No instruction-set code.** The features `avx`, `sse`, `neon` and `wasm` and the directories `src/avx`, `src/sse`, `src/neon`, `src/wasm`
  and `src/simd` are gone. The `cfg` conditions that named them in the rest of the source are now always false and are left alone (the
  `unexpected_cfgs` lint is allowed for them). Nothing can switch an instruction-set path on by accident. The scalar code gives the same
  bytes on Windows, Linux and wasm32.
* **No `extraslow` feature** (and no `cvvdp-lite` or `ssimu2-lite`, which carry instruction-set code of their own). `Speed::ExtraSlow` encodes
  as `Speed::Slow`.
* **Maths through `libm`.** Every `powf`, `exp`, `exp2`, `ln`, `log2`, `atan2`, `cbrt` and `hypot` (and `sin`, `cos`, `tanh`, `ln_1p` in tests)
  is called as a method of the `Lm` trait in `src/lm.rs` (`powf_lm`, `exp_lm`...), which calls the `libm` crate. That includes
  `distance_from_quality`. `mul_add`, `sqrt`, `powi` and the rounding functions are exact on every target and stay.
* **A NaN quality is an error.** `distance_from_quality(NaN)` returns NaN instead of panicking; every encoder entry point refuses a NaN distance
  with `EncodeError::InvalidDistance`.
* **Threads are lent, never started.** `src/thread_pool.rs` starts no thread. `EncodeConfig::parallel` and `JpegTranscodeConfig::parallel` take a
  `SharedParallel` (a `Parallel` the host implements: `run(count, job)` calls `job(i)` once for each `i` and returns when all are done).
  `num_threads` is now the most lanes the work is split into (default 1, no call to `available_parallelism`); without a host the lanes run
  in order on the calling thread. Work found inside a lane runs in that lane. The bytes do not depend on lanes or on the host's threads.
* **No environment reads.** (There were none; `thread_pool::tests::the_encoder_starts_no_thread` keeps it so, and keeps `thread::spawn`,
  `available_parallelism` and `std::env` out of the library.)
* **Lossless with upsampling on a grey picture** (a flat grey picture was found to be an upscaled copy and the downsampling read planes it
  does not have) no longer panics: grey pictures are written at full size.
* The workspace members (`app`, `stats`, `tuner`, `meanstats`) and `tools` are removed; `Cargo.lock` is committed.

## Tests of the fork

`cargo test --test recktek` (lent threads give the same bytes as none for 3 efforts with and without alpha; many lanes without a host run in
order; NaN quality; the quality curve equals `libm`'s; flat grey pictures with upsampling) and `cargo test --lib thread_pool`.

Three of upstream's tests changed with the behaviour they check, all in `src/encode_image.rs`:

* `srgb_linearization_uses_requested_threads` lends its own four threads: without a host the lanes run in order, and its barrier would wait forever.
* `quality_nan_panics` became `quality_nan_stays_nan`.
* `splines_join_crossed_grid_lines` asks for 18% saved instead of 20%: the scalar code and `libm` maths save 19.25% on that picture.
