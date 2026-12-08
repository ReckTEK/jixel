//! Run-time chosen AVX2 versions of the kernels that take the time in lossy encoding (ReckTEK fork).
//!
//! Every kernel here gives the same bits as its scalar twin, which stays in its own module as the reference and as the path for every
//! other target. The rules that keep it so: the same operations in the same order on each value, a multiply and an add where the
//! scalar code has `a * b + c` (never a fused multiply-add, so the path is off in a build that turns `fma` on for the scalar code too),
//! the same rounding, and every sum added up one value at a time in the scalar order (the vector code finds the values, the adds stay
//! in order). `tests/recktek.rs` compares the bits of each kernel with the scalar one and the bytes of whole files with the path
//! on and off.
//!
//! The `unsafe` of the intrinsics is only here: the calls of the `target_feature` functions after the CPU was asked, and the pointer
//! loads and stores. Each block has a `SAFETY` line.

use crate::dct::{self, DctInput};
use crate::group::DequantBias;
use crate::inflated_cost::{self, RateLog2Lut};
use std::sync::atomic::{AtomicBool, Ordering};

/// Set by [`set_enabled`] to compare the vector path with the scalar one.
static FORCED_OFF: AtomicBool = AtomicBool::new(false);

/// Turns the vector path off or on again for the whole process. The bytes of a file are the same either way; this is for tests.
pub(crate) fn set_enabled(enabled: bool) {
    FORCED_OFF.store(!enabled, Ordering::Relaxed);
}

/// Whether the vector kernels can run here and are not switched off.
#[inline]
pub(crate) fn enabled() -> bool {
    available() && !FORCED_OFF.load(Ordering::Relaxed)
}

/// Whether this CPU has the instructions (and the build leaves the scalar code without fused multiply-add).
pub(crate) fn available() -> bool {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    {
        static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FOUND.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
    {
        false
    }
}

pub(crate) fn dct16x16(input: DctInput<'_, 16, 16>, output: &mut [f32; 256]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe { x86::dct16x16(input, output) };
    }
    dct::dct16x16_scalar_input(input, output);
}

pub(crate) fn dct32x32(input: DctInput<'_, 32, 32>, output: &mut [f32; 1024]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe { x86::dct32x32(input, output) };
    }
    dct::dct32x32_scalar_input(input, output);
}

pub(crate) fn dct8x8(input: DctInput<'_, 8, 8>, output: &mut [f32; 64]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe { x86::dct8x8(input, output) };
    }
    dct::dct8x8_scalar_input(input, output);
}

pub(crate) fn inv_dct8x8(input: DctInput<'_, 8, 8>, output: &mut [f32; 64]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe { x86::inv_dct8x8(input, output) };
    }
    dct::inv_dct8x8(input, output);
}

pub(crate) fn inv_dct16x16(input: DctInput<'_, 16, 16>, output: &mut [f32; 256]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe { x86::inv_dct16x16(input, output) };
    }
    dct::inv_dct16x16(input, output);
}

pub(crate) fn inv_dct32x32(input: DctInput<'_, 32, 32>, output: &mut [f32; 1024]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe { x86::inv_dct32x32(input, output) };
    }
    dct::inv_dct32x32(input, output);
}

/// The scalar `recon_quantize_scalar` or the same bits from AVX2.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_quantize<const BIASED: bool, const COMPUTE_RATE: bool>(
    coeff: &[f32],
    inv: &[f32],
    matrix: &[f32],
    quant_scale: f32,
    bias: DequantBias,
    thresholds: &[f32; 4],
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    coeff_error: &mut [f32],
    rate_log2_lut: &RateLog2Lut,
    scan_pos: &[u32],
) -> f32 {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() && width.is_multiple_of(8) {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe {
            x86::recon_quantize::<BIASED, COMPUTE_RATE>(
                coeff,
                inv,
                matrix,
                quant_scale,
                bias,
                thresholds,
                width,
                height,
                half,
                cx,
                cy,
                coeff_error,
                rate_log2_lut,
                scan_pos,
            )
        };
    }
    inflated_cost::recon_quantize_scalar::<BIASED, COMPUTE_RATE>(
        coeff,
        inv,
        matrix,
        quant_scale,
        bias,
        thresholds,
        width,
        height,
        half,
        cx,
        cy,
        coeff_error,
        rate_log2_lut,
        scan_pos,
    )
}

/// The scalar kernel `sse_and_rate_scalar_impl` or the same bits from AVX2.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sse_and_rate<const BIASED: bool, const SAVE_LEVELS: bool>(
    coeff: &[f32],
    inv_matrix: &[f32],
    q_scaled: f32,
    bias: DequantBias,
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    rate_log2_lut: &RateLog2Lut,
    thr: &[f32; 4],
    scan_pos: &[u32],
    levels: &mut [i32],
) -> (f32, usize, f32, u32) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if enabled() && width.is_multiple_of(8) {
        // SAFETY: `enabled` is true only when the CPU has AVX2.
        return unsafe {
            x86::sse_and_rate::<BIASED, SAVE_LEVELS>(
                coeff,
                inv_matrix,
                q_scaled,
                bias,
                width,
                height,
                half,
                cx,
                cy,
                rate_log2_lut,
                thr,
                scan_pos,
                levels,
            )
        };
    }
    inflated_cost::sse_and_rate_scalar_impl::<BIASED, SAVE_LEVELS>(
        coeff,
        inv_matrix,
        q_scaled,
        bias,
        width,
        height,
        half,
        cx,
        cy,
        rate_log2_lut,
        thr,
        scan_pos,
        levels,
    )
}

/// The `SseAndRateFn` of the scalar module, with the vector path in front.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sse_and_rate_fixed<const BIASED: bool>(
    coeff: &[f32],
    inv_matrix: &[f32],
    q_scaled: f32,
    bias: DequantBias,
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    rate_log2_lut: &RateLog2Lut,
    thr: &[f32; 4],
    scan_pos: &[u32],
) -> (f32, usize, f32, u32) {
    sse_and_rate::<BIASED, false>(
        coeff,
        inv_matrix,
        q_scaled,
        bias,
        width,
        height,
        half,
        cx,
        cy,
        rate_log2_lut,
        thr,
        scan_pos,
        &mut [],
    )
}

/// The `SseAndQuantizeFn` with the vector path in front.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sse_and_quantize<const BIASED: bool>(
    coeff: &[f32],
    inv_matrix: &[f32],
    q_scaled: f32,
    bias: DequantBias,
    width: usize,
    height: usize,
    half: usize,
    cx: usize,
    cy: usize,
    rate_log2_lut: &RateLog2Lut,
    thr: &[f32; 4],
    scan_pos: &[u32],
    levels: &mut [i32],
) -> (f32, usize, f32, u32) {
    sse_and_rate::<BIASED, true>(
        coeff,
        inv_matrix,
        q_scaled,
        bias,
        width,
        height,
        half,
        cx,
        cy,
        rate_log2_lut,
        thr,
        scan_pos,
        levels,
    )
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
mod x86 {
    use super::{DctInput, DequantBias, RateLog2Lut};
    use crate::inflated_cost::rate_log2_with_lut;
    use std::arch::x86_64::*;

    /// Eight floats in a register: the transforms below do one scalar transform in each lane.
    type V = __m256;

    /// The forward one-dimensional transform of the scalar `dct1d_*` (the same operations in the same order, `fmla` as a multiply and
    /// an add), for a size `$n` above 2, with one column of the block in each lane of a register.
    macro_rules! forward {
        ($name:ident, $half:ident, $n:literal, $wc:path) => {
            #[target_feature(enable = "avx2")]
            #[inline]
            fn $name(buf: &mut [V; $n]) {
                const H: usize = $n / 2;
                let mut even = [_mm256_setzero_ps(); H];
                let mut odd = [_mm256_setzero_ps(); H];
                for i in 0..H {
                    even[i] = _mm256_add_ps(buf[i], buf[$n - 1 - i]);
                    odd[i] = _mm256_mul_ps(_mm256_sub_ps(buf[i], buf[$n - 1 - i]), _mm256_set1_ps($wc[i]));
                }
                $half(&mut even);
                $half(&mut odd);
                odd[0] = _mm256_add_ps(
                    _mm256_mul_ps(odd[0], _mm256_set1_ps(std::f32::consts::SQRT_2)),
                    odd[1],
                );
                for i in 1..H.saturating_sub(1) {
                    odd[i] = _mm256_add_ps(odd[i], odd[i + 1]);
                }
                for i in 0..H {
                    buf[2 * i] = even[i];
                    buf[2 * i + 1] = odd[i];
                }
            }
        };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn forward2(buf: &mut [V; 2]) {
        let (a, b) = (buf[0], buf[1]);
        buf[0] = _mm256_add_ps(a, b);
        buf[1] = _mm256_sub_ps(a, b);
    }

    forward!(forward4, forward2, 4, crate::dct::WC4);
    forward!(forward8, forward4, 8, crate::dct::WC8);
    forward!(forward16, forward8, 16, crate::dct::WC16);
    forward!(forward32, forward16, 32, crate::dct::WC32);

    /// Turns eight rows of eight into eight columns of eight.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn transpose8(r: &mut [V; 8]) {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        r[0] = _mm256_permute2f128_ps::<0x20>(u0, u4);
        r[1] = _mm256_permute2f128_ps::<0x20>(u1, u5);
        r[2] = _mm256_permute2f128_ps::<0x20>(u2, u6);
        r[3] = _mm256_permute2f128_ps::<0x20>(u3, u7);
        r[4] = _mm256_permute2f128_ps::<0x31>(u0, u4);
        r[5] = _mm256_permute2f128_ps::<0x31>(u1, u5);
        r[6] = _mm256_permute2f128_ps::<0x31>(u2, u6);
        r[7] = _mm256_permute2f128_ps::<0x31>(u3, u7);
    }

    /// Per column pass, then per row pass, of the scalar `dct{N}x{N}_scalar_input`: the transform of each column of the input, then of
    /// each row of that, times `scale`, written transposed.
    macro_rules! forward_square {
        ($name:ident, $n:literal, $scale:expr, $dct:ident) => {
            /// # Safety
            /// The CPU must have AVX2.
            #[target_feature(enable = "avx2")]
            pub(super) unsafe fn $name(input: DctInput<'_, $n, $n>, output: &mut [f32; $n * $n]) {
                let mut after = [0.0f32; $n * $n];
                for u0 in (0..$n).step_by(8) {
                    let mut col = [_mm256_setzero_ps(); $n];
                    for (i, slot) in col.iter_mut().enumerate() {
                        // SAFETY: the row holds $n values and `u0 + 8` is at most $n.
                        *slot = unsafe { _mm256_loadu_ps(input.row(i)[u0..u0 + 8].as_ptr()) };
                    }
                    $dct(&mut col);
                    for (v, value) in col.iter().enumerate() {
                        // SAFETY: the slice holds the eight floats written.
                        unsafe { _mm256_storeu_ps(after[v * $n + u0..v * $n + u0 + 8].as_mut_ptr(), *value) };
                    }
                }
                let scale = _mm256_set1_ps($scale);
                for v0 in (0..$n).step_by(8) {
                    let mut x = [_mm256_setzero_ps(); $n];
                    for b0 in (0..$n).step_by(8) {
                        let mut rows = [_mm256_setzero_ps(); 8];
                        for (l, row) in rows.iter_mut().enumerate() {
                            let start = (v0 + l) * $n + b0;
                            // SAFETY: the slice holds eight floats.
                            *row = unsafe { _mm256_loadu_ps(after[start..start + 8].as_ptr()) };
                        }
                        transpose8(&mut rows);
                        x[b0..b0 + 8].copy_from_slice(&rows);
                    }
                    $dct(&mut x);
                    for (u, value) in x.iter().enumerate() {
                        let start = u * $n + v0;
                        // SAFETY: the slice holds the eight floats written.
                        unsafe {
                            _mm256_storeu_ps(
                                output[start..start + 8].as_mut_ptr(),
                                _mm256_mul_ps(*value, scale),
                            )
                        };
                    }
                }
            }
        };
    }

    forward_square!(dct16x16, 16, 1.0 / 256.0, forward16);
    forward_square!(dct32x32, 32, 1.0 / 1024.0, forward32);

    /// The inverse one-dimensional transform of the scalar `inv_dct1d_*`, in the same operations and order, for a size `$n` above 2.
    macro_rules! inverse {
        ($name:ident, $half:ident, $n:literal, $inv_wc:path) => {
            #[target_feature(enable = "avx2")]
            #[inline]
            fn $name(buf: &mut [V; $n]) {
                const H: usize = $n / 2;
                let mut even = [_mm256_setzero_ps(); H];
                let mut odd = [_mm256_setzero_ps(); H];
                for i in 0..H {
                    even[i] = buf[2 * i];
                    odd[i] = buf[2 * i + 1];
                }
                for i in (1..H.saturating_sub(1)).rev() {
                    odd[i] = _mm256_sub_ps(odd[i], odd[i + 1]);
                }
                odd[0] = _mm256_mul_ps(
                    _mm256_sub_ps(odd[0], odd[1]),
                    _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2),
                );
                $half(&mut odd);
                for i in 0..H {
                    odd[i] = _mm256_mul_ps(odd[i], _mm256_set1_ps($inv_wc[i]));
                }
                $half(&mut even);
                let half = _mm256_set1_ps(0.5);
                for i in 0..H {
                    buf[i] = _mm256_mul_ps(_mm256_add_ps(even[i], odd[i]), half);
                    buf[$n - 1 - i] = _mm256_mul_ps(_mm256_sub_ps(even[i], odd[i]), half);
                }
            }
        };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn inverse2(buf: &mut [V; 2]) {
        let (s, d) = (buf[0], buf[1]);
        let half = _mm256_set1_ps(0.5);
        buf[0] = _mm256_mul_ps(_mm256_add_ps(s, d), half);
        buf[1] = _mm256_mul_ps(_mm256_sub_ps(s, d), half);
    }

    inverse!(inverse4, inverse2, 4, crate::dct::INV_WC4);
    inverse!(inverse8, inverse4, 8, crate::dct::INV_WC8);
    inverse!(inverse16, inverse8, 16, crate::dct::INV_WC16);
    inverse!(inverse32, inverse16, 32, crate::dct::INV_WC32);

    /// The scalar `inv_dct_square!`: the coefficients transposed and scaled by the number of values, the inverse transform of each
    /// column, then of each row.
    macro_rules! inverse_square {
        ($name:ident, $n:literal, $dct:ident) => {
            /// # Safety
            /// The CPU must have AVX2.
            #[target_feature(enable = "avx2")]
            pub(super) unsafe fn $name(coeff: DctInput<'_, $n, $n>, out: &mut [f32; $n * $n]) {
                const COUNT: f32 = ($n * $n) as f32;
                let count = _mm256_set1_ps(COUNT);
                for u0 in (0..$n).step_by(8) {
                    let mut col = [_mm256_setzero_ps(); $n];
                    for b0 in (0..$n).step_by(8) {
                        let mut rows = [_mm256_setzero_ps(); 8];
                        for (l, row) in rows.iter_mut().enumerate() {
                            // SAFETY: the row holds $n values and `b0 + 8` is at most $n.
                            *row = unsafe { _mm256_loadu_ps(coeff.row(u0 + l)[b0..b0 + 8].as_ptr()) };
                        }
                        transpose8(&mut rows);
                        for (k, row) in rows.iter().enumerate() {
                            col[b0 + k] = _mm256_mul_ps(*row, count);
                        }
                    }
                    $dct(&mut col);
                    for (v, value) in col.iter().enumerate() {
                        // SAFETY: the slice holds the eight floats written.
                        unsafe { _mm256_storeu_ps(out[v * $n + u0..v * $n + u0 + 8].as_mut_ptr(), *value) };
                    }
                }
                for v0 in (0..$n).step_by(8) {
                    let mut x = [_mm256_setzero_ps(); $n];
                    for b0 in (0..$n).step_by(8) {
                        let mut rows = [_mm256_setzero_ps(); 8];
                        for (l, row) in rows.iter_mut().enumerate() {
                            let start = (v0 + l) * $n + b0;
                            // SAFETY: the slice holds eight floats.
                            *row = unsafe { _mm256_loadu_ps(out[start..start + 8].as_ptr()) };
                        }
                        transpose8(&mut rows);
                        x[b0..b0 + 8].copy_from_slice(&rows);
                    }
                    $dct(&mut x);
                    for b0 in (0..$n).step_by(8) {
                        let mut rows = [_mm256_setzero_ps(); 8];
                        rows.copy_from_slice(&x[b0..b0 + 8]);
                        transpose8(&mut rows);
                        for (l, row) in rows.iter().enumerate() {
                            let start = (v0 + l) * $n + b0;
                            // SAFETY: the slice holds the eight floats written.
                            unsafe { _mm256_storeu_ps(out[start..start + 8].as_mut_ptr(), *row) };
                        }
                    }
                }
            }
        };
    }

    inverse_square!(inv_dct8x8, 8, inverse8);
    inverse_square!(inv_dct16x16, 16, inverse16);
    inverse_square!(inv_dct32x32, 32, inverse32);

    /// The scalar `dct8x8_scalar_input`: the transform of each row, then of each column of that, times 1/64, written transposed.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dct8x8(input: DctInput<'_, 8, 8>, output: &mut [f32; 64]) {
        let mut rows = [_mm256_setzero_ps(); 8];
        for (y, row) in rows.iter_mut().enumerate() {
            // SAFETY: the row holds eight floats.
            *row = unsafe { _mm256_loadu_ps(input.row(y).as_ptr()) };
        }
        transpose8(&mut rows);
        forward8(&mut rows);
        transpose8(&mut rows);
        forward8(&mut rows);
        transpose8(&mut rows);
        let scale = _mm256_set1_ps(1.0 / 64.0);
        for (x, row) in rows.iter().enumerate() {
            // SAFETY: the slice holds the eight floats written.
            unsafe { _mm256_storeu_ps(output[x * 8..x * 8 + 8].as_mut_ptr(), _mm256_mul_ps(*row, scale)) };
        }
    }

    /// The threshold of each of eight lanes starting at column `x0`: `high` from column `half` on.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn thresholds8(x0: usize, half: usize, low: V, high: V) -> V {
        let lane_x = _mm256_add_epi32(_mm256_set1_epi32(x0 as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        let upper = _mm256_castsi256_ps(_mm256_cmpgt_epi32(lane_x, _mm256_set1_epi32(half as i32 - 1)));
        _mm256_blendv_ps(low, high, upper)
    }

    /// For eight scaled coefficients: the quantized levels (as floats) and the levels the decoder reads back from them.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn quantize8<const BIASED: bool>(a: V, threshold: V, one: f32, numerator: f32) -> (V, V) {
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        let zero = _mm256_setzero_ps();
        let passes = _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_and_ps(a, abs_mask), threshold);
        // Rounding half away from zero: the truncated value, and one more away from zero when the rest is at least a half
        // (the rest of a float and its truncation is exact).
        let truncated = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a);
        let rest = _mm256_sub_ps(a, truncated);
        let step_up = _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_and_ps(rest, abs_mask), _mm256_set1_ps(0.5));
        let away = _mm256_or_ps(_mm256_set1_ps(1.0), _mm256_and_ps(a, sign_mask));
        let rounded = _mm256_blendv_ps(truncated, _mm256_add_ps(truncated, away), step_up);
        let q = _mm256_and_ps(rounded, passes);
        if !BIASED {
            return (q, q);
        }
        let abs_q = _mm256_and_ps(q, abs_mask);
        let small = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_q, _mm256_set1_ps(1.125));
        let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(q, zero);
        let small_value = _mm256_andnot_ps(is_zero, _mm256_or_ps(_mm256_set1_ps(one), _mm256_and_ps(q, sign_mask)));
        // The scalar code reads `numerator / |q|` from a table of correctly rounded quotients for small levels; the division gives
        // the same bits, and a gather is slow.
        let large = _mm256_sub_ps(q, _mm256_div_ps(_mm256_set1_ps(numerator), q));
        (q, _mm256_blendv_ps(large, small_value, small))
    }

    /// # Safety
    /// The CPU must have AVX2, and `width` must be a multiple of 8.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn sse_and_rate<const BIASED: bool, const SAVE_LEVELS: bool>(
        coeff: &[f32],
        inv_matrix: &[f32],
        q_scaled: f32,
        bias: DequantBias,
        width: usize,
        height: usize,
        half: usize,
        cx: usize,
        cy: usize,
        rate_log2_lut: &RateLog2Lut,
        thr: &[f32; 4],
        scan_pos: &[u32],
        levels: &mut [i32],
    ) -> (f32, usize, f32, u32) {
        assert!(!SAVE_LEVELS || levels.len() >= width * height);
        let mut sse = 0.0f32;
        let mut nzeros = 0usize;
        let mut mag_bits = 0.0f32;
        let mut max_scan = 0u32;
        let zero = _mm256_setzero_ps();
        let rows = coeff
            .chunks_exact(width)
            .zip(inv_matrix.chunks_exact(width))
            .take(height);
        for (y, (coeff_row, inv_row)) in rows.enumerate() {
            let yfix = if y >= height / 2 { 2 } else { 0 };
            let low = _mm256_set1_ps(thr[yfix]);
            let high = _mm256_set1_ps(thr[yfix + 1]);
            for x0 in (0..width).step_by(8) {
                let skip_bits = if y < cy && x0 < cx {
                    (1u32 << (cx - x0).min(8)) - 1
                } else {
                    0
                };
                let valid = 0xffu32 & !skip_bits;
                // SAFETY: both slices hold the eight values at `x0` (their length is `width`, a multiple of 8).
                let (c, inv) = unsafe {
                    (
                        _mm256_loadu_ps(coeff_row[x0..x0 + 8].as_ptr()),
                        _mm256_loadu_ps(inv_row[x0..x0 + 8].as_ptr()),
                    )
                };
                let a = _mm256_mul_ps(_mm256_mul_ps(inv, _mm256_set1_ps(q_scaled)), c);
                let threshold = thresholds8(x0, half, low, high);
                let (q, level) = quantize8::<BIASED>(a, threshold, bias.one, bias.numerator);
                let d = _mm256_sub_ps(a, level);
                // A value that is not scored adds +0.0, which leaves the sum as it was (the sum is never -0.0).
                let scored = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
                    _mm256_and_si256(
                        _mm256_set1_epi32(valid as i32),
                        _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
                    ),
                    _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
                ));
                let squares = _mm256_and_ps(_mm256_mul_ps(d, d), scored);
                let mut square = [0.0f32; 8];
                let mut levels_f = [0.0f32; 8];
                // SAFETY: the arrays hold eight floats.
                unsafe {
                    _mm256_storeu_ps(square.as_mut_ptr(), squares);
                    _mm256_storeu_ps(levels_f.as_mut_ptr(), q);
                }
                let nonzero = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_OQ>(q, zero)) as u32) & valid;
                if SAVE_LEVELS {
                    let integers = _mm256_cvttps_epi32(q);
                    // `as i32` saturates where the instruction answers the lowest number.
                    let too_big = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(q, _mm256_set1_ps(2_147_483_648.0)));
                    let integers = _mm256_blendv_epi8(integers, _mm256_set1_epi32(i32::MAX), too_big);
                    let row = &mut levels[y * width + x0..y * width + x0 + 8];
                    // SAFETY: `row` holds eight integers.
                    unsafe { _mm256_storeu_si256(row.as_mut_ptr().cast(), integers) };
                    if skip_bits != 0 {
                        row[..(cx - x0).min(8)].fill(0);
                    }
                }
                for value in square {
                    sse += value;
                }
                nzeros += nonzero.count_ones() as usize;
                if !SAVE_LEVELS {
                    let mut bits = nonzero;
                    while bits != 0 {
                        let l = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        mag_bits += rate_log2_with_lut(rate_log2_lut, levels_f[l].abs());
                        max_scan = max_scan.max(scan_pos[y * width + x0 + l]);
                    }
                }
            }
        }
        (sse, nzeros, mag_bits, max_scan)
    }

    /// # Safety
    /// The CPU must have AVX2, and `width` must be a multiple of 8.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn recon_quantize<const BIASED: bool, const COMPUTE_RATE: bool>(
        coeff: &[f32],
        inv: &[f32],
        matrix: &[f32],
        quant_scale: f32,
        bias: DequantBias,
        thresholds: &[f32; 4],
        width: usize,
        height: usize,
        half: usize,
        cx: usize,
        cy: usize,
        coeff_error: &mut [f32],
        rate_log2_lut: &RateLog2Lut,
        scan_pos: &[u32],
    ) -> f32 {
        let n = width.checked_mul(height).expect("coefficient size overflow");
        assert!(coeff.len() >= n && inv.len() >= n && matrix.len() >= n && coeff_error.len() >= n);
        let inv_scale = 1.0 / quant_scale;
        let (mut nonzero, mut magnitude_bits) = (0usize, 0.0f32);
        let mut max_scan = 0u32;
        let zero = _mm256_setzero_ps();
        let rows = coeff
            .chunks_exact(width)
            .zip(inv.chunks_exact(width))
            .zip(matrix.chunks_exact(width))
            .zip(coeff_error.chunks_exact_mut(width))
            .take(height);
        for (y, (((coeff_row, inv_row), matrix_row), error_row)) in rows.enumerate() {
            let yfix = if y >= height / 2 { 2 } else { 0 };
            let low = _mm256_set1_ps(thresholds[yfix]);
            let high = _mm256_set1_ps(thresholds[yfix + 1]);
            for x0 in (0..width).step_by(8) {
                let skipped = if y < cy && x0 < cx { (cx - x0).min(8) } else { 0 };
                // SAFETY: each row slice holds the eight values at `x0` (the width is a multiple of 8).
                let (c, i, m) = unsafe {
                    (
                        _mm256_loadu_ps(coeff_row[x0..x0 + 8].as_ptr()),
                        _mm256_loadu_ps(inv_row[x0..x0 + 8].as_ptr()),
                        _mm256_loadu_ps(matrix_row[x0..x0 + 8].as_ptr()),
                    )
                };
                let scaled = _mm256_mul_ps(_mm256_mul_ps(i, _mm256_set1_ps(quant_scale)), c);
                let threshold = thresholds8(x0, half, low, high);
                let (q, level) = quantize8::<BIASED>(scaled, threshold, bias.one, bias.numerator);
                let to_coefficient = _mm256_mul_ps(m, _mm256_set1_ps(inv_scale));
                let error = _mm256_mul_ps(_mm256_sub_ps(scaled, level), to_coefficient);
                let out = &mut error_row[x0..x0 + 8];
                // SAFETY: `out` holds eight floats.
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), error) };
                out[..skipped].fill(0.0);
                if COMPUTE_RATE {
                    let scored = 0xffu32 & !((1u32 << skipped) - 1);
                    let mut bits = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_OQ>(q, zero)) as u32) & scored;
                    let mut levels = [0.0f32; 8];
                    // SAFETY: the array holds eight floats.
                    unsafe { _mm256_storeu_ps(levels.as_mut_ptr(), q) };
                    nonzero += bits.count_ones() as usize;
                    while bits != 0 {
                        let l = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        magnitude_bits += rate_log2_with_lut(rate_log2_lut, levels[l].abs());
                        max_scan = max_scan.max(scan_pos[y * width + x0 + l]);
                    }
                }
            }
        }
        if !COMPUTE_RATE {
            return 0.0;
        }
        nonzero as f32 * crate::inflated_cost::R_NZ_BASE
            + crate::inflated_cost::R_MAG * magnitude_bits
            + crate::inflated_cost::R_HEADER * rate_log2_with_lut(rate_log2_lut, nonzero as f32)
            + crate::inflated_cost::R_ZERO * crate::inflated_cost::visited_zeros(nonzero, max_scan, cx, cy)
    }
}

/// The kernels by name, for `tests/recktek.rs`: each pair runs the scalar code, or the vector code whatever the switch says.
pub(crate) mod check {
    use super::{DctInput, DequantBias, dct, inflated_cost};

    pub(crate) fn dct16x16(vector: bool, input: &[f32; 256], output: &mut [f32; 256]) {
        let input = DctInput::from_flat(input);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() {
            // SAFETY: `available` is true only when the CPU has AVX2.
            return unsafe { super::x86::dct16x16(input, output) };
        }
        let _ = vector;
        dct::dct16x16_scalar_input(input, output);
    }

    pub(crate) fn dct32x32(vector: bool, input: &[f32; 1024], output: &mut [f32; 1024]) {
        let input = DctInput::from_flat(input);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() {
            // SAFETY: `available` is true only when the CPU has AVX2.
            return unsafe { super::x86::dct32x32(input, output) };
        }
        let _ = vector;
        dct::dct32x32_scalar_input(input, output);
    }

    /// The 8 x 8 forward transform, and the inverse transforms of the three square sizes, scalar or AVX2.
    pub(crate) fn dct8x8(vector: bool, input: &[f32; 64], output: &mut [f32; 64]) {
        let input = DctInput::from_flat(input);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() {
            // SAFETY: `available` is true only when the CPU has AVX2.
            return unsafe { super::x86::dct8x8(input, output) };
        }
        let _ = vector;
        dct::dct8x8_scalar_input(input, output);
    }

    pub(crate) fn inv_dct8x8(vector: bool, input: &[f32; 64], output: &mut [f32; 64]) {
        let input = DctInput::from_flat(input);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() {
            // SAFETY: `available` is true only when the CPU has AVX2.
            return unsafe { super::x86::inv_dct8x8(input, output) };
        }
        let _ = vector;
        dct::inv_dct8x8(input, output);
    }

    pub(crate) fn inv_dct16x16(vector: bool, input: &[f32; 256], output: &mut [f32; 256]) {
        let input = DctInput::from_flat(input);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() {
            // SAFETY: `available` is true only when the CPU has AVX2.
            return unsafe { super::x86::inv_dct16x16(input, output) };
        }
        let _ = vector;
        dct::inv_dct16x16(input, output);
    }

    pub(crate) fn inv_dct32x32(vector: bool, input: &[f32; 1024], output: &mut [f32; 1024]) {
        let input = DctInput::from_flat(input);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() {
            // SAFETY: `available` is true only when the CPU has AVX2.
            return unsafe { super::x86::inv_dct32x32(input, output) };
        }
        let _ = vector;
        dct::inv_dct32x32(input, output);
    }

    /// The reconstruction quantizer with the default bias of `channel`: the error of each coefficient goes to `coeff_error`, and the
    /// answer is the price of the levels when `rate` is set.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recon_quantize(
        vector: bool,
        rate: bool,
        coeff: &[f32],
        inv: &[f32],
        matrix: &[f32],
        quant_scale: f32,
        channel: usize,
        shape: [usize; 4],
        thresholds: &[f32; 4],
        coeff_error: &mut [f32],
        scan_pos: &[u32],
    ) -> f32 {
        let [width, height, cx, cy] = shape;
        let bias = DequantBias::DEFAULT[channel];
        let lut = inflated_cost::rate_log2_lut();
        let half = width / 2;
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() && width.is_multiple_of(8) {
            // SAFETY: `available` is true only when the CPU has AVX2, and the width is a multiple of 8.
            return unsafe {
                if rate {
                    super::x86::recon_quantize::<true, true>(
                        coeff,
                        inv,
                        matrix,
                        quant_scale,
                        bias,
                        thresholds,
                        width,
                        height,
                        half,
                        cx,
                        cy,
                        coeff_error,
                        lut,
                        scan_pos,
                    )
                } else {
                    super::x86::recon_quantize::<true, false>(
                        coeff,
                        inv,
                        matrix,
                        quant_scale,
                        bias,
                        thresholds,
                        width,
                        height,
                        half,
                        cx,
                        cy,
                        coeff_error,
                        lut,
                        scan_pos,
                    )
                }
            };
        }
        let _ = vector;
        if rate {
            inflated_cost::recon_quantize_scalar::<true, true>(
                coeff,
                inv,
                matrix,
                quant_scale,
                bias,
                thresholds,
                width,
                height,
                half,
                cx,
                cy,
                coeff_error,
                lut,
                scan_pos,
            )
        } else {
            inflated_cost::recon_quantize_scalar::<true, false>(
                coeff,
                inv,
                matrix,
                quant_scale,
                bias,
                thresholds,
                width,
                height,
                half,
                cx,
                cy,
                coeff_error,
                lut,
                scan_pos,
            )
        }
    }

    /// The fused scoring kernel with the default bias of `channel`; `levels` is filled when it is not empty.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sse_and_rate(
        vector: bool,
        coeff: &[f32],
        inv_matrix: &[f32],
        q_scaled: f32,
        channel: usize,
        shape: [usize; 4],
        thr: &[f32; 4],
        scan_pos: &[u32],
        levels: &mut [i32],
    ) -> (f32, usize, f32, u32) {
        let [width, height, cx, cy] = shape;
        let bias = DequantBias::DEFAULT[channel];
        let lut = inflated_cost::rate_log2_lut();
        let half = width / 2;
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        if vector && super::available() && width.is_multiple_of(8) {
            // SAFETY: `available` is true only when the CPU has AVX2, and the width is a multiple of 8.
            return unsafe {
                if levels.is_empty() {
                    super::x86::sse_and_rate::<true, false>(
                        coeff, inv_matrix, q_scaled, bias, width, height, half, cx, cy, lut, thr, scan_pos, levels,
                    )
                } else {
                    super::x86::sse_and_rate::<true, true>(
                        coeff, inv_matrix, q_scaled, bias, width, height, half, cx, cy, lut, thr, scan_pos, levels,
                    )
                }
            };
        }
        let _ = vector;
        if levels.is_empty() {
            inflated_cost::sse_and_rate_scalar_impl::<true, false>(
                coeff, inv_matrix, q_scaled, bias, width, height, half, cx, cy, lut, thr, scan_pos, levels,
            )
        } else {
            inflated_cost::sse_and_rate_scalar_impl::<true, true>(
                coeff, inv_matrix, q_scaled, bias, width, height, half, cx, cy, lut, thr, scan_pos, levels,
            )
        }
    }
}
