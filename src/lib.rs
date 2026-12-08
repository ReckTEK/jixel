/*
 * // Copyright (c) Radzivon Bartoshyk 5/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::inconsistent_digit_grouping,
    clippy::approx_constant
)]
#![deny(unreachable_pub)]
mod lm;
mod ac_context;
mod ac_strategy;
mod adaptive_quant;
mod afv;
mod alpha_fringe;
mod alpha_patches;
mod arbiter;
mod bilevel_lossy;
mod bit_writer;
mod cell_layer;
mod clip_continuation;
mod cmyk;
mod coder_scratch;
mod coding;
#[cfg(feature = "extraslow")]
mod coef_polish;
mod coeff_order;
mod color;
mod color_correlation;
mod color_encoding;
mod crop_frames;
#[cfg(feature = "extraslow")]
mod cvvdp_arbiter;
mod dc_group_data;
mod dc_ops;
mod dc_tree;
mod dct;
#[cfg(feature = "extraslow")]
mod dct128;
mod effort;
mod encode_image;
mod encoding_context;
mod entropy;
mod epf_filter;
mod epf_proxy;
mod fast_divide;
mod fast_loseless;
mod few_level;
mod frame;
mod function_fields;
mod function_fields_deep;
mod gaborish;
mod gain_map;
mod group;
mod haar;
mod icc_codec;
mod icc_match;
mod image;
mod inflated_cost;
mod ink_layer;
mod invisible;
mod iso_gain_map;
mod jpeg;
mod lattice_patches;
mod lossless;
mod lossy_modular;
mod lz77_ac;
mod lz_match;
mod ma_tree;
mod mix_palette;
mod modular;
mod mosaic_seam;
mod noise;
mod orientation;
mod palette_base;
mod patches;
mod path_order;
mod quant_weights;
mod region_frames;
mod shared_sort;
mod simd;
#[cfg(feature = "splines")]
mod splines;
mod squeeze;
#[cfg(feature = "extraslow")]
mod ssimulacra2;
mod static_entropy_codes;
mod thread_pool;
mod upsampling;
mod util;
mod vector;
mod vector_layers;
mod weighted_predictor;
mod xyb;
mod yellow_opsin;

pub use cmyk::{InkConvention, encode_image_cmyk, encode_image_cmyk_16bit};
pub use coding::CodingTransform;
pub use color_encoding::{
    ColorEncoding, ColorSpace, Primaries, RenderingIntent, TransferFunction, WhitePoint,
};
pub use encode_image::{
    Arbiter, DecodingSpeed, EncodeConfig, GroupOrder, LossyModular, Speed, distance_from_quality,
    encode_image, encode_image_10bit, encode_image_12bit, encode_image_16bit, encode_image_f16,
    encode_image_f32, encode_image_gray, encode_image_gray_10bit, encode_image_gray_12bit,
    encode_image_gray_16bit, encode_image_gray_alpha, encode_image_gray_alpha_10bit,
    encode_image_gray_alpha_12bit, encode_image_gray_alpha_16bit, encode_image_gray_f16,
    encode_image_gray_f32, encode_image_with_alpha, encode_image_with_alpha_10bit,
    encode_image_with_alpha_12bit, encode_image_with_alpha_16bit, encode_image_with_alpha_f16,
    encode_image_with_alpha_f32,
};
pub use fast_loseless::{FlMeta, encode_fast_lossless, encode_fast_lossless_u16};
pub use gain_map::{GainMap, GainMapPixels};
pub use iso_gain_map::{GainMapFloats, IsoGainMap};
pub use jpeg::{
    BrotliCompression, JpegTranscodeConfig, encode_jpeg_lossless, encode_jpeg_lossless_with_config,
};
pub use noise::Grain;
pub use orientation::Orientation;
pub use thread_pool::{Parallel, SharedParallel};
pub use util::EncodeError;

/// Hooks for the tests of the ReckTEK fork (`tests/recktek.rs`): they switch the AVX2 kernels off and on, and run a kernel on the
/// scalar code or on the AVX2 code with the same input. Not part of the API.
#[doc(hidden)]
pub mod recktek_kernels {
    /// Turns the AVX2 kernels off or on for the whole process; the bytes of a file are the same either way.
    pub fn set_vector_kernels(enabled: bool) {
        crate::vector::set_enabled(enabled);
    }

    /// Whether this CPU can run the AVX2 kernels (when it cannot, the pairs below run the scalar code twice).
    pub fn vector_kernels_available() -> bool {
        crate::vector::available()
    }

    /// The 16 x 16 forward transform, scalar or AVX2.
    pub fn dct16x16(vector: bool, input: &[f32; 256], output: &mut [f32; 256]) {
        crate::vector::check::dct16x16(vector, input, output);
    }

    /// The 32 x 32 forward transform, scalar or AVX2.
    pub fn dct32x32(vector: bool, input: &[f32; 1024], output: &mut [f32; 1024]) {
        crate::vector::check::dct32x32(vector, input, output);
    }

    /// The 8 x 8 forward transform, scalar or AVX2.
    pub fn dct8x8(vector: bool, input: &[f32; 64], output: &mut [f32; 64]) {
        crate::vector::check::dct8x8(vector, input, output);
    }

    /// The inverse transforms of the three square sizes, scalar or AVX2.
    pub fn inv_dct8x8(vector: bool, input: &[f32; 64], output: &mut [f32; 64]) {
        crate::vector::check::inv_dct8x8(vector, input, output);
    }

    /// See [`inv_dct8x8`].
    pub fn inv_dct16x16(vector: bool, input: &[f32; 256], output: &mut [f32; 256]) {
        crate::vector::check::inv_dct16x16(vector, input, output);
    }

    /// See [`inv_dct8x8`].
    pub fn inv_dct32x32(vector: bool, input: &[f32; 1024], output: &mut [f32; 1024]) {
        crate::vector::check::inv_dct32x32(vector, input, output);
    }

    /// The reconstruction quantizer: the error of each coefficient into `coeff_error`, and the price of the levels when `rate` is set
    /// (0 when not). `shape` is as for [`sse_and_rate`].
    #[allow(clippy::too_many_arguments)]
    pub fn recon_quantize(
        vector: bool,
        rate: bool,
        coeff: &[f32],
        inverse: &[f32],
        matrix: &[f32],
        quant_scale: f32,
        channel: usize,
        shape: [usize; 4],
        thresholds: &[f32; 4],
        coeff_error: &mut [f32],
        scan_pos: &[u32],
    ) -> f32 {
        crate::vector::check::recon_quantize(
            vector, rate, coeff, inverse, matrix, quant_scale, channel, shape, thresholds, coeff_error, scan_pos,
        )
    }

    /// The coefficient scoring kernel: `(sum of squares, non-zero count, level bits, last scan position)`. `shape` is width, height,
    /// and the size of the block that is not scored (`cx`, `cy`); `levels` is filled when it is not empty.
    #[allow(clippy::too_many_arguments)]
    pub fn sse_and_rate(
        vector: bool,
        coeff: &[f32],
        inv_matrix: &[f32],
        q_scaled: f32,
        channel: usize,
        shape: [usize; 4],
        thresholds: &[f32; 4],
        scan_pos: &[u32],
        levels: &mut [i32],
    ) -> (f32, usize, f32, u32) {
        crate::vector::check::sse_and_rate(vector, coeff, inv_matrix, q_scaled, channel, shape, thresholds, scan_pos, levels)
    }
}
