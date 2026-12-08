//! Contiguous `f32` rows with a single scale per source row (scalar-only in ReckTEK fork).

pub(crate) type AddScaledFn = fn(&mut [f32], &[f32], f32);

/// Always returns the scalar row kernel with separate multiply and add rounding.
pub(crate) fn selected_add_scaled_fn() -> AddScaledFn {
    add_scaled_scalar
}

#[inline]
pub(crate) fn add_scaled_scalar(dst: &mut [f32], src: &[f32], scale: f32) {
    let src = &src[..dst.len()];
    for (out, &value) in dst.iter_mut().zip(src) {
        *out += scale * value;
    }
}
