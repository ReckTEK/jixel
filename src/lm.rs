//! The floating-point functions whose last bit differs between platform maths libraries, through the `libm` crate, so every target
//! gives the same bits. (Methods used only by tests are compiled only for tests.)
#[allow(dead_code)]
pub(crate) trait Lm: Sized {
    fn powf_lm(self, e: Self) -> Self;
    fn exp_lm(self) -> Self;
    fn exp2_lm(self) -> Self;
    fn ln_lm(self) -> Self;
    #[cfg(test)]
    fn ln_1p_lm(self) -> Self;
    fn log2_lm(self) -> Self;
    fn sin_lm(self) -> Self;
    fn cos_lm(self) -> Self;
    #[cfg(test)]
    fn tanh_lm(self) -> Self;
    fn atan_lm(self) -> Self;
    fn atan2_lm(self, o: Self) -> Self;
    fn cbrt_lm(self) -> Self;
    fn hypot_lm(self, o: Self) -> Self;
}
impl Lm for f32 {
    fn powf_lm(self, e: f32) -> f32 {
        libm::powf(self, e)
    }
    fn exp_lm(self) -> f32 {
        libm::expf(self)
    }
    fn exp2_lm(self) -> f32 {
        libm::exp2f(self)
    }
    fn ln_lm(self) -> f32 {
        libm::logf(self)
    }
    #[cfg(test)]
    fn ln_1p_lm(self) -> f32 {
        libm::log1pf(self)
    }
    fn log2_lm(self) -> f32 {
        libm::log2f(self)
    }
    fn sin_lm(self) -> f32 {
        libm::sinf(self)
    }
    fn cos_lm(self) -> f32 {
        libm::cosf(self)
    }
    #[cfg(test)]
    fn tanh_lm(self) -> f32 {
        libm::tanhf(self)
    }
    fn atan_lm(self) -> f32 {
        libm::atanf(self)
    }
    fn atan2_lm(self, o: f32) -> f32 {
        libm::atan2f(self, o)
    }
    fn cbrt_lm(self) -> f32 {
        libm::cbrtf(self)
    }
    fn hypot_lm(self, o: f32) -> f32 {
        libm::hypotf(self, o)
    }
}
impl Lm for f64 {
    fn powf_lm(self, e: f64) -> f64 {
        libm::pow(self, e)
    }
    fn exp_lm(self) -> f64 {
        libm::exp(self)
    }
    fn exp2_lm(self) -> f64 {
        libm::exp2(self)
    }
    fn ln_lm(self) -> f64 {
        libm::log(self)
    }
    #[cfg(test)]
    fn ln_1p_lm(self) -> f64 {
        libm::log1p(self)
    }
    fn log2_lm(self) -> f64 {
        libm::log2(self)
    }
    fn sin_lm(self) -> f64 {
        libm::sin(self)
    }
    fn cos_lm(self) -> f64 {
        libm::cos(self)
    }
    #[cfg(test)]
    fn tanh_lm(self) -> f64 {
        libm::tanh(self)
    }
    fn atan_lm(self) -> f64 {
        libm::atan(self)
    }
    fn atan2_lm(self, o: f64) -> f64 {
        libm::atan2(self, o)
    }
    fn cbrt_lm(self) -> f64 {
        libm::cbrt(self)
    }
    fn hypot_lm(self, o: f64) -> f64 {
        libm::hypot(self, o)
    }
}
