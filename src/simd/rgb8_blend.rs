//! Coverage compositing in interleaved RGB8 (scalar-only in ReckTEK fork).

/// Blend the layer over the destination with one coverage byte per pixel.
pub(crate) fn blend_in_place(dst: &mut [[u8; 3]], layer: &[[u8; 3]], coverage: &[u8]) {
    blend(dst, layer, coverage, None);
}

/// Blend the layer over a uniform gray background.
#[cfg(feature = "extraslow")]
pub(crate) fn blend_over_gray(dst: &mut [[u8; 3]], layer: &[[u8; 3]], coverage: &[u8], gray: u8) {
    blend(dst, layer, coverage, Some(gray));
}

fn blend(dst: &mut [[u8; 3]], layer: &[[u8; 3]], coverage: &[u8], background: Option<u8>) {
    assert_eq!(dst.len(), layer.len());
    assert_eq!(dst.len(), coverage.len());
    for ((dst, &layer), &alpha) in dst.iter_mut().zip(layer).zip(coverage) {
        let base = match background {
            None => *dst,
            Some(gray) => [gray; 3],
        };
        let a = u16::from(alpha);
        for ((dst, b), l) in dst.iter_mut().zip(base).zip(layer) {
            *dst = ((u16::from(b) * (255 - a) + u16::from(l) * a + 127) / 255) as u8;
        }
    }
}
