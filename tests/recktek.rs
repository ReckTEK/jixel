//! Tests of what the ReckTEK fork changes: threads are lent by the host and never started, the bytes do not depend on them, the
//! maths of the quality curve is the `libm` crate's, and bad quality or option combinations are errors rather than panics.

use jixel::{EncodeConfig, EncodeError, Parallel, SharedParallel, Speed, distance_from_quality};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A host that runs the lent jobs on `0` threads of its own, for the length of each call.
struct Host(usize);

impl Parallel for Host {
    fn run(&self, count: usize, job: &(dyn Fn(usize) + Sync)) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..self.0.min(count).max(1) {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::SeqCst);
                        if index >= count {
                            break;
                        }
                        job(index);
                    }
                });
            }
        });
    }
}

/// A picture with smooth parts, edges and fine noise, so that most coding tools are used.
fn picture(width: usize, height: usize, channels: usize) -> Vec<u8> {
    let mut state = 0x2468_ACE1u32;
    let mut out = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let base = if (x / 24 + y / 24) % 2 == 0 {
                    (x * 2 + y + c * 50) % 256
                } else {
                    40 + c * 60
                };
                out.push((base + (state >> 29) as usize).min(255) as u8);
            }
        }
    }
    out
}

fn config(speed: Speed, threads: usize) -> EncodeConfig {
    let mut config = EncodeConfig::default().with_quality(80.0);
    config.speed = speed;
    if threads > 1 {
        config.num_threads = 16;
        config.parallel = Some(SharedParallel(Arc::new(Host(threads))));
    }
    config
}

#[test]
fn lent_threads_give_the_same_bytes_as_none() {
    let rgb = picture(300, 200, 3);
    let rgba = picture(130, 90, 4);
    for speed in [Speed::Fastest, Speed::Fast, Speed::Medium] {
        let alone = jixel::encode_image(&rgb, 300, 200, &config(speed, 1)).unwrap();
        let alone_alpha = jixel::encode_image_with_alpha(&rgba, 130, 90, &config(speed, 1)).unwrap();
        for threads in [2usize, 7, 16] {
            assert_eq!(
                jixel::encode_image(&rgb, 300, 200, &config(speed, threads)).unwrap(),
                alone,
                "{speed:?} on {threads} lent threads"
            );
            assert_eq!(
                jixel::encode_image_with_alpha(&rgba, 130, 90, &config(speed, threads)).unwrap(),
                alone_alpha,
                "{speed:?} with alpha on {threads} lent threads"
            );
        }
    }
}

#[test]
fn asking_for_many_lanes_without_a_host_runs_them_in_order() {
    let rgb = picture(200, 150, 3);
    let mut many = EncodeConfig::default().with_quality(70.0);
    many.num_threads = 16;
    let one = EncodeConfig::default().with_quality(70.0);
    assert_eq!(
        jixel::encode_image(&rgb, 200, 150, &many).unwrap(),
        jixel::encode_image(&rgb, 200, 150, &one).unwrap()
    );
    assert_eq!(
        one.num_threads, 1,
        "the default is one lane: nothing asks the machine for its cores"
    );
}

#[test]
fn a_nan_quality_is_an_error_not_a_panic() {
    let rgb = picture(16, 16, 3);
    assert!(distance_from_quality(f32::NAN).is_nan());
    let config = EncodeConfig::default().with_quality(f32::NAN);
    assert!(matches!(
        jixel::encode_image(&rgb, 16, 16, &config),
        Err(EncodeError::InvalidDistance(_))
    ));
}

#[test]
fn the_quality_curve_is_the_libm_crate() {
    // the three curved parts of the mapping, computed here from `libm` directly
    for quality in [
        0.0f32, 1.0, 12.5, 29.0, 30.0, 45.0, 75.0, 89.5, 90.0, 93.0, 98.0, 99.0, 99.5, 100.0,
    ] {
        let q = quality.clamp(0.0, 100.0);
        let expected = if q >= 99.0 {
            0.05 * libm::powf(2.0, 100.0 - q)
        } else if q >= 90.0 {
            libm::powf(10.0, (99.0 - q) / 9.0 - 1.0)
        } else if q >= 30.0 {
            0.1 + (100.0 - q) * 0.09
        } else {
            6.24 + libm::powf(2.5, (30.0 - q) / 5.0) / 6.25
        }
        .min(25.0);
        assert_eq!(
            distance_from_quality(quality).to_bits(),
            expected.to_bits(),
            "quality {quality}"
        );
    }
}

#[test]
fn lossless_with_upsampling_is_not_a_panic() {
    let mut config = EncodeConfig::default().with_lossless(true);
    config.upsampling = true;
    // flat pictures are found to be upscaled copies of a smaller one: grey, grey with alpha and colour, one row high and wider
    let flat_grey = vec![85u8; 37];
    let flat_grey_alpha = vec![85u8; 37 * 2];
    let flat_rgb = vec![85u8; 21 * 3];
    let tall_grey = vec![85u8; 8 * 19];
    jixel::encode_image_gray(&flat_grey, 37, 1, &config).unwrap();
    jixel::encode_image_gray_alpha(&flat_grey_alpha, 37, 1, &config).unwrap();
    jixel::encode_image(&flat_rgb, 21, 1, &config).unwrap();
    jixel::encode_image_gray(&tall_grey, 8, 19, &config).unwrap();
}
