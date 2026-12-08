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

// The AVX2 kernels (src/vector.rs) give the bits of the scalar code. On a CPU without AVX2 both sides of these tests run the scalar code.

use jixel::recktek_kernels;
use std::sync::Mutex;

/// The switch of the vector path is for the whole process, so the tests that flip it take turns.
static SWITCH: Mutex<()> = Mutex::new(());

fn random(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32
}

fn same_bits(a: &[f32], b: &[f32], what: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what}: value {i} is {x:e} ({:08x}) on AVX2 and {y:e} ({:08x}) scalar",
            x.to_bits(),
            y.to_bits()
        );
    }
}

/// Inputs of every size of number: zeros of both signs, ones, tiny, huge, and noise.
fn transform_input(len: usize, kind: usize, state: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|i| match kind {
            0 => 0.0,
            1 => {
                if i % 2 == 0 {
                    0.0
                } else {
                    -0.0
                }
            }
            2 => 1.0,
            3 => (random(state) - 0.5) * 2.0,
            4 => (random(state) - 0.5) * 255.0,
            5 => (random(state) - 0.5) * 1e-30,
            6 => (random(state) - 0.5) * 1e38,
            7 => (i as f32 - len as f32 / 2.0) * 0.5,
            _ => {
                if i % 7 == 0 {
                    (random(state) - 0.5) * 1e4
                } else {
                    (random(state) - 0.5) * 3.0
                }
            }
        })
        .collect()
}

#[test]
fn the_avx2_transforms_give_the_scalar_bits() {
    let mut state = 0x7261_6e64u64;
    for kind in 0..9 {
        for _ in 0..40 {
            let input: [f32; 256] = transform_input(256, kind, &mut state).try_into().unwrap();
            let (mut vector, mut scalar) = ([0.0f32; 256], [0.0f32; 256]);
            recktek_kernels::dct16x16(true, &input, &mut vector);
            recktek_kernels::dct16x16(false, &input, &mut scalar);
            same_bits(&vector, &scalar, &format!("16 x 16, input kind {kind}"));

            let input: [f32; 1024] = transform_input(1024, kind, &mut state).try_into().unwrap();
            let (mut vector, mut scalar) = ([0.0f32; 1024], [0.0f32; 1024]);
            recktek_kernels::dct32x32(true, &input, &mut vector);
            recktek_kernels::dct32x32(false, &input, &mut scalar);
            same_bits(&vector, &scalar, &format!("32 x 32, input kind {kind}"));
            let inverse: [f32; 1024] = transform_input(1024, kind, &mut state).try_into().unwrap();
            recktek_kernels::inv_dct32x32(true, &inverse, &mut vector);
            recktek_kernels::inv_dct32x32(false, &inverse, &mut scalar);
            same_bits(&vector, &scalar, &format!("inverse 32 x 32, input kind {kind}"));

            let inverse: [f32; 256] = transform_input(256, kind, &mut state).try_into().unwrap();
            let (mut vector, mut scalar) = ([0.0f32; 256], [0.0f32; 256]);
            recktek_kernels::inv_dct16x16(true, &inverse, &mut vector);
            recktek_kernels::inv_dct16x16(false, &inverse, &mut scalar);
            same_bits(&vector, &scalar, &format!("inverse 16 x 16, input kind {kind}"));

            let input: [f32; 64] = transform_input(64, kind, &mut state).try_into().unwrap();
            let (mut vector, mut scalar) = ([0.0f32; 64], [0.0f32; 64]);
            recktek_kernels::dct8x8(true, &input, &mut vector);
            recktek_kernels::dct8x8(false, &input, &mut scalar);
            same_bits(&vector, &scalar, &format!("8 x 8, input kind {kind}"));
            recktek_kernels::inv_dct8x8(true, &input, &mut vector);
            recktek_kernels::inv_dct8x8(false, &input, &mut scalar);
            same_bits(&vector, &scalar, &format!("inverse 8 x 8, input kind {kind}"));
        }
    }
}

#[test]
fn the_avx2_reconstruction_quantizer_gives_the_scalar_bits() {
    let mut state = 0x7265_636fu64;
    for (width, height, cx, cy) in [
        (8usize, 8usize, 1usize, 1usize),
        (16, 8, 2, 1),
        (16, 16, 2, 2),
        (32, 16, 4, 2),
        (32, 32, 4, 4),
        (64, 64, 8, 8),
    ] {
        let size = width * height;
        let scan: Vec<u32> = (0..size)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761) % 4096)
            .collect();
        for case in 0..40 {
            let scale = [0.2f32, 3.0, 200.0, 9000.0, 4.0e9][case % 5];
            let inverse: Vec<f32> = (0..size).map(|_| 0.001 + random(&mut state) * 0.5).collect();
            let matrix: Vec<f32> = (0..size).map(|_| 0.5 + random(&mut state) * 30.0).collect();
            let mut coeff: Vec<f32> = (0..size).map(|_| (random(&mut state) - 0.5) * scale).collect();
            for (i, value) in [
                0.0f32,
                -0.0,
                0.5,
                -0.5,
                1.5,
                -1.5,
                2.5,
                0.49999997,
                -0.50000006,
                63.5,
                -64.5,
            ]
            .iter()
            .enumerate()
            {
                coeff[(i * 13) % size] = value / (inverse[(i * 13) % size] * 1.25);
            }
            let thresholds: [f32; 4] = std::array::from_fn(|_| 0.3 + random(&mut state) * 0.4);
            for channel in 0..3 {
                for rate in [false, true] {
                    let mut vector_error = vec![f32::from_bits(0x7fc0_0001); size];
                    let mut scalar_error = vector_error.clone();
                    let run = |vector: bool, error: &mut Vec<f32>| {
                        recktek_kernels::recon_quantize(
                            vector,
                            rate,
                            &coeff,
                            &inverse,
                            &matrix,
                            1.25,
                            channel,
                            [width, height, cx, cy],
                            &thresholds,
                            error,
                            &scan,
                        )
                    };
                    let vector_price = run(true, &mut vector_error);
                    let scalar_price = run(false, &mut scalar_error);
                    let what = format!("{width}x{height} case {case} channel {channel} rate {rate}");
                    assert_eq!(vector_price.to_bits(), scalar_price.to_bits(), "price, {what}");
                    same_bits(&vector_error, &scalar_error, &format!("errors, {what}"));
                }
            }
        }
    }
}

#[test]
fn the_avx2_scoring_kernel_gives_the_scalar_bits() {
    let mut state = 0x5ee5_a11du64;
    for (width, height, cx, cy) in [
        (8usize, 8usize, 1usize, 1usize),
        (16, 8, 2, 1),
        (8, 16, 1, 2),
        (16, 16, 2, 2),
        (32, 16, 4, 2),
        (32, 32, 4, 4),
        (64, 32, 8, 4),
        (64, 64, 8, 8),
    ] {
        let size = width * height;
        let scan: Vec<u32> = (0..size)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761) % 4096)
            .collect();
        for case in 0..60 {
            // scales: tiny, ordinary, past the table of small levels, and past the range of an i32
            let scale = [0.2f32, 3.0, 200.0, 9000.0, 4.0e9][case % 5];
            let inverse: Vec<f32> = (0..size).map(|_| 0.001 + random(&mut state) * 0.5).collect();
            let mut coeff: Vec<f32> = (0..size).map(|_| (random(&mut state) - 0.5) * scale).collect();
            // exact ties, zeros of both signs and the neighbours of a half
            for (i, value) in [
                0.0f32,
                -0.0,
                0.5,
                -0.5,
                1.5,
                -1.5,
                2.5,
                0.49999997,
                -0.50000006,
                63.5,
                -64.5,
            ]
            .iter()
            .enumerate()
            {
                coeff[(i * 13) % size] = value / (inverse[(i * 13) % size] * 1.25);
            }
            let thresholds: [f32; 4] = std::array::from_fn(|_| 0.3 + random(&mut state) * 0.4);
            for channel in 0..3 {
                for save in [false, true] {
                    let mut vector_levels = if save { vec![i32::MAX; size] } else { Vec::new() };
                    let mut scalar_levels = vector_levels.clone();
                    let run = |vector: bool, levels: &mut Vec<i32>| {
                        recktek_kernels::sse_and_rate(
                            vector,
                            &coeff,
                            &inverse,
                            1.25,
                            channel,
                            [width, height, cx, cy],
                            &thresholds,
                            &scan,
                            levels,
                        )
                    };
                    let (v_sse, v_nz, v_bits, v_scan) = run(true, &mut vector_levels);
                    let (s_sse, s_nz, s_bits, s_scan) = run(false, &mut scalar_levels);
                    let what = format!("{width}x{height} case {case} channel {channel} save {save}");
                    assert_eq!(v_sse.to_bits(), s_sse.to_bits(), "sum of squares, {what}");
                    assert_eq!(v_nz, s_nz, "non-zero count, {what}");
                    assert_eq!(v_bits.to_bits(), s_bits.to_bits(), "level bits, {what}");
                    assert_eq!(v_scan, s_scan, "last scan position, {what}");
                    assert_eq!(vector_levels, scalar_levels, "levels, {what}");
                }
            }
        }
    }
}

#[test]
fn the_avx2_path_gives_the_same_file_bytes() {
    let _turn = SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let pictures = [
        (picture(300, 200, 3), 300usize, 200usize),
        (picture(97, 61, 3), 97, 61),
        (picture(257, 130, 3), 257, 130),
        (picture(64, 64, 3), 64, 64),
    ];
    for (rgb, width, height) in &pictures {
        for speed in [
            Speed::UltraFast,
            Speed::Fastest,
            Speed::Fast,
            Speed::Medium,
            Speed::Slow,
        ] {
            for quality in [20.0f32, 55.0, 80.0, 95.0, 100.0] {
                for threads in [1usize, 4] {
                    let c = config(speed, threads).with_quality(quality);
                    recktek_kernels::set_vector_kernels(true);
                    let on = jixel::encode_image(rgb, *width, *height, &c).unwrap();
                    recktek_kernels::set_vector_kernels(false);
                    let off = jixel::encode_image(rgb, *width, *height, &c).unwrap();
                    recktek_kernels::set_vector_kernels(true);
                    assert_eq!(
                        on, off,
                        "{width}x{height} {speed:?} quality {quality} on {threads} threads"
                    );
                }
            }
        }
    }
    let grey = picture(150, 90, 1);
    let rgba = picture(130, 90, 4);
    for speed in [Speed::Fastest, Speed::Fast, Speed::Medium] {
        let c = config(speed, 1);
        recktek_kernels::set_vector_kernels(true);
        let on = (
            jixel::encode_image_gray(&grey, 150, 90, &c).unwrap(),
            jixel::encode_image_with_alpha(&rgba, 130, 90, &c).unwrap(),
        );
        recktek_kernels::set_vector_kernels(false);
        let off = (
            jixel::encode_image_gray(&grey, 150, 90, &c).unwrap(),
            jixel::encode_image_with_alpha(&rgba, 130, 90, &c).unwrap(),
        );
        recktek_kernels::set_vector_kernels(true);
        assert_eq!(on, off, "grey and alpha at {speed:?}");
    }
}
