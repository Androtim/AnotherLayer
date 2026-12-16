//! Validate actual M2 readbacks before computing or reporting parity.
use super::format_luid_hex;
use al_rhi::{compute_ssim_rgba8, diff_rgba8, OracleFrameOutput as Frame, ORACLE_TARGET_SIZE};
use std::fmt::Write as _;

const SIZE: u32 = ORACLE_TARGET_SIZE;
const FRAME_BYTES: usize = (SIZE * SIZE * 4) as usize;
pub(super) const MIN_SSIM: f64 = 0.995;
const SCENES: [&str; 2] = ["oracle_gradient_triangle", "oracle_textured_quad"];
pub(super) type Draws = [Frame; 2];

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/multi-engine
// This probe uses D3D12's first node. A linked adapter can have multiple nodes per LUID.
pub(super) fn target_luid(valid: bool, luid: [u8; 8], node: u32) -> Result<[u8; 8], String> {
    if !valid || luid == [0; 8] || node != 1 {
        return Err(format!(
            "need a valid nonzero Vulkan LUID on D3D12 node 0 (valid={valid}, node mask={node})"
        ));
    }
    Ok(luid)
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc1
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getadapterluid
pub(super) fn check_device(
    target: [u8; 8],
    dxgi: [u8; 8],
    device: [u8; 8],
    software: bool,
) -> Result<(), String> {
    if software || target == [0; 8] || target != dxgi || target != device {
        return Err(format!(
            "hardware adapter mismatch: Vulkan={} DXGI={} D3D12={} software={software}",
            format_luid_hex(&target),
            format_luid_hex(&dxgi),
            format_luid_hex(&device)
        ));
    }
    Ok(())
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html
pub(super) fn require_budget(supported: bool) -> Result<(), &'static str> {
    if !supported {
        return Err("M2 requires VK_EXT_memory_budget");
    }
    Ok(())
}

// Retry only adapter initialization. Never hide a failed draw or score by trying another GPU.
pub(super) fn open_pair<T>(
    candidates: impl Iterator<Item = [u8; 8]>,
    mut open: impl FnMut([u8; 8]) -> super::ProbeResult<T>,
) -> super::ProbeResult<T> {
    let mut skipped = String::new();
    for id in candidates {
        match open(id) {
            Ok(devices) => {
                if !skipped.is_empty() {
                    eprint!("{skipped}");
                }
                return Ok(devices);
            }
            Err(err) => {
                let _ = writeln!(
                    skipped,
                    "[m2] skipping LUID {}: {err}",
                    format_luid_hex(&id)
                );
            }
        }
    }
    Err(format!(
        "{skipped}no common single-node hardware adapter with valid matching LUID and required features"
    ).into())
}

pub(super) fn check_clear(backend: &str, got: &Frame, reference: &Frame) -> Result<(), String> {
    if got.framebuffer_rgba8 != reference.framebuffer_rgba8
        || got.fnv1a_64 != reference.fnv1a_64
        || got.sha256_hex != reference.sha256_hex
    {
        let (diff, max) = diff_rgba8(&got.framebuffer_rgba8, &reference.framebuffer_rgba8);
        return Err(format!(
            "{backend} oracle_clear_color mismatch! got {:#018x} vs ref {:#018x} diff_px={diff} max_ch_diff={max}",
            got.fnv1a_64, reference.fnv1a_64
        ));
    }
    Ok(())
}

pub(super) struct Comparison {
    pub pair: &'static str,
    pub scene: &'static str,
    pub ssim: f64,
    pub min_rgb_ssim: f64,
    pub diff: usize,
    pub alpha_diff_pixels: usize,
    pub max: u8,
}

impl Comparison {
    pub fn passed(&self) -> bool {
        [self.ssim, self.min_rgb_ssim]
            .iter()
            .all(|&score| score.is_finite() && score >= MIN_SSIM)
            && self.alpha_diff_pixels == 0
    }
}

fn validate(backend: &str, frame: &Frame, scene: &str) -> Result<(), String> {
    if frame.scene != scene
        || frame.width != SIZE
        || frame.height != SIZE
        || frame.framebuffer_rgba8.len() != FRAME_BYTES
        || frame.draw_calls == 0
    {
        return Err(format!(
            "invalid {backend} {scene} readback: {} {}x{}, {} bytes, {} draws",
            frame.scene,
            frame.width,
            frame.height,
            frame.framebuffer_rgba8.len(),
            frame.draw_calls
        ));
    }
    Ok(())
}

// Replicate a single channel across RGB so the existing luminance metric
// measures that channel in isolation. Reuse both planes for every scene and pair.
fn min_rgb_ssim(a: &[u8], b: &[u8], scratch: &mut [Vec<u8>; 2]) -> Option<f64> {
    let mut minimum = 1.0_f64;
    for channel in 0..3 {
        for (src, plane) in [a, b].into_iter().zip(scratch.iter_mut()) {
            for (pixel, dst) in src.chunks_exact(4).zip(plane.chunks_exact_mut(4)) {
                dst[..3].fill(pixel[channel]);
            }
        }
        let score = compute_ssim_rgba8(&scratch[0], &scratch[1], SIZE, SIZE);
        if !score.is_finite() {
            return None;
        }
        minimum = minimum.min(score);
    }
    Some(minimum)
}

pub(super) fn compare(
    reference: &Draws,
    vk: &Draws,
    d3d: Option<&Draws>,
    full: bool,
) -> Result<Vec<Comparison>, String> {
    if full && d3d.is_none() {
        return Err("full parity requires D3D12 and Vulkan".into());
    }
    for (i, scene) in SCENES.iter().copied().enumerate() {
        validate("reference", &reference[i], scene)?;
        validate("vulkan", &vk[i], scene)?;
        if let Some(dx) = d3d {
            validate("d3d12", &dx[i], scene)?;
        }
    }
    let mut scratch = std::array::from_fn(|_| vec![255; FRAME_BYTES]);
    let mut scores = Vec::new();
    let mut pair = |name, left: &Draws, right: &Draws| -> Result<(), String> {
        for (i, scene) in SCENES.iter().copied().enumerate() {
            let a = &left[i].framebuffer_rgba8;
            let b = &right[i].framebuffer_rgba8;
            let ssim = compute_ssim_rgba8(a, b, SIZE, SIZE);
            if !ssim.is_finite() {
                return Err(format!("{scene} {name}: non-finite SSIM"));
            }
            let min_rgb_ssim = min_rgb_ssim(a, b, &mut scratch)
                .ok_or_else(|| format!("{scene} {name}: non-finite RGB SSIM"))?;
            let (diff, max) = diff_rgba8(a, b);
            // SSIM measures luminance. Both scenes require exact opacity.
            let alpha_diff_pixels = a
                .chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(l, r)| l[3] != r[3])
                .count();
            scores.push(Comparison {
                pair: name,
                scene,
                ssim,
                min_rgb_ssim,
                diff,
                alpha_diff_pixels,
                max,
            });
        }
        Ok(())
    };
    pair("vulkan_reference", vk, reference)?;
    if let Some(dx) = d3d {
        pair("d3d12_reference", dx, reference)?;
        pair("d3d12_vulkan", dx, vk)?;
    }
    Ok(scores)
}

pub(super) fn accepted(scores: &[Comparison], full: bool) -> bool {
    let pairs = ["vulkan_reference", "d3d12_reference", "d3d12_vulkan"];
    let required = if full { &pairs[..] } else { &pairs[..1] };
    scores.len() == required.len() * SCENES.len()
        && required.iter().all(|pair| {
            SCENES.iter().all(|scene| {
                scores
                    .iter()
                    .any(|c| c.pair == *pair && c.scene == *scene && c.passed())
            })
        })
}

pub(super) fn report(
    scores: &[Comparison],
    full: bool,
    reference: &Draws,
    vk: &Draws,
    dx: Option<&Draws>,
) -> String {
    let scope = if full { "full" } else { "vulkan_only" };
    let passed = dx.is_some() && accepted(scores, true);
    let mut json = format!(
        r#"{{"scope":"{scope}","full_parity_passed":{},"minimum_ssim":{MIN_SSIM},"frames":{{"#,
        full && passed
    );
    for (name, draws) in [
        ("reference", Some(reference)),
        ("vulkan", Some(vk)),
        ("d3d12", dx),
    ] {
        if let Some(frames) = draws {
            if name != "reference" {
                json.push(',');
            }
            let _ = write!(json, r#""{name}":{{"#);
            for (i, frame) in frames.iter().enumerate() {
                if i > 0 {
                    json.push(',');
                }
                let _ = write!(
                    json,
                    r#""{}":{{"fnv1a":"{}","sha256":"{}"}}"#,
                    frame.scene, frame.fnv1a_64_hex, frame.sha256_hex
                );
            }
            json.push('}');
        }
    }
    json.push_str(r#"},"comparisons":["#);
    for (i, c) in scores.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            r#"{{"scene":"{}","pair":"{}","ssim":{},"min_rgb_ssim":{},"diff_pixels":{},"alpha_diff_pixels":{},"max_channel_diff":{},"passed":{}}}"#,
            c.scene,
            c.pair,
            c.ssim,
            c.min_rgb_ssim,
            c.diff,
            c.alpha_diff_pixels,
            c.max,
            c.passed()
        );
    }
    json.push_str("]}");
    json
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_rhi::{run_all_m2_oracles, ReferenceRhiDevice};

    fn fixture() -> Draws {
        let mut dev = ReferenceRhiDevice::new_reference_oracle("test", 1 << 30);
        let mut frames = run_all_m2_oracles(&mut dev, None).unwrap();
        frames.remove(0);
        frames.try_into().unwrap()
    }

    #[test]
    fn tries_the_next_matching_gpu_only_on_initialization_failure() {
        let mut tried = Vec::new();
        let chosen = open_pair([[1; 8], [2; 8], [3; 8]].into_iter(), |id| {
            tried.push(id);
            if id[0] == 1 {
                Err("unsupported".into())
            } else {
                Ok(id)
            }
        })
        .unwrap();
        assert_eq!(chosen, [2; 8]);
        assert_eq!(tried, [[1; 8], [2; 8]]);
        assert!(open_pair(std::iter::empty(), Ok).is_err());
        let err = open_pair([[1; 8], [2; 8]].into_iter(), |id| {
            if id[0] == 1 {
                require_budget(false)?;
            }
            Err::<(), _>("D3D12 initialization failed".into())
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("0101010101010101: M2 requires VK_EXT_memory_budget"));
        assert!(err.contains("0202020202020202: D3D12 initialization failed"));
    }

    #[test]
    fn skips_adapter_without_memory_budget() {
        let chosen = open_pair([[1; 8], [2; 8]].into_iter(), |id| {
            require_budget(id == [2; 8])?;
            Ok(id)
        })
        .unwrap();
        assert_eq!(chosen, [2; 8]);
    }

    #[test]
    fn rejects_desaturated_d3d12_quad_despite_matching_luminance() {
        let f = fixture();
        let mut dx = f.clone();
        for pixel in dx[1].framebuffer_rgba8.chunks_exact_mut(4) {
            let gray = (0.299 * f64::from(pixel[0])
                + 0.587 * f64::from(pixel[1])
                + 0.114 * f64::from(pixel[2]))
            .round() as u8;
            pixel[..3].fill(gray);
        }
        let scores = compare(&f, &f, Some(&dx), true).unwrap();
        for c in &scores {
            let changed = c.scene == SCENES[1] && c.pair != "vulkan_reference";
            assert!(c.ssim >= 0.995);
            assert_eq!(c.alpha_diff_pixels, 0);
            assert_eq!(c.diff, if changed { 4096 } else { 0 });
            assert_eq!(c.min_rgb_ssim < MIN_SSIM, changed);
            assert_eq!(c.passed(), !changed);
        }
        assert!(!accepted(&scores, true));
        let json = report(&scores, true, &f, &f, Some(&dx));
        assert_eq!(json.matches(r#""min_rgb_ssim":"#).count(), 6);
        assert!(json.contains(r#""full_parity_passed":false"#));
    }

    #[test]
    fn clear_mismatch_reports_both_hashes_and_pixel_errors() {
        let mut dev = ReferenceRhiDevice::new_reference_oracle("test", 1 << 30);
        let reference = run_all_m2_oracles(&mut dev, None).unwrap().remove(0);
        let mut got = reference.clone();
        got.framebuffer_rgba8[0] ^= 4;
        got.framebuffer_rgba8[1] ^= 2;
        got.framebuffer_rgba8[4] ^= 1;
        got.fnv1a_64 ^= 1;
        for backend in ["Vulkan", "D3D12"] {
            check_clear(backend, &reference, &reference).unwrap();
            let err = check_clear(backend, &got, &reference).unwrap_err();
            assert!(err.contains(backend));
            assert!(err.contains(&format!(
                "got {:#018x} vs ref {}",
                got.fnv1a_64, reference.fnv1a_64_hex
            )));
            assert!(err.contains("diff_px=2 max_ch_diff=4"));
        }
    }

    #[test]
    fn rejects_alpha_only_difference_despite_unchanged_ssim() {
        let f = fixture();
        let baseline = compare(&f, &f, Some(&f), true).unwrap();
        assert!(accepted(&baseline, true));
        let mut vk = f.clone();
        vk[0].framebuffer_rgba8[3] ^= 1;
        let scores = compare(&f, &vk, Some(&f), true).unwrap();
        assert!(!accepted(&scores, true));
        assert!(!accepted(&scores[..2], false));
        for (c, original) in scores.iter().zip(&baseline) {
            let changed = c.scene == SCENES[0] && c.pair != "d3d12_reference";
            assert_eq!(c.ssim, original.ssim);
            assert_eq!(c.alpha_diff_pixels, usize::from(changed));
            assert_eq!(c.passed(), !changed);
        }
        let json = report(&scores, true, &f, &vk, Some(&f));
        assert_eq!(json.matches(r#""alpha_diff_pixels":1,"#).count(), 2);
        assert!(json.contains(r#""full_parity_passed":false"#));
    }

    #[test]
    fn rejects_invalid_or_unrelated_devices() {
        let gpu = [1; 8];
        assert_eq!(target_luid(true, gpu, 1).unwrap(), gpu);
        assert!(target_luid(false, gpu, 1).is_err());
        assert!(target_luid(true, [0; 8], 1).is_err());
        for node in [0, 2, 3] {
            assert!(target_luid(true, gpu, node).is_err());
        }
        assert!(check_device(gpu, gpu, gpu, false).is_ok());
        assert!(check_device(gpu, [2; 8], gpu, false).is_err());
        assert!(check_device(gpu, gpu, [2; 8], false).is_err());
        assert!(check_device(gpu, gpu, gpu, true).is_err());
        assert!(check_device([0; 8], [0; 8], [0; 8], false).is_err());
    }

    #[test]
    fn distinguishes_partial_and_full_and_rejects_bad_scores() {
        let f = fixture();
        assert!(compare(&f, &f, None, true).is_err());
        let partial = compare(&f, &f, None, false).unwrap();
        assert_eq!(partial.len(), 2);
        assert!(accepted(&partial, false));
        assert!(!accepted(&partial, true));
        assert!(report(&partial, false, &f, &f, None).contains(r#""full_parity_passed":false"#));
        let mut all = compare(&f, &f, Some(&f), true).unwrap();
        assert_eq!(all.len(), 6);
        for (scores, dx) in [(&all[..], None), (&all[..5], Some(&f)), (&all[..0], None)] {
            assert!(report(scores, true, &f, &f, dx).contains(r#""full_parity_passed":false"#));
        }
        assert!(report(&all, true, &f, &f, Some(&f)).contains(r#""full_parity_passed":true"#));
        assert!(accepted(&all, true));
        all[5].pair = "vulkan_reference";
        assert!(!accepted(&all, true));
        all[5].pair = "d3d12_vulkan";
        for score in [0.99499999, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            all[5].ssim = 0.995;
            all[5].min_rgb_ssim = score;
            assert!(!accepted(&all, true));
            all[5].min_rgb_ssim = 0.995;
            all[5].ssim = score;
            assert!(!accepted(&all, true));
        }
        all[5].ssim = 0.995;
        assert!(all[5].passed());
    }

    #[test]
    fn checks_shape_and_measures_pixels_even_if_hashes_match() {
        let f = fixture();
        for change in 0..5 {
            let mut bad = f.clone();
            match change {
                0 => bad[0].width += 1,
                1 => bad[1].height = 0,
                2 => bad[0].framebuffer_rgba8.truncate(10),
                3 => bad.swap(0, 1),
                _ => bad[1].draw_calls = 0,
            }
            for (backend, reference, vk, dx) in [
                ("reference", &bad, &f, &f),
                ("vulkan", &f, &bad, &f),
                ("d3d12", &f, &f, &bad),
            ] {
                let err = compare(reference, vk, Some(dx), true).err().unwrap();
                assert!(err.contains(backend), "{err}");
                assert!(err.contains("oracle_"), "{err}");
            }
        }
        let mut bad = f.clone();
        bad[1].framebuffer_rgba8.fill(0);
        let scores = compare(&f, &f, Some(&bad), true).unwrap();
        assert_eq!(scores.iter().filter(|s| !s.passed()).count(), 2);
        assert_eq!(scores[5].diff, 4096);
        assert_eq!(scores[5].max, 255);
        assert!(report(&scores, true, &f, &f, Some(&bad)).contains(r#""full_parity_passed":false"#));
    }
}
