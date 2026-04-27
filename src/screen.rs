//! Screen capture via ScreenCaptureKit (macOS 12.3+).
//!
//! Calls into platform/screen_capture_darwin.m, which uses
//! `SCScreenshotManager.captureImageWithFilter` to capture the primary
//! display with all windows visible. Returns JPEG bytes (Q90) directly —
//! no subprocess, no temp files.
//!
//! Requires Screen Recording permission for the calling bundle (granted
//! once per .app via System Settings → Privacy & Security → Screen Recording).

use crate::error::{Error, Result};

unsafe extern "C" {
    fn work_capture_screenshot(out_data: *mut *mut u8, out_len: *mut u32) -> i32;
    fn work_capture_free(data: *mut u8);
    fn work_is_screen_recording_trusted() -> i32;
}

/// Preflight that ScreenCaptureKit calls will succeed. Fails fast with a
/// clear error otherwise.
///
/// Important: when this binary is invoked via shell exec (e.g.
/// `./bundle/work.app/Contents/MacOS/work`), TCC attributes screen-capture
/// requests to the **parent terminal** (Ghostty, Terminal.app, iTerm, …),
/// not to this bundle. Granting Screen Recording to `work.app` itself does
/// nothing in that mode. The parent terminal needs the grant, and must be
/// fully relaunched (Cmd+Q + reopen) for the new permission to apply.
pub fn ensure_capture_permission() -> Result<()> {
    if unsafe { work_is_screen_recording_trusted() } == 1 {
        return Ok(());
    }
    Err(Error::Other(
        "Screen Recording permission not granted. When running this binary \
         from a terminal, TCC inherits the grant from the parent terminal \
         (Ghostty / Terminal / iTerm). Grant Screen Recording to the *terminal* \
         in System Settings → Privacy & Security → Screen Recording, then \
         fully quit and relaunch it (Cmd+Q, reopen) so the new grant takes \
         effect for child processes."
            .into(),
    ))
}

/// Primary display resolution in pixels. macOS only.
#[cfg(target_os = "macos")]
pub fn primary_display_size() -> (u32, u32) {
    use core_graphics::display::CGDisplay;
    let d = CGDisplay::main();
    (d.pixels_wide() as u32, d.pixels_high() as u32)
}

/// Full primary-display capture as JPEG bytes (Q90).
pub fn capture_jpeg() -> Result<Vec<u8>> {
    let mut data: *mut u8 = std::ptr::null_mut();
    let mut len: u32 = 0;
    let rc = unsafe { work_capture_screenshot(&mut data, &mut len) };
    if rc != 0 {
        if !data.is_null() {
            unsafe { work_capture_free(data) };
        }
        return Err(Error::Other(format!(
            "ScreenCaptureKit capture failed (rc={rc}); see stderr for details"
        )));
    }
    if data.is_null() || len == 0 {
        return Err(Error::Other(
            "ScreenCaptureKit returned empty data with success rc".into(),
        ));
    }
    let bytes = unsafe { std::slice::from_raw_parts(data, len as usize).to_vec() };
    unsafe { work_capture_free(data) };
    if !is_jpeg(&bytes) {
        return Err(Error::Other(
            "ScreenCaptureKit returned non-JPEG bytes".into(),
        ));
    }
    Ok(bytes)
}

fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff
}

/// Resize a JPEG so its height equals `target_height`. Width is computed
/// preserving aspect ratio. Re-encodes as JPEG Q90. Lanczos3 filter.
///
/// Returns the input unchanged if already at the target height.
pub fn resize_jpeg_to_height(jpeg: &[u8], target_height: u32) -> Result<Vec<u8>> {
    if target_height == 0 {
        return Err(Error::Other("resize: target_height must be > 0".into()));
    }
    let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .map_err(|e| Error::Other(format!("resize: jpeg decode: {e}")))?;
    let (orig_w, orig_h) = (img.width(), img.height());
    if orig_h == target_height {
        return Ok(jpeg.to_vec());
    }
    let target_width =
        ((orig_w as f64 * target_height as f64) / orig_h as f64).round() as u32;
    if target_width == 0 {
        return Err(Error::Other(format!(
            "resize: target_width = 0 (orig {orig_w}x{orig_h}, target_h {target_height})"
        )));
    }
    let resized = img.resize_exact(
        target_width,
        target_height,
        image::imageops::FilterType::Lanczos3,
    );
    let mut out = Vec::with_capacity(jpeg.len());
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
    enc.encode_image(&resized)
        .map_err(|e| Error::Other(format!("resize: jpeg encode: {e}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_magic_recognised() {
        assert!(is_jpeg(&[0xff, 0xd8, 0xff, 0xe0, 0x00]));
        assert!(!is_jpeg(&[0x89, 0x50, 0x4e, 0x47]));
        assert!(!is_jpeg(&[]));
    }

    fn synth_jpeg(width: u32, height: u32) -> Vec<u8> {
        let buf = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let mut out = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
        enc.encode_image(&image::DynamicImage::ImageRgb8(buf)).unwrap();
        out
    }

    #[test]
    fn resize_preserves_aspect_landscape() {
        let jpeg = synth_jpeg(1920, 1080);
        let out = resize_jpeg_to_height(&jpeg, 720).unwrap();
        let img = image::load_from_memory_with_format(&out, image::ImageFormat::Jpeg).unwrap();
        // 1920 * 720 / 1080 = 1280
        assert_eq!(img.width(), 1280);
        assert_eq!(img.height(), 720);
    }

    #[test]
    fn resize_returns_input_when_already_target_height() {
        let jpeg = synth_jpeg(1920, 1080);
        let out = resize_jpeg_to_height(&jpeg, 1080).unwrap();
        assert_eq!(out, jpeg);
    }

    #[test]
    fn resize_rejects_zero_target() {
        let jpeg = synth_jpeg(800, 600);
        assert!(resize_jpeg_to_height(&jpeg, 0).is_err());
    }
}
