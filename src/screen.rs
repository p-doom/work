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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_magic_recognised() {
        assert!(is_jpeg(&[0xff, 0xd8, 0xff, 0xe0, 0x00]));
        assert!(!is_jpeg(&[0x89, 0x50, 0x4e, 0x47]));
        assert!(!is_jpeg(&[]));
    }
}
