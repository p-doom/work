//! Mouse and keyboard event emission.
//!
//! Verb set matches Qwen3-VL's `computer_use` tool: `left_click`, `right_click`,
//! `middle_click`, `double_click`, `triple_click`, `left_click_drag`,
//! `mouse_move`, `key`, `type_text`, `scroll`, `hscroll`, `wait`.
//!
//! Two impls of [`Env`]:
//! - [`LogOnly`]: records intent in the session log. Errors if no session active.
//! - [`RealOs`]: macOS-only, dispatches via Quartz `CGEvent`. Logs on success only.
//!
//! No silent fallbacks: if a dispatch fails, no event is written and the error
//! propagates. If a session isn't active when `LogOnly` is called, `NoSession`
//! surfaces to the caller.

use crate::error::Result;
use crate::log;
use serde_json::{json, Value};

pub trait Env {
    fn left_click(&mut self, x: i32, y: i32) -> Result<()>;
    fn right_click(&mut self, x: i32, y: i32) -> Result<()>;
    fn middle_click(&mut self, x: i32, y: i32) -> Result<()>;
    fn double_click(&mut self, x: i32, y: i32) -> Result<()>;
    fn triple_click(&mut self, x: i32, y: i32) -> Result<()>;
    fn left_click_drag(&mut self, to_x: i32, to_y: i32) -> Result<()>;
    fn mouse_move(&mut self, x: i32, y: i32) -> Result<()>;
    fn key(&mut self, keys: &[String]) -> Result<()>;
    fn type_text(&mut self, text: &str) -> Result<()>;
    fn scroll(&mut self, pixels: i32) -> Result<()>;
    fn hscroll(&mut self, pixels: i32) -> Result<()>;
    fn wait(&mut self, seconds: f64) -> Result<()>;
}

fn validate_wait(seconds: f64) -> crate::error::Result<()> {
    if seconds < 0.0 || !seconds.is_finite() {
        return Err(crate::error::Error::Other(format!(
            "wait: bad duration {seconds}"
        )));
    }
    Ok(())
}

fn log_dispatch(op: &str, extras: Value) -> Result<()> {
    let mut v = json!({"kind": "dispatch", "op": op});
    let obj = v.as_object_mut().expect("json object");
    if let Value::Object(extras_obj) = extras {
        for (k, val) in extras_obj {
            obj.insert(k, val);
        }
    }
    log::event(v)
}

// -------- LogOnly -------------------------------------------------------------

/// Records every verb in the session log; never touches the OS.
/// Errors with [`crate::error::Error::NoSession`] if a session hasn't been started.
pub struct LogOnly;

impl Env for LogOnly {
    fn left_click(&mut self, x: i32, y: i32) -> Result<()> {
        log_dispatch("left_click", json!({"x": x, "y": y}))
    }
    fn right_click(&mut self, x: i32, y: i32) -> Result<()> {
        log_dispatch("right_click", json!({"x": x, "y": y}))
    }
    fn middle_click(&mut self, x: i32, y: i32) -> Result<()> {
        log_dispatch("middle_click", json!({"x": x, "y": y}))
    }
    fn double_click(&mut self, x: i32, y: i32) -> Result<()> {
        log_dispatch("double_click", json!({"x": x, "y": y}))
    }
    fn triple_click(&mut self, x: i32, y: i32) -> Result<()> {
        log_dispatch("triple_click", json!({"x": x, "y": y}))
    }
    fn left_click_drag(&mut self, to_x: i32, to_y: i32) -> Result<()> {
        log_dispatch("left_click_drag", json!({"to_x": to_x, "to_y": to_y}))
    }
    fn mouse_move(&mut self, x: i32, y: i32) -> Result<()> {
        log_dispatch("mouse_move", json!({"x": x, "y": y}))
    }
    fn key(&mut self, keys: &[String]) -> Result<()> {
        log_dispatch("key", json!({"keys": keys}))
    }
    fn type_text(&mut self, text: &str) -> Result<()> {
        log_dispatch("type_text", json!({"text": text}))
    }
    fn scroll(&mut self, pixels: i32) -> Result<()> {
        log_dispatch("scroll", json!({"pixels": pixels}))
    }
    fn hscroll(&mut self, pixels: i32) -> Result<()> {
        log_dispatch("hscroll", json!({"pixels": pixels}))
    }
    fn wait(&mut self, seconds: f64) -> Result<()> {
        validate_wait(seconds)?;
        log_dispatch("wait", json!({"seconds": seconds}))
    }
}

// -------- RealOs (macOS, Quartz) ---------------------------------------------

#[cfg(target_os = "macos")]
pub use macos::RealOs;

#[cfg(target_os = "macos")]
mod macos {
    use super::*;
    use crate::error::Error;
    use core_graphics::event::{CGEvent, CGEventTapLocation, CGEventType, CGMouseButton};
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
    use core_graphics::geometry::CGPoint;
    use core_graphics::sys;
    use foreign_types_shared::ForeignType;
    use std::{thread, time::Duration};

    /// CGScrollEventUnit — pixel = 0, line = 1.
    const SCROLL_UNIT_PIXEL: u32 = 0;

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreateScrollWheelEvent2(
            source: *mut sys::CGEventSource,
            units: u32,
            wheel_count: u32,
            wheel1: i32,
            wheel2: i32,
            wheel3: i32,
        ) -> *mut sys::CGEvent;
    }

    // Defined in platform/accessibility_darwin.m, compiled by build.rs.
    unsafe extern "C" {
        fn work_is_accessibility_trusted() -> i32;
        fn work_prompt_accessibility() -> i32;
    }

    /// Gap between compound events (press/release, drag start/end). macOS
    /// sometimes coalesces events posted too close together.
    const EVENT_GAP: Duration = Duration::from_millis(20);

    pub struct RealOs {
        source: CGEventSource,
    }

    impl RealOs {
        /// Constructs a `RealOs`. If the process doesn't yet have Accessibility
        /// permission, triggers the macOS system prompt (with the "Open System
        /// Settings" button that deep-links to the Accessibility pane and
        /// pre-registers this app bundle). The call returns `Err` regardless
        /// on first attempt; the user grants, then re-runs.
        pub fn new() -> Result<Self> {
            if unsafe { work_prompt_accessibility() } == 0 {
                let exe = std::env::current_exe()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| "<unknown>".into());
                return Err(Error::Other(format!(
                    "Accessibility permission not granted — system prompt shown. \
                     Open System Settings → Privacy & Security → Accessibility, \
                     toggle ON for this binary, then re-run. pid={}, exe={exe}",
                    std::process::id(),
                )));
            }
            let source = CGEventSource::new(CGEventSourceStateID::HIDSystemState)
                .map_err(|_| Error::Other("CGEventSource::new failed".into()))?;
            Ok(Self { source })
        }

        fn mouse_event(
            &self,
            kind: CGEventType,
            point: CGPoint,
            button: CGMouseButton,
        ) -> Result<CGEvent> {
            CGEvent::new_mouse_event(self.source.clone(), kind, point, button)
                .map_err(|_| Error::Other("new_mouse_event failed".into()))
        }

        fn post_mouse(
            &self,
            kind: CGEventType,
            x: i32,
            y: i32,
            button: CGMouseButton,
        ) -> Result<()> {
            let p = CGPoint::new(x as f64, y as f64);
            let ev = self.mouse_event(kind, p, button)?;
            ev.post(CGEventTapLocation::HID);
            Ok(())
        }

        fn click_at(&self, x: i32, y: i32, button: CGMouseButton, click_count: i64) -> Result<()> {
            let (down, up) = match button {
                CGMouseButton::Left => (CGEventType::LeftMouseDown, CGEventType::LeftMouseUp),
                CGMouseButton::Right => (CGEventType::RightMouseDown, CGEventType::RightMouseUp),
                CGMouseButton::Center => (CGEventType::OtherMouseDown, CGEventType::OtherMouseUp),
            };
            let p = CGPoint::new(x as f64, y as f64);

            // Post MouseMove + brief sleep before MouseDown. Cocoa apps and
            // browsers maintain hover-state / hit-test caches keyed off the
            // cursor's tracked position; a synthetic MouseDown that arrives
            // before the cursor-position propagation completes lands against
            // whichever element was last hovered, even though the OS-level
            // cursor visibly jumps to (x, y). Matches crowd-cowork's proven
            // sequence (MouseMove → sleep → ButtonPress → sleep → ButtonRelease).
            let ev_move = self.mouse_event(CGEventType::MouseMoved, p, button)?;
            ev_move.post(CGEventTapLocation::HID);
            thread::sleep(EVENT_GAP);

            let ev_down = self.mouse_event(down, p, button)?;
            if click_count > 1 {
                ev_down.set_integer_value_field(1 /* kCGMouseEventClickState */, click_count);
            }
            ev_down.post(CGEventTapLocation::HID);
            thread::sleep(EVENT_GAP);
            let ev_up = self.mouse_event(up, p, button)?;
            if click_count > 1 {
                ev_up.set_integer_value_field(1, click_count);
            }
            ev_up.post(CGEventTapLocation::HID);
            Ok(())
        }

        fn post_scroll(&self, vertical: i32, horizontal: i32) -> Result<()> {
            // wheel1 = vertical, wheel2 = horizontal (macOS CGScrollWheelEvent convention).
            // wheel_count=2 populates wheel1 and wheel2.
            let raw = unsafe {
                CGEventCreateScrollWheelEvent2(
                    self.source.as_ptr(),
                    SCROLL_UNIT_PIXEL,
                    2,
                    vertical,
                    horizontal,
                    0,
                )
            };
            if raw.is_null() {
                return Err(Error::Other(
                    "CGEventCreateScrollWheelEvent2 returned null".into(),
                ));
            }
            let ev = unsafe { CGEvent::from_ptr(raw) };
            ev.post(CGEventTapLocation::HID);
            Ok(())
        }

        fn cursor_position(&self) -> Result<CGPoint> {
            // CGEvent::new(source) yields a synthetic event whose location is the
            // current HID cursor position.
            let ev = CGEvent::new(self.source.clone())
                .map_err(|_| Error::Other("CGEvent::new failed".into()))?;
            Ok(ev.location())
        }
    }

    impl Env for RealOs {
        fn left_click(&mut self, x: i32, y: i32) -> Result<()> {
            self.click_at(x, y, CGMouseButton::Left, 1)?;
            log_dispatch("left_click", json!({"x": x, "y": y}))
        }
        fn right_click(&mut self, x: i32, y: i32) -> Result<()> {
            self.click_at(x, y, CGMouseButton::Right, 1)?;
            log_dispatch("right_click", json!({"x": x, "y": y}))
        }
        fn middle_click(&mut self, x: i32, y: i32) -> Result<()> {
            self.click_at(x, y, CGMouseButton::Center, 1)?;
            log_dispatch("middle_click", json!({"x": x, "y": y}))
        }
        fn double_click(&mut self, x: i32, y: i32) -> Result<()> {
            self.click_at(x, y, CGMouseButton::Left, 2)?;
            log_dispatch("double_click", json!({"x": x, "y": y}))
        }
        fn triple_click(&mut self, x: i32, y: i32) -> Result<()> {
            self.click_at(x, y, CGMouseButton::Left, 3)?;
            log_dispatch("triple_click", json!({"x": x, "y": y}))
        }
        fn left_click_drag(&mut self, to_x: i32, to_y: i32) -> Result<()> {
            // Qwen3-VL's left_click_drag takes destination only; source is current cursor.
            let from = self.cursor_position()?;
            let from_p = from;
            let to_p = CGPoint::new(to_x as f64, to_y as f64);
            self.mouse_event(CGEventType::LeftMouseDown, from_p, CGMouseButton::Left)?
                .post(CGEventTapLocation::HID);
            thread::sleep(EVENT_GAP);
            self.mouse_event(CGEventType::LeftMouseDragged, to_p, CGMouseButton::Left)?
                .post(CGEventTapLocation::HID);
            thread::sleep(EVENT_GAP);
            self.mouse_event(CGEventType::LeftMouseUp, to_p, CGMouseButton::Left)?
                .post(CGEventTapLocation::HID);
            log_dispatch(
                "left_click_drag",
                json!({"from_x": from.x as i32, "from_y": from.y as i32, "to_x": to_x, "to_y": to_y}),
            )
        }
        fn mouse_move(&mut self, x: i32, y: i32) -> Result<()> {
            self.post_mouse(CGEventType::MouseMoved, x, y, CGMouseButton::Left)?;
            log_dispatch("mouse_move", json!({"x": x, "y": y}))
        }
        fn key(&mut self, keys: &[String]) -> Result<()> {
            if keys.is_empty() {
                return Err(Error::Other("key: empty keys array".into()));
            }
            let codes: Vec<u16> = keys.iter().map(|k| keycode(k)).collect::<Result<_>>()?;
            // Press in order, release in reverse — matches Qwen3-VL semantics.
            for &code in &codes {
                let ev = CGEvent::new_keyboard_event(self.source.clone(), code, true)
                    .map_err(|_| Error::Other("new_keyboard_event (down) failed".into()))?;
                ev.post(CGEventTapLocation::HID);
                thread::sleep(EVENT_GAP);
            }
            for &code in codes.iter().rev() {
                let ev = CGEvent::new_keyboard_event(self.source.clone(), code, false)
                    .map_err(|_| Error::Other("new_keyboard_event (up) failed".into()))?;
                ev.post(CGEventTapLocation::HID);
                thread::sleep(EVENT_GAP);
            }
            log_dispatch("key", json!({"keys": keys}))
        }
        fn type_text(&mut self, text: &str) -> Result<()> {
            // Synthetic key events with attached Unicode payload — layout-agnostic.
            let down = CGEvent::new_keyboard_event(self.source.clone(), 0, true)
                .map_err(|_| Error::Other("new_keyboard_event (down) failed".into()))?;
            down.set_string(text);
            down.post(CGEventTapLocation::HID);
            thread::sleep(EVENT_GAP);
            let up = CGEvent::new_keyboard_event(self.source.clone(), 0, false)
                .map_err(|_| Error::Other("new_keyboard_event (up) failed".into()))?;
            up.set_string(text);
            up.post(CGEventTapLocation::HID);
            log_dispatch("type_text", json!({"text": text}))
        }
        fn scroll(&mut self, pixels: i32) -> Result<()> {
            self.post_scroll(pixels, 0)?;
            log_dispatch("scroll", json!({"pixels": pixels}))
        }
        fn hscroll(&mut self, pixels: i32) -> Result<()> {
            self.post_scroll(0, pixels)?;
            log_dispatch("hscroll", json!({"pixels": pixels}))
        }
        fn wait(&mut self, seconds: f64) -> Result<()> {
            validate_wait(seconds)?;
            thread::sleep(Duration::from_secs_f64(seconds));
            log_dispatch("wait", json!({"seconds": seconds}))
        }
    }

    /// Map Qwen3-VL key names to macOS virtual keycodes.
    /// Unknown keys error loudly; we do not guess.
    fn keycode(name: &str) -> Result<u16> {
        let n = name.to_ascii_lowercase();
        // Letters a-z
        if n.len() == 1 {
            let c = n.chars().next().unwrap();
            if c.is_ascii_alphabetic() {
                return Ok(LETTER_KEYCODES[(c as u8 - b'a') as usize]);
            }
            if c.is_ascii_digit() {
                return Ok(DIGIT_KEYCODES[(c as u8 - b'0') as usize]);
            }
        }
        let k = match n.as_str() {
            "shift" | "lshift" => 0x38,
            "rshift" => 0x3c,
            "control" | "ctrl" | "lctrl" => 0x3b,
            "rctrl" => 0x3e,
            "option" | "alt" | "lalt" => 0x3a,
            "ralt" => 0x3d,
            "cmd" | "command" | "meta" | "super" | "lcmd" => 0x37,
            "rcmd" => 0x36,
            "capslock" => 0x39,
            "fn" | "function" => 0x3f,
            "return" | "enter" => 0x24,
            "tab" => 0x30,
            "space" | "spacebar" => 0x31,
            "delete" | "backspace" => 0x33,
            "forwarddelete" | "fdelete" => 0x75,
            "escape" | "esc" => 0x35,
            "home" => 0x73,
            "end" => 0x77,
            "pageup" | "pgup" => 0x74,
            "pagedown" | "pgdn" => 0x79,
            "left" | "leftarrow" => 0x7b,
            "right" | "rightarrow" => 0x7c,
            "down" | "downarrow" => 0x7d,
            "up" | "uparrow" => 0x7e,
            "f1" => 0x7a,
            "f2" => 0x78,
            "f3" => 0x63,
            "f4" => 0x76,
            "f5" => 0x60,
            "f6" => 0x61,
            "f7" => 0x62,
            "f8" => 0x64,
            "f9" => 0x65,
            "f10" => 0x6d,
            "f11" => 0x67,
            "f12" => 0x6f,
            "minus" | "-" => 0x1b,
            "equals" | "=" => 0x18,
            "leftbracket" | "[" => 0x21,
            "rightbracket" | "]" => 0x1e,
            "semicolon" | ";" => 0x29,
            "quote" | "'" => 0x27,
            "comma" | "," => 0x2b,
            "period" | "." => 0x2f,
            "slash" | "/" => 0x2c,
            "backslash" | "\\" => 0x2a,
            "backtick" | "grave" | "`" => 0x32,
            other => return Err(Error::Other(format!("unknown key: {other:?}"))),
        };
        Ok(k)
    }

    // Indexed by (c - 'a').
    const LETTER_KEYCODES: [u16; 26] = [
        0x00, 0x0b, 0x08, 0x02, 0x0e, 0x03, 0x05, 0x04, 0x22, 0x26, 0x28, 0x25, 0x2e, 0x2d, 0x1f,
        0x23, 0x0c, 0x0f, 0x01, 0x11, 0x20, 0x09, 0x0d, 0x07, 0x10, 0x06,
    ];
    // Indexed by digit 0..=9.
    const DIGIT_KEYCODES: [u16; 10] = [
        0x1d, 0x12, 0x13, 0x14, 0x15, 0x17, 0x16, 0x1a, 0x1c, 0x19,
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use std::path::PathBuf;

    fn fresh_session() -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "work-test-input-{}-{}",
            std::process::id(),
            chrono::Local::now().format("%Y%m%d%H%M%S%9f")
        ));
        crate::log::_reset();
        crate::log::start(&root).unwrap()
    }

    #[test]
    #[serial]
    fn log_only_all_verbs() {
        let dir = fresh_session();
        let mut env = LogOnly;
        env.left_click(10, 20).unwrap();
        env.right_click(30, 40).unwrap();
        env.middle_click(50, 60).unwrap();
        env.double_click(70, 80).unwrap();
        env.triple_click(90, 100).unwrap();
        env.left_click_drag(110, 120).unwrap();
        env.mouse_move(130, 140).unwrap();
        env.key(&["ctrl".into(), "c".into()]).unwrap();
        env.type_text("hi").unwrap();
        env.scroll(3).unwrap();
        env.hscroll(-2).unwrap();
        env.wait(0.5).unwrap();

        let text = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 12);
        for (i, expected_op) in [
            "left_click",
            "right_click",
            "middle_click",
            "double_click",
            "triple_click",
            "left_click_drag",
            "mouse_move",
            "key",
            "type_text",
            "scroll",
            "hscroll",
            "wait",
        ]
        .iter()
        .enumerate()
        {
            let ev: serde_json::Value = serde_json::from_str(lines[i]).unwrap();
            assert_eq!(ev["op"], *expected_op, "line {i}");
            assert_eq!(ev["kind"], "dispatch");
        }
    }

    #[test]
    #[serial]
    fn log_only_errors_without_session() {
        crate::log::_reset();
        let mut env = LogOnly;
        let r = env.left_click(1, 2);
        assert!(matches!(r, Err(crate::error::Error::NoSession)));
    }

    #[test]
    #[serial]
    fn wait_rejects_negative() {
        let _dir = fresh_session();
        let mut env = LogOnly;
        assert!(env.wait(-1.0).is_err());
        assert!(env.wait(f64::INFINITY).is_err());
        // Sanity: positive finite still accepted
        env.wait(0.0).unwrap();
    }
}
