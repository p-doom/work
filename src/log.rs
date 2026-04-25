//! Per-session trajectory writer.
//!
//! One session per process. Call [`start`] once, then [`event`] and [`frame`].
//! Writes to `<root>/<timestamp>/events.jsonl` and `<root>/<timestamp>/frames/NNNNNNNN.jpg`.
//!
//! Every event gets a `t_ns` field (nanoseconds since `start`) injected automatically.
//! Every frame emits a corresponding `{"kind": "frame", "path": ...}` event.

use crate::error::{Error, Result};
use serde_json::Value;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

static STATE: Mutex<Option<State>> = Mutex::new(None);

struct State {
    dir: PathBuf,
    events_path: PathBuf,
    start: Instant,
    frame_counter: u64,
}

/// Create a fresh session under `root` and mark it active for this process.
/// Returns the absolute path to the session directory.
pub fn start(root: impl AsRef<Path>) -> Result<PathBuf> {
    let timestamp = chrono::Local::now().format("%Y%m%d_%H%M%S_%3f").to_string();
    let dir = root.as_ref().join(timestamp);
    std::fs::create_dir_all(dir.join("frames"))?;
    let events_path = dir.join("events.jsonl");
    File::create(&events_path)?;
    let mut state = STATE.lock().unwrap();
    *state = Some(State {
        dir: dir.clone(),
        events_path,
        start: Instant::now(),
        frame_counter: 0,
    });
    Ok(dir)
}

/// Append one JSON event to the active session's log. A `t_ns` field is injected
/// if the event is a JSON object.
pub fn event(mut value: Value) -> Result<()> {
    let state_guard = STATE.lock().unwrap();
    let state = state_guard.as_ref().ok_or(Error::NoSession)?;
    let t_ns = state.start.elapsed().as_nanos() as u64;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("t_ns".to_string(), Value::from(t_ns));
    }
    let mut f = OpenOptions::new().append(true).open(&state.events_path)?;
    writeln!(f, "{}", serde_json::to_string(&value)?)?;
    Ok(())
}

/// Write JPEG bytes as `frames/NNNNNNNN.jpg` and emit a corresponding frame event.
/// Returns the filename (not the full path).
pub fn frame(jpeg: &[u8]) -> Result<String> {
    let (name, frame_path_rel) = {
        let mut state_guard = STATE.lock().unwrap();
        let state = state_guard.as_mut().ok_or(Error::NoSession)?;
        let name = format!("{:08}.jpg", state.frame_counter);
        state.frame_counter += 1;
        let full = state.dir.join("frames").join(&name);
        std::fs::write(&full, jpeg)?;
        (name.clone(), format!("frames/{}", name))
    };
    event(serde_json::json!({"kind": "frame", "path": frame_path_rel}))?;
    Ok(name)
}

/// Absolute path to the active session directory, if any.
pub fn session_dir() -> Option<PathBuf> {
    STATE.lock().unwrap().as_ref().map(|s| s.dir.clone())
}

/// Test-only: drop the active session. Use between tests that call `start`.
#[doc(hidden)]
pub fn _reset() {
    *STATE.lock().unwrap() = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    fn fresh_root() -> PathBuf {
        std::env::temp_dir().join(format!(
            "work-test-log-{}-{}",
            std::process::id(),
            chrono::Local::now().format("%Y%m%d%H%M%S%9f")
        ))
    }

    #[test]
    #[serial]
    fn start_creates_dir_and_empty_events() {
        _reset();
        let dir = start(fresh_root()).unwrap();
        assert!(dir.exists());
        assert!(dir.join("frames").exists());
        let events = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        assert_eq!(events, "");
    }

    #[test]
    #[serial]
    fn event_appends_with_t_ns() {
        _reset();
        let dir = start(fresh_root()).unwrap();
        event(serde_json::json!({"kind": "hello", "payload": 42})).unwrap();
        event(serde_json::json!({"kind": "world"})).unwrap();
        let text = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let first: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first["kind"], "hello");
        assert_eq!(first["payload"], 42);
        assert!(first["t_ns"].is_number());
        let second: Value = serde_json::from_str(lines[1]).unwrap();
        assert!(second["t_ns"].as_u64().unwrap() >= first["t_ns"].as_u64().unwrap());
    }

    #[test]
    #[serial]
    fn frame_writes_file_and_emits_event() {
        _reset();
        let dir = start(fresh_root()).unwrap();
        let fake_jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x01, 0x02];
        let name = frame(&fake_jpeg).unwrap();
        assert_eq!(name, "00000000.jpg");

        let written = std::fs::read(dir.join("frames").join(&name)).unwrap();
        assert_eq!(written, fake_jpeg);

        let text = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let ev: Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(ev["kind"], "frame");
        assert_eq!(ev["path"], "frames/00000000.jpg");

        let name2 = frame(&fake_jpeg).unwrap();
        assert_eq!(name2, "00000001.jpg");
    }

    #[test]
    #[serial]
    fn event_without_session_errors() {
        _reset();
        let r = event(serde_json::json!({"kind": "ghost"}));
        assert!(r.is_err());
    }
}
