//! Computer-use agent loop: screenshot → Qwen3-VL tool call → OS dispatch →
//! new screenshot → next turn. Continues until the model emits `terminate`,
//! `answer`, no tool_call at all, or the max-turns cap is hit.
//!
//! Run via the bundled app binary after `scripts/bundle.sh`:
//!     target/bundle/work.app/Contents/MacOS/work "your task here"
//!
//! Required env:
//!   MODEL_ENDPOINT
//!   MODEL_NAME
//!
//! Optional env:
//!   MODEL_API_KEY             bearer token if your endpoint wants one
//!   WORK_SESSIONS             where to write session dirs (default: ./sessions)
//!   WORK_MAX_TURNS            loop cap (default: 30)
//!   WORK_SETTLE_MS            ms to sleep between dispatch and next screenshot (default: 20)
//!   WORK_DUMP_PREPROCESSED=1  also save the exact JPEG bytes sent to the model
//!                              at sessions/<ts>/preprocessed_<N>.jpg (debug)

#![allow(dead_code)]

mod error;
mod input;
mod log;
mod model;
mod qwen3vl;
mod screen;

use anyhow::anyhow;
use input::RealOs;
use model::{Auth, OpenAICompat, Provider};
use std::env;
use std::path::PathBuf;
use std::thread::sleep;
use std::time::{Duration, Instant};

fn capture_and_log(turn: u32, dump_preprocessed: bool) -> anyhow::Result<(Vec<u8>, qwen3vl::Resized)> {
    let raw = screen::capture_jpeg()?;
    log::frame(&raw)?;
    let (jpeg, resized) = qwen3vl::preprocess(
        &raw,
        qwen3vl::FACTOR,
        qwen3vl::MIN_PIXELS,
        qwen3vl::MAX_PIXELS,
    )?;
    log::event(serde_json::json!({
        "kind": "preprocess",
        "turn": turn,
        "resized_width": resized.width,
        "resized_height": resized.height,
        "jpeg_bytes": jpeg.len(),
    }))?;
    if dump_preprocessed {
        let session = log::session_dir()
            .ok_or_else(|| anyhow!("no session dir for preprocessed dump"))?;
        let path = session.join(format!("preprocessed_{:08}.jpg", turn));
        std::fs::write(&path, &jpeg)?;
        log::event(serde_json::json!({
            "kind": "preprocessed_dump",
            "turn": turn,
            "path": format!("preprocessed_{:08}.jpg", turn),
        }))?;
    }
    Ok((jpeg, resized))
}

fn main() -> anyhow::Result<()> {
    let task = env::args()
        .nth(1)
        .unwrap_or_else(|| "Describe this screen in one sentence.".to_string());

    let endpoint = env::var("MODEL_ENDPOINT")
        .map_err(|_| anyhow!("MODEL_ENDPOINT not set"))?;
    let model_name = env::var("MODEL_NAME")
        .map_err(|_| anyhow!("MODEL_NAME not set"))?;
    let auth = match env::var("MODEL_API_KEY") {
        Ok(k) => Auth::Bearer(k),
        Err(_) => Auth::None,
    };

    let sessions_root: PathBuf = env::var("WORK_SESSIONS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("sessions"));

    let max_turns: u32 = env::var("WORK_MAX_TURNS")
        .map_err(|_| ())
        .and_then(|s| s.parse().map_err(|_| ()))
        .unwrap_or(30);
    let settle = Duration::from_millis(
        env::var("WORK_SETTLE_MS")
            .map_err(|_| ())
            .and_then(|s| s.parse().map_err(|_| ()))
            .unwrap_or(20),
    );
    let dump_preprocessed = env::var("WORK_DUMP_PREPROCESSED").is_ok();

    let session_dir = log::start(&sessions_root)?;
    eprintln!("session:    {}", session_dir.display());
    eprintln!("task:       {task}");
    eprintln!("max_turns:  {max_turns}");
    eprintln!("settle_ms:  {}", settle.as_millis());

    let (screen_w, screen_h) = screen::primary_display_size();
    eprintln!("display:    {screen_w}x{screen_h}");
    log::event(serde_json::json!({
        "kind": "display", "width": screen_w, "height": screen_h,
    }))?;
    log::event(serde_json::json!({"kind": "task", "text": task}))?;

    let client = OpenAICompat::new(endpoint, auth, Duration::from_secs(300))?;
    // Permission preflights — fail loud at startup if either isn't granted,
    // rather than silently dropping events / capturing blank screens.
    screen::ensure_capture_permission()?;
    let mut os = RealOs::new()?;

    eprintln!("dump_preprocessed: {dump_preprocessed}");

    // Turn 0: initial screenshot becomes the first user message alongside the task.
    let (jpeg0, _r0) = capture_and_log(0, dump_preprocessed)?;
    let mut messages = vec![
        model::system("You are a helpful assistant."),
        model::user_image_and_text(&jpeg0, &task),
    ];

    for turn in 0..max_turns {
        log::event(serde_json::json!({"kind": "turn_start", "turn": turn}))?;

        let req = serde_json::json!({
            "model": model_name,
            "messages": messages,
            "tools": [qwen3vl::tool_spec()],
            "max_tokens": 512,
            "temperature": 0.0,
        });
        let t0 = Instant::now();
        let resp = client.chat(&req)?;
        let latency_ms = t0.elapsed().as_millis() as u64;
        let text = model::extract_text(&resp)
            .ok_or_else(|| anyhow!("turn {turn}: no content in response"))?
            .to_string();
        eprintln!("[turn {turn:>2}] model ({latency_ms}ms): {text}");
        log::event(serde_json::json!({
            "kind": "model_output",
            "turn": turn,
            "latency_ms": latency_ms,
            "text": text,
            "usage": resp.get("usage").cloned(),
        }))?;

        // Record assistant turn in history verbatim so subsequent model calls
        // see the full conversation including its prior tool calls.
        messages.push(serde_json::json!({"role": "assistant", "content": text}));

        let Some(call) = qwen3vl::parse_tool_call(&text)? else {
            // Model emitted no tool call → treat as end of task. Log and exit.
            eprintln!("[turn {turn:>2}] no tool_call — ending loop");
            log::event(serde_json::json!({"kind": "end", "reason": "no_tool_call", "turn": turn}))?;
            return Ok(());
        };
        eprintln!("[turn {turn:>2}] action: {}", call.arguments);

        let outcome = qwen3vl::execute(&call, screen_w, screen_h, &mut os)?;
        log::event(serde_json::json!({
            "kind": "outcome",
            "turn": turn,
            "outcome": format!("{outcome:?}"),
        }))?;

        match outcome {
            qwen3vl::Outcome::Terminated { success } => {
                eprintln!("[turn {turn:>2}] terminated (success={success})");
                return Ok(());
            }
            qwen3vl::Outcome::Answered(answer) => {
                eprintln!("[turn {turn:>2}] answered: {answer}");
                return Ok(());
            }
            qwen3vl::Outcome::Continue => {
                sleep(settle);
                let (jpeg, _resized) = capture_and_log(turn + 1, dump_preprocessed)?;
                // Feed the post-action screenshot as a user turn. Minimal text
                // keeps the model focused on the image.
                messages.push(model::user_image_and_text(&jpeg, ""));
            }
        }
    }

    log::event(serde_json::json!({
        "kind": "end", "reason": "max_turns_reached", "max_turns": max_turns,
    }))?;
    Err(anyhow!("max turns ({max_turns}) reached without terminate/answer"))
}
