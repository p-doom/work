//! Computer-use agent loop for Qwen3-VL.
//!
//! Run via the bundled app binary after `scripts/bundle.sh`:
//!     target/bundle/work.app/Contents/MacOS/work "your task here"
//!
//! Required env:
//!   MODEL_NAME
//!
//! Optional env:
//!   MODEL_ENDPOINT            default http://localhost:8000 (HPC port-forward)
//!   MODEL_API_KEY             bearer token if your endpoint wants one
//!   MODEL_FAMILY              qwen3vl (default; JSON tool_call wire format) or
//!                              qwen3.5 (XML-functional wire format, also used by
//!                              Qwen3-Coder). Explicit per-family parser; the
//!                              wrong-family choice errors loudly rather than
//!                              silently falling back to the other format.
//!   WORK_SESSIONS             where to write session dirs (default: ./sessions)
//!   WORK_MAX_TURNS            loop cap (default: 30)
//!   WORK_SETTLE_MS            ms to sleep between dispatch and next screenshot (default: 20)
//!   WORK_DUMP_PREPROCESSED=1  also save the exact image bytes sent to the model
//!                              at sessions/<ts>/preprocessed_<N>.jpg (debug)
//!   WORK_RESIZE_HEIGHT        if set, resize captured screenshot to this height
//!                              (preserving aspect) BEFORE family preprocess.
//!   WORK_TEMPERATURE          override server default for temperature
//!   WORK_TOP_P                override server default for top_p
//!   WORK_MAX_TOKENS           override max_tokens (default: 512)

#![allow(dead_code)]

mod action;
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

const DEFAULT_MAX_TOKENS: u32 = 512;

/// Which wire format the served model emits for tool calls. Each variant maps
/// to exactly one parser; there is no auto-detect, no inter-family fallback.
#[derive(Debug, Clone, Copy)]
enum Family {
    /// JSON-inside-`<tool_call>`. Matches Qwen3-VL's `computer_use` cookbook.
    Qwen3Vl,
    /// XML-functional-inside-`<tool_call>` per the Qwen3-Coder /
    /// Qwen3.5 official tool parser at
    /// `Qwen/Qwen3-Coder-480B-A35B-Instruct/qwen3coder_tool_parser.py`.
    Qwen3_5,
}

impl Family {
    fn from_env() -> anyhow::Result<Self> {
        let raw = env::var("MODEL_FAMILY").unwrap_or_else(|_| "qwen3vl".into());
        let key = raw
            .to_ascii_lowercase()
            .replace(['.', '_', '-'], "");
        match key.as_str() {
            "qwen3vl" | "qwen" | "qwen3" => Ok(Family::Qwen3Vl),
            "qwen35" | "qwen3coder" | "qwencoder" => Ok(Family::Qwen3_5),
            _ => Err(anyhow!(
                "MODEL_FAMILY={raw:?} not recognised; use qwen3vl or qwen3.5"
            )),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Family::Qwen3Vl => "qwen3vl",
            Family::Qwen3_5 => "qwen3.5",
        }
    }

    fn parse_response(
        &self,
        text: &str,
        screen_w: u32,
        screen_h: u32,
    ) -> error::Result<Option<action::Action>> {
        match self {
            Family::Qwen3Vl => qwen3vl::parse_response(text, screen_w, screen_h),
            Family::Qwen3_5 => qwen3vl::parse_response_xml(text, screen_w, screen_h),
        }
    }
}

fn capture_and_log(
    turn: u32,
    dump_preprocessed: bool,
    resize_height: Option<u32>,
) -> anyhow::Result<Vec<u8>> {
    let raw = screen::capture_jpeg()?;
    log::frame(&raw)?;
    let resized = match resize_height {
        Some(h) => screen::resize_jpeg_to_height(&raw, h)?,
        None => raw,
    };
    let (jpeg, dims) = qwen3vl::preprocess(
        &resized,
        qwen3vl::FACTOR,
        qwen3vl::MIN_PIXELS,
        qwen3vl::MAX_PIXELS,
    )?;
    log::event(serde_json::json!({
        "kind": "preprocess",
        "turn": turn,
        "resized_width": dims.width,
        "resized_height": dims.height,
        "jpeg_bytes": jpeg.len(),
        "pre_resize_height": resize_height,
    }))?;
    if dump_preprocessed {
        let session = log::session_dir()
            .ok_or_else(|| anyhow!("no session dir for preprocessed dump"))?;
        let rel = format!("preprocessed_{turn:08}.jpg");
        std::fs::write(session.join(&rel), &jpeg)?;
        log::event(serde_json::json!({
            "kind": "preprocessed_dump",
            "turn": turn,
            "path": rel,
        }))?;
    }
    Ok(jpeg)
}

fn main() -> anyhow::Result<()> {
    let task = env::args()
        .nth(1)
        .unwrap_or_else(|| "Describe this screen in one sentence.".to_string());

    let endpoint =
        env::var("MODEL_ENDPOINT").unwrap_or_else(|_| "http://localhost:8000".to_string());
    let model_name = env::var("MODEL_NAME").map_err(|_| anyhow!("MODEL_NAME not set"))?;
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
    let resize_height: Option<u32> = env::var("WORK_RESIZE_HEIGHT")
        .ok()
        .and_then(|s| s.parse().ok());

    let temperature: Option<f64> = env::var("WORK_TEMPERATURE")
        .ok()
        .and_then(|s| s.parse().ok());
    let top_p: Option<f64> = env::var("WORK_TOP_P").ok().and_then(|s| s.parse().ok());
    let max_tokens: u32 = env::var("WORK_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_TOKENS);

    let family = Family::from_env()?;

    let session_dir = log::start(&sessions_root)?;
    eprintln!("session:    {}", session_dir.display());
    eprintln!("endpoint:   {endpoint}");
    eprintln!("family:     {}", family.name());
    eprintln!("model:      {model_name}");
    eprintln!("task:       {task}");
    eprintln!("max_turns:  {max_turns}");
    eprintln!("max_tokens: {max_tokens}");
    eprintln!("settle_ms:  {}", settle.as_millis());
    eprintln!(
        "resize_h:  {}",
        match resize_height {
            Some(h) => format!(" {h} (preserving aspect)"),
            None => " (no resize, smart_resize only)".into(),
        }
    );
    eprintln!(
        "temperature:{}",
        match temperature {
            Some(t) => format!(" {t}"),
            None => " (server default)".into(),
        }
    );

    let (screen_w, screen_h) = screen::primary_display_size();
    eprintln!("display:    {screen_w}x{screen_h}");
    log::event(serde_json::json!({
        "kind": "display", "width": screen_w, "height": screen_h,
    }))?;
    log::event(serde_json::json!({
        "kind": "task",
        "text": task,
        "model": model_name,
        "family": family.name(),
        "endpoint": endpoint,
    }))?;

    let client = OpenAICompat::new(endpoint, auth, Duration::from_secs(300))?;
    screen::ensure_capture_permission()?;
    let mut os = RealOs::new()?;

    eprintln!("dump_preprocessed: {dump_preprocessed}");

    let mut steps: Vec<action::Step> = Vec::new();

    for turn in 0..max_turns {
        log::event(serde_json::json!({"kind": "turn_start", "turn": turn}))?;

        let current_image = capture_and_log(turn, dump_preprocessed, resize_height)?;
        let messages = qwen3vl::build_messages(&task, &steps, &current_image);
        let req = qwen3vl::build_request(&model_name, &messages, temperature, top_p, max_tokens);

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

        steps.push(action::Step {
            image: current_image,
            response_text: text.clone(),
        });

        let parsed = family.parse_response(&text, screen_w, screen_h)?;
        let Some(act) = parsed else {
            eprintln!("[turn {turn:>2}] no tool_call — ending loop");
            log::event(serde_json::json!({
                "kind": "end", "reason": "no_tool_call", "turn": turn,
            }))?;
            return Ok(());
        };
        eprintln!("[turn {turn:>2}] action: {act:?}");

        let outcome = action::execute(&act, &mut os)?;
        log::event(serde_json::json!({
            "kind": "outcome",
            "turn": turn,
            "outcome": format!("{outcome:?}"),
        }))?;

        match outcome {
            action::Outcome::Terminated { success, answer } => {
                eprintln!(
                    "[turn {turn:>2}] terminated (success={success}, answer={answer:?})"
                );
                return Ok(());
            }
            action::Outcome::Answered(answer) => {
                eprintln!("[turn {turn:>2}] answered: {answer}");
                return Ok(());
            }
            action::Outcome::Continue => {
                sleep(settle);
            }
        }
    }

    log::event(serde_json::json!({
        "kind": "end", "reason": "max_turns_reached", "max_turns": max_turns,
    }))?;
    Err(anyhow!(
        "max turns ({max_turns}) reached without terminate/answer"
    ))
}
