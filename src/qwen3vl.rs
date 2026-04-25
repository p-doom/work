//! Qwen3-VL `computer_use` format adapter.
//!
//! Matches the format in https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/computer_use.ipynb
//! verbatim: tool spec, `<tool_call>` parsing, 1000×1000 coordinate space, smart_resize math.
//!
//! This module is model-family-specific by design. When a second family enters
//! (Claude computer-use, Kimi, your eventual fine-tune), add a sibling module
//! rather than branching inside this one.

use crate::error::{Error, Result};
use crate::input::Env;
use serde_json::{json, Value};

pub const FACTOR: u32 = 32;
pub const MIN_PIXELS: u32 = 3136;
pub const MAX_PIXELS: u32 = 12_845_056;
pub const MODEL_COORD_SPACE: u32 = 1000;
/// Upper bound on aspect ratio; beyond this, smart_resize rejects the input
/// to avoid degenerate resizes. Matches the transformers reference.
pub const MAX_ASPECT_RATIO: u32 = 200;

/// The tool spec passed as an entry in the `tools` array of the chat request.
/// Verbatim from the cookbook.
pub fn tool_spec() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "computer_use",
            "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\n* The screen's resolution is 1000x1000.\n* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\n* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges.",
            "parameters": {
                "properties": {
                    "action": {
                        "description": "The action to perform. The available actions are:\n* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.\n* `type`: Type a string of text on the keyboard.\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.\n* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\n* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.\n* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.\n* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.\n* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen (simulated as double-click since it's the closest action).\n* `scroll`: Performs a scroll of the mouse scroll wheel.\n* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).\n* `wait`: Wait specified seconds for the change to happen.\n* `terminate`: Terminate the current task and report its completion status.\n* `answer`: Answer a question.",
                        "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", "right_click", "middle_click", "double_click", "triple_click", "scroll", "hscroll", "wait", "terminate", "answer"],
                        "type": "string"
                    },
                    "keys": {"description": "Required only by `action=key`.", "type": "array"},
                    "text": {"description": "Required only by `action=type` and `action=answer`.", "type": "string"},
                    "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to.", "type": "array"},
                    "pixels": {"description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`.", "type": "number"},
                    "time": {"description": "The seconds to wait. Required only by `action=wait`.", "type": "number"},
                    "status": {"description": "The status of the task. Required only by `action=terminate`.", "type": "string", "enum": ["success", "failure"]}
                },
                "required": ["action"],
                "type": "object"
            }
        }
    })
}

// ---- smart_resize ------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resized {
    pub height: u32,
    pub width: u32,
}

fn round_by_factor(x: f64, factor: u32) -> u32 {
    let f = factor as f64;
    ((x / f).round() as u32) * factor
}

fn ceil_by_factor(x: f64, factor: u32) -> u32 {
    let f = factor as f64;
    ((x / f).ceil() as u32) * factor
}

fn floor_by_factor(x: f64, factor: u32) -> u32 {
    let f = factor as f64;
    ((x / f).floor() as u32) * factor
}

/// Compute target dimensions per the transformers `smart_resize` reference.
/// All parameters are explicit — no hidden defaults. Errors on degenerate
/// inputs rather than silently clamping.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<Resized> {
    if height == 0 || width == 0 {
        return Err(Error::Other("smart_resize: zero dimension".into()));
    }
    if height < factor || width < factor {
        return Err(Error::Other(format!(
            "smart_resize: dim < factor ({height}x{width}, factor={factor})"
        )));
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > MAX_ASPECT_RATIO as f64 {
        return Err(Error::Other(format!(
            "smart_resize: aspect ratio {ratio:.1} exceeds {MAX_ASPECT_RATIO}"
        )));
    }

    let mut h_bar = round_by_factor(height as f64, factor);
    let mut w_bar = round_by_factor(width as f64, factor);

    if h_bar * w_bar > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = floor_by_factor(height as f64 / beta, factor);
        w_bar = floor_by_factor(width as f64 / beta, factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = ceil_by_factor(height as f64 * beta, factor);
        w_bar = ceil_by_factor(width as f64 * beta, factor);
    }

    Ok(Resized {
        height: h_bar,
        width: w_bar,
    })
}

/// JPEG quality used when re-encoding after smart_resize. 90 matches the
/// quality level used in the HF image processor defaults closely enough for
/// research purposes without being so high as to inflate payload size.
pub const JPEG_QUALITY: u8 = 90;

/// Decode the input JPEG, compute smart_resize target dimensions, resize with
/// Lanczos3, re-encode as JPEG. Returns the new JPEG bytes and the target
/// dimensions. No hidden defaults — caller passes factor / min / max explicitly.
pub fn preprocess(
    jpeg: &[u8],
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(Vec<u8>, Resized)> {
    let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .map_err(|e| Error::Other(format!("jpeg decode: {e}")))?;
    let (w, h) = (img.width(), img.height());
    let target = smart_resize(h, w, factor, min_pixels, max_pixels)?;
    let resized = img.resize_exact(target.width, target.height, image::imageops::FilterType::Lanczos3);
    let mut out = Vec::with_capacity(jpeg.len());
    {
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
        enc.encode_image(&resized)
            .map_err(|e| Error::Other(format!("jpeg encode: {e}")))?;
    }
    Ok((out, target))
}

// ---- coordinate remapping ----------------------------------------------------

/// Convert model-space (0..MODEL_COORD_SPACE) → absolute screen pixels.
pub fn remap(model_x: f64, model_y: f64, screen_width: u32, screen_height: u32) -> (i32, i32) {
    let x = model_x / MODEL_COORD_SPACE as f64 * screen_width as f64;
    let y = model_y / MODEL_COORD_SPACE as f64 * screen_height as f64;
    (x.round() as i32, y.round() as i32)
}

// ---- tool_call parsing -------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

/// Extract one `<tool_call>{...}</tool_call>` from raw model text. Returns
/// `None` if no tag is found; returns `Err` if the tag is present but malformed.
pub fn parse_tool_call(text: &str) -> Result<Option<ToolCall>> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let Some(open_at) = text.find(OPEN) else {
        return Ok(None);
    };
    let after_open = open_at + OPEN.len();
    let close_at = text[after_open..]
        .find(CLOSE)
        .ok_or_else(|| Error::Other("tool_call: opening tag without closing".into()))?
        + after_open;
    let inner = text[after_open..close_at].trim();
    let parsed: Value = serde_json::from_str(inner)
        .map_err(|e| Error::Other(format!("tool_call: invalid JSON ({e})")))?;
    let name = parsed
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::Other("tool_call: missing 'name'".into()))?
        .to_string();
    let arguments = parsed
        .get("arguments")
        .cloned()
        .ok_or_else(|| Error::Other("tool_call: missing 'arguments'".into()))?;
    Ok(Some(ToolCall { name, arguments }))
}

// ---- execution ---------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum Outcome {
    Continue,
    Terminated { success: bool },
    Answered(String),
}

/// Dispatch a parsed tool call. Coordinates arrive in 0..1000 model space and
/// are remapped to `(screen_width, screen_height)` before calling `env`.
pub fn execute<E: Env>(
    call: &ToolCall,
    screen_width: u32,
    screen_height: u32,
    env: &mut E,
) -> Result<Outcome> {
    if call.name != "computer_use" {
        return Err(Error::Other(format!("unexpected tool: {}", call.name)));
    }
    let args = &call.arguments;
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::Other("execute: missing 'action'".into()))?;

    match action {
        "left_click" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.left_click(x, y)?;
            Ok(Outcome::Continue)
        }
        "right_click" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.right_click(x, y)?;
            Ok(Outcome::Continue)
        }
        "middle_click" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.middle_click(x, y)?;
            Ok(Outcome::Continue)
        }
        "double_click" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.double_click(x, y)?;
            Ok(Outcome::Continue)
        }
        "triple_click" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.triple_click(x, y)?;
            Ok(Outcome::Continue)
        }
        "left_click_drag" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.left_click_drag(x, y)?;
            Ok(Outcome::Continue)
        }
        "mouse_move" => {
            let (x, y) = require_coord(args, screen_width, screen_height)?;
            env.mouse_move(x, y)?;
            Ok(Outcome::Continue)
        }
        "key" => {
            let keys = args
                .get("keys")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::Other("key: missing 'keys' array".into()))?;
            let collected: Vec<String> = keys
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|s| s.to_string())
                        .ok_or_else(|| Error::Other("key: non-string in 'keys'".into()))
                })
                .collect::<Result<_>>()?;
            env.key(&collected)?;
            Ok(Outcome::Continue)
        }
        "type" => {
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| Error::Other("type: missing 'text'".into()))?;
            env.type_text(text)?;
            Ok(Outcome::Continue)
        }
        "scroll" => {
            let px = args
                .get("pixels")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| Error::Other("scroll: missing 'pixels'".into()))?;
            env.scroll(px as i32)?;
            Ok(Outcome::Continue)
        }
        "hscroll" => {
            let px = args
                .get("pixels")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| Error::Other("hscroll: missing 'pixels'".into()))?;
            env.hscroll(px as i32)?;
            Ok(Outcome::Continue)
        }
        "wait" => {
            let t = args
                .get("time")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| Error::Other("wait: missing 'time'".into()))?;
            env.wait(t)?;
            Ok(Outcome::Continue)
        }
        "terminate" => {
            let status = args
                .get("status")
                .and_then(|v| v.as_str())
                .ok_or_else(|| Error::Other("terminate: missing 'status'".into()))?;
            let success = match status {
                "success" => true,
                "failure" => false,
                other => {
                    return Err(Error::Other(format!(
                        "terminate: bad status {other:?}, expected success|failure"
                    )))
                }
            };
            Ok(Outcome::Terminated { success })
        }
        "answer" => {
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| Error::Other("answer: missing 'text'".into()))?
                .to_string();
            Ok(Outcome::Answered(text))
        }
        other => Err(Error::Other(format!("unknown action: {other:?}"))),
    }
}

fn require_coord(args: &Value, screen_w: u32, screen_h: u32) -> Result<(i32, i32)> {
    let arr = args
        .get("coordinate")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::Other("missing 'coordinate'".into()))?;
    if arr.len() != 2 {
        return Err(Error::Other(format!(
            "coordinate must be [x, y], got {} elements",
            arr.len()
        )));
    }
    let mx = arr[0]
        .as_f64()
        .ok_or_else(|| Error::Other("coordinate[0] not a number".into()))?;
    let my = arr[1]
        .as_f64()
        .ok_or_else(|| Error::Other("coordinate[1] not a number".into()))?;
    Ok(remap(mx, my, screen_w, screen_h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::LogOnly;
    use serial_test::serial;

    #[test]
    fn smart_resize_no_op_when_in_range() {
        // 640x480 = 307200 pixels, within [3136, 12845056]; factor-32 aligned.
        let r = smart_resize(480, 640, 32, MIN_PIXELS, MAX_PIXELS).unwrap();
        assert_eq!(r, Resized { height: 480, width: 640 });
    }

    #[test]
    fn smart_resize_rounds_to_factor() {
        let r = smart_resize(481, 641, 32, MIN_PIXELS, MAX_PIXELS).unwrap();
        // 481→rounds to nearest multiple of 32: 32*15=480, 32*16=512. 481/32=15.03 → 15.
        assert_eq!(r.height % 32, 0);
        assert_eq!(r.width % 32, 0);
    }

    #[test]
    fn smart_resize_scales_down_over_max() {
        // Simulate a 4K screenshot: 2160x3840 = ~8.3Mpx → below 12.8Mpx max, OK.
        let r = smart_resize(2160, 3840, 32, MIN_PIXELS, MAX_PIXELS).unwrap();
        assert!(r.height * r.width <= MAX_PIXELS);

        // Very large: 6000x10000 = 60Mpx → must scale down.
        let r = smart_resize(6000, 10000, 32, MIN_PIXELS, MAX_PIXELS).unwrap();
        assert!(r.height * r.width <= MAX_PIXELS);
        assert_eq!(r.height % 32, 0);
        assert_eq!(r.width % 32, 0);
    }

    #[test]
    fn smart_resize_scales_up_under_min() {
        // 32x32 = 1024 px < 3136 min.
        let r = smart_resize(32, 32, 32, MIN_PIXELS, MAX_PIXELS).unwrap();
        assert!(r.height * r.width >= MIN_PIXELS);
        assert_eq!(r.height % 32, 0);
        assert_eq!(r.width % 32, 0);
    }

    #[test]
    fn smart_resize_rejects_degenerate() {
        assert!(smart_resize(0, 100, 32, MIN_PIXELS, MAX_PIXELS).is_err());
        assert!(smart_resize(100, 0, 32, MIN_PIXELS, MAX_PIXELS).is_err());
        assert!(smart_resize(16, 100, 32, MIN_PIXELS, MAX_PIXELS).is_err()); // < factor
        assert!(smart_resize(100, 50_000, 32, MIN_PIXELS, MAX_PIXELS).is_err()); // aspect
    }

    #[test]
    fn remap_scales_correctly() {
        assert_eq!(remap(0.0, 0.0, 1920, 1080), (0, 0));
        assert_eq!(remap(1000.0, 1000.0, 1920, 1080), (1920, 1080));
        assert_eq!(remap(500.0, 500.0, 1920, 1080), (960, 540));
        assert_eq!(remap(250.0, 750.0, 1000, 1000), (250, 750));
    }

    #[test]
    fn parse_tool_call_happy_path() {
        let text = r#"Some reasoning.
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}
</tool_call>
trailing"#;
        let call = parse_tool_call(text).unwrap().unwrap();
        assert_eq!(call.name, "computer_use");
        assert_eq!(call.arguments["action"], "left_click");
        assert_eq!(call.arguments["coordinate"], json!([500, 500]));
    }

    #[test]
    fn parse_tool_call_none_when_absent() {
        let r = parse_tool_call("no tags here").unwrap();
        assert!(r.is_none());
    }

    #[test]
    fn parse_tool_call_unclosed_errors() {
        let r = parse_tool_call("<tool_call>partial");
        assert!(r.is_err());
    }

    #[test]
    fn parse_tool_call_bad_json_errors() {
        let r = parse_tool_call("<tool_call>{not json}</tool_call>");
        assert!(r.is_err());
    }

    #[test]
    fn parse_tool_call_missing_name_errors() {
        let r = parse_tool_call(r#"<tool_call>{"arguments": {}}</tool_call>"#);
        assert!(r.is_err());
    }

    fn fresh_session() -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "work-test-qwen3vl-{}-{}",
            std::process::id(),
            chrono::Local::now().format("%Y%m%d%H%M%S%9f")
        ));
        crate::log::_reset();
        crate::log::start(&root).unwrap()
    }

    #[test]
    #[serial]
    fn execute_left_click_maps_coords() {
        let dir = fresh_session();
        let call = ToolCall {
            name: "computer_use".into(),
            arguments: json!({"action": "left_click", "coordinate": [500, 500]}),
        };
        let mut env = LogOnly;
        let out = execute(&call, 1920, 1080, &mut env).unwrap();
        assert!(matches!(out, Outcome::Continue));
        let events = std::fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let ev: serde_json::Value = serde_json::from_str(events.trim()).unwrap();
        assert_eq!(ev["op"], "left_click");
        assert_eq!(ev["x"], 960);
        assert_eq!(ev["y"], 540);
    }

    #[test]
    #[serial]
    fn execute_terminate_returns_outcome() {
        let _dir = fresh_session();
        let call = ToolCall {
            name: "computer_use".into(),
            arguments: json!({"action": "terminate", "status": "success"}),
        };
        let mut env = LogOnly;
        let out = execute(&call, 1000, 1000, &mut env).unwrap();
        assert!(matches!(out, Outcome::Terminated { success: true }));
    }

    #[test]
    #[serial]
    fn execute_answer_returns_outcome() {
        let _dir = fresh_session();
        let call = ToolCall {
            name: "computer_use".into(),
            arguments: json!({"action": "answer", "text": "Paris"}),
        };
        let mut env = LogOnly;
        let out = execute(&call, 1000, 1000, &mut env).unwrap();
        match out {
            Outcome::Answered(s) => assert_eq!(s, "Paris"),
            _ => panic!("wrong outcome"),
        }
    }

    #[test]
    #[serial]
    fn execute_unknown_action_errors() {
        let _dir = fresh_session();
        let call = ToolCall {
            name: "computer_use".into(),
            arguments: json!({"action": "teleport"}),
        };
        let mut env = LogOnly;
        assert!(execute(&call, 1000, 1000, &mut env).is_err());
    }

    #[test]
    #[serial]
    fn execute_wrong_tool_errors() {
        let _dir = fresh_session();
        let call = ToolCall {
            name: "shell".into(),
            arguments: json!({}),
        };
        let mut env = LogOnly;
        assert!(execute(&call, 1000, 1000, &mut env).is_err());
    }

    #[test]
    #[serial]
    fn execute_missing_coord_errors() {
        let _dir = fresh_session();
        let call = ToolCall {
            name: "computer_use".into(),
            arguments: json!({"action": "left_click"}),
        };
        let mut env = LogOnly;
        assert!(execute(&call, 1000, 1000, &mut env).is_err());
    }

    fn build_test_jpeg(width: u32, height: u32) -> Vec<u8> {
        let buf = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let mut out = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
        enc.encode_image(&image::DynamicImage::ImageRgb8(buf)).unwrap();
        out
    }

    #[test]
    fn preprocess_1920x1080_matches_smart_resize() {
        let jpeg = build_test_jpeg(1920, 1080);
        let (out, resized) = preprocess(&jpeg, FACTOR, MIN_PIXELS, MAX_PIXELS).unwrap();
        // 1920/32 = 60 (exact), 1080/32 = 33.75 → rounds to 34*32 = 1088.
        assert_eq!(resized, Resized { height: 1088, width: 1920 });
        // Output is valid JPEG with those exact dims.
        let decoded = image::load_from_memory_with_format(&out, image::ImageFormat::Jpeg).unwrap();
        assert_eq!(decoded.width(), 1920);
        assert_eq!(decoded.height(), 1088);
    }

    #[test]
    fn preprocess_rejects_non_jpeg() {
        let r = preprocess(b"not a jpeg", FACTOR, MIN_PIXELS, MAX_PIXELS);
        assert!(r.is_err());
    }

    #[test]
    fn preprocess_scales_up_tiny() {
        let jpeg = build_test_jpeg(64, 64);
        let (_out, resized) = preprocess(&jpeg, FACTOR, MIN_PIXELS, MAX_PIXELS).unwrap();
        // 64x64 = 4096 > MIN_PIXELS (3136), so stays at 64x64 (both factor-aligned).
        assert_eq!(resized, Resized { height: 64, width: 64 });
    }

    #[test]
    fn tool_spec_has_required_shape() {
        let s = tool_spec();
        assert_eq!(s["type"], "function");
        assert_eq!(s["function"]["name"], "computer_use");
        let actions = s["function"]["parameters"]["properties"]["action"]["enum"]
            .as_array()
            .unwrap();
        for verb in [
            "left_click",
            "right_click",
            "middle_click",
            "double_click",
            "triple_click",
            "left_click_drag",
            "mouse_move",
            "key",
            "type",
            "scroll",
            "hscroll",
            "wait",
            "terminate",
            "answer",
        ] {
            assert!(
                actions.iter().any(|v| v == verb),
                "missing action: {verb}"
            );
        }
    }
}
