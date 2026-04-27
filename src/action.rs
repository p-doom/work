//! Family-agnostic action representation and dispatcher.
//!
//! Each model family (qwen3vl, kimi) parses its native model output into the
//! common [`Action`] enum and feeds it to [`execute`], which dispatches via
//! the [`Env`] trait. The action set is the union of what the supported
//! families emit; each family is free to use a subset.

use crate::error::{Error, Result};
use crate::input::Env;

#[derive(Debug, Clone)]
pub enum Action {
    LeftClick { x: i32, y: i32 },
    RightClick { x: i32, y: i32 },
    MiddleClick { x: i32, y: i32 },
    DoubleClick { x: i32, y: i32 },
    TripleClick { x: i32, y: i32 },
    /// Drag from current cursor to (x, y).
    LeftClickDrag { x: i32, y: i32 },
    MouseMove { x: i32, y: i32 },
    Type { text: String },
    /// Key combo: press in order, release in reverse.
    Key { keys: Vec<String> },
    /// Vertical scroll. Sign convention follows Qwen3-VL: positive = up.
    Scroll { pixels: i32 },
    HScroll { pixels: i32 },
    Wait { seconds: f64 },
    /// End-of-task signal. `answer` is populated by Kimi's
    /// `computer.terminate(status, answer=...)` when present; Qwen3-VL leaves it `None`.
    Terminate {
        success: bool,
        answer: Option<String>,
    },
    /// Qwen3-VL only. Kimi folds this into `Terminate { answer: Some(..) }`.
    Answer { text: String },
}

#[derive(Debug, Clone)]
pub enum Outcome {
    Continue,
    Terminated {
        success: bool,
        answer: Option<String>,
    },
    Answered(String),
}

pub fn execute<E: Env>(action: &Action, env: &mut E) -> Result<Outcome> {
    match action {
        Action::LeftClick { x, y } => {
            env.left_click(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::RightClick { x, y } => {
            env.right_click(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::MiddleClick { x, y } => {
            env.middle_click(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::DoubleClick { x, y } => {
            env.double_click(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::TripleClick { x, y } => {
            env.triple_click(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::LeftClickDrag { x, y } => {
            env.left_click_drag(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::MouseMove { x, y } => {
            env.mouse_move(*x, *y)?;
            Ok(Outcome::Continue)
        }
        Action::Type { text } => {
            env.type_text(text)?;
            Ok(Outcome::Continue)
        }
        Action::Key { keys } => {
            env.key(keys)?;
            Ok(Outcome::Continue)
        }
        Action::Scroll { pixels } => {
            env.scroll(*pixels)?;
            Ok(Outcome::Continue)
        }
        Action::HScroll { pixels } => {
            env.hscroll(*pixels)?;
            Ok(Outcome::Continue)
        }
        Action::Wait { seconds } => {
            env.wait(*seconds)?;
            Ok(Outcome::Continue)
        }
        Action::Terminate { success, answer } => Ok(Outcome::Terminated {
            success: *success,
            answer: answer.clone(),
        }),
        Action::Answer { text } => Ok(Outcome::Answered(text.clone())),
    }
}

/// One completed turn of the agent loop. Used as the per-family
/// `build_messages` input to reconstruct the conversation each turn.
#[derive(Debug, Clone)]
pub struct Step {
    /// JPEG (or PNG, family-dependent) bytes that were sent to the model
    /// as that turn's input.
    pub image: Vec<u8>,
    /// The assistant's full response text from that turn (raw, including
    /// any tool-call wrappers, thinking blocks, code fences, etc.).
    pub response_text: String,
}

/// Helper for parsers: error if a parameter is missing / wrong type.
pub fn missing(field: &str) -> Error {
    Error::Other(format!("missing or invalid field: {field}"))
}
