//! OpenAI-compatible chat completions client.
//!
//! The request is a raw [`serde_json::Value`] — experiments construct whatever
//! shape the server expects. Helpers for common patterns live at the bottom.
//!
//! Nothing silently reads env vars, nothing defaults an endpoint, nothing
//! normalises caller input. Every parameter is explicit at construction.

use crate::error::{Error, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use std::time::Duration;

pub trait Provider {
    fn chat(&self, request: &Value) -> Result<Value>;
}

#[derive(Debug, Clone)]
pub enum Auth {
    None,
    Bearer(String),
}

pub struct OpenAICompat {
    endpoint: String,
    auth: Auth,
    client: reqwest::blocking::Client,
}

impl OpenAICompat {
    /// `endpoint` must NOT have a trailing slash. `auth` is explicit — either
    /// `Auth::None` or `Auth::Bearer(token)` read by the caller.
    pub fn new(endpoint: String, auth: Auth, timeout: Duration) -> Result<Self> {
        if endpoint.ends_with('/') {
            return Err(Error::Other(format!(
                "endpoint must not end with '/': {endpoint}"
            )));
        }
        if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
            return Err(Error::Other(format!(
                "endpoint must start with http:// or https://: {endpoint}"
            )));
        }
        let client = reqwest::blocking::Client::builder()
            .timeout(timeout)
            .build()?;
        Ok(Self {
            endpoint,
            auth,
            client,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl Provider for OpenAICompat {
    fn chat(&self, request: &Value) -> Result<Value> {
        let url = format!("{}/v1/chat/completions", self.endpoint);
        let mut req = self.client.post(&url).json(request);
        if let Auth::Bearer(token) = &self.auth {
            req = req.bearer_auth(token);
        }
        let resp = req.send()?;
        let status = resp.status();
        let body = resp.text()?;
        if !status.is_success() {
            return Err(Error::Other(format!("HTTP {status}: {body}")));
        }
        Ok(serde_json::from_str(&body)?)
    }
}

// ---- message builders --------------------------------------------------------

pub fn jpeg_data_url(jpeg: &[u8]) -> String {
    format!("data:image/jpeg;base64,{}", STANDARD.encode(jpeg))
}

pub fn system(text: impl Into<String>) -> Value {
    json!({"role": "system", "content": text.into()})
}

pub fn user_text(text: impl Into<String>) -> Value {
    json!({"role": "user", "content": text.into()})
}

pub fn user_image_and_text(jpeg: &[u8], text: &str) -> Value {
    json!({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": jpeg_data_url(jpeg)}},
            {"type": "text", "text": text},
        ]
    })
}

// ---- response extraction -----------------------------------------------------

/// Pull `choices[0].message.content` out of a chat completion response.
pub fn extract_text(response: &Value) -> Option<&str> {
    response
        .get("choices")?
        .get(0)?
        .get("message")?
        .get("content")?
        .as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_url_has_prefix_and_encodes() {
        let url = jpeg_data_url(&[0xff, 0xd8, 0xff, 0xe0]);
        let prefix = "data:image/jpeg;base64,";
        assert!(url.starts_with(prefix));
        assert_eq!(&url[prefix.len()..], "/9j/4A==");
    }

    #[test]
    fn builders_shape() {
        let s = system("be brief");
        assert_eq!(s["role"], "system");
        assert_eq!(s["content"], "be brief");

        let u = user_text("hi");
        assert_eq!(u["role"], "user");
        assert_eq!(u["content"], "hi");

        let m = user_image_and_text(&[0xff, 0xd8], "describe");
        assert_eq!(m["role"], "user");
        assert_eq!(m["content"][0]["type"], "image_url");
        assert_eq!(m["content"][1]["type"], "text");
        assert_eq!(m["content"][1]["text"], "describe");
    }

    #[test]
    fn extract_text_works() {
        let resp = json!({
            "choices": [{"message": {"role": "assistant", "content": "hello"}}]
        });
        assert_eq!(extract_text(&resp), Some("hello"));

        let empty = json!({});
        assert_eq!(extract_text(&empty), None);
    }

    #[test]
    fn trailing_slash_rejected() {
        let e = OpenAICompat::new(
            "http://localhost:8000/".to_string(),
            Auth::None,
            Duration::from_secs(1),
        );
        assert!(e.is_err());
    }

    #[test]
    fn missing_scheme_rejected() {
        let e = OpenAICompat::new(
            "localhost:8000".to_string(),
            Auth::None,
            Duration::from_secs(1),
        );
        assert!(e.is_err());
    }

    // ---- live endpoint tests (ignored unless MODEL_ENDPOINT + MODEL_NAME set) ----

    fn live_client() -> OpenAICompat {
        let endpoint = std::env::var("MODEL_ENDPOINT").expect("MODEL_ENDPOINT");
        let auth = match std::env::var("MODEL_API_KEY") {
            Ok(k) => Auth::Bearer(k),
            Err(_) => Auth::None,
        };
        OpenAICompat::new(endpoint, auth, Duration::from_secs(300)).expect("client")
    }

    fn live_model_name() -> String {
        std::env::var("MODEL_NAME").expect("MODEL_NAME")
    }

    #[test]
    #[ignore]
    fn text_only_roundtrip() {
        let c = live_client();
        let req = json!({
            "model": live_model_name(),
            "messages": [
                system("You are terse."),
                user_text("Reply with exactly the word: pong"),
            ],
            "max_tokens": 8,
            "temperature": 0.0,
        });
        let resp = c.chat(&req).expect("chat");
        eprintln!("response: {}", serde_json::to_string_pretty(&resp).unwrap());
        let text = extract_text(&resp).expect("content");
        assert!(
            text.to_lowercase().contains("pong"),
            "expected 'pong' in: {text:?}"
        );
    }

    #[test]
    #[ignore]
    fn image_and_text_roundtrip() {
        let c = live_client();
        // 1x1 JPEG, smallest valid baseline.
        let pixel_jpeg: &[u8] = &[
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00,
            0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06,
            0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0a, 0x0c, 0x14, 0x0d,
            0x0c, 0x0b, 0x0b, 0x0c, 0x19, 0x12, 0x13, 0x0f, 0x14, 0x1d, 0x1a, 0x1f, 0x1e, 0x1d,
            0x1a, 0x1c, 0x1c, 0x20, 0x24, 0x2e, 0x27, 0x20, 0x22, 0x2c, 0x23, 0x1c, 0x1c, 0x28,
            0x37, 0x29, 0x2c, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1f, 0x27, 0x39, 0x3d, 0x38, 0x32,
            0x3c, 0x2e, 0x33, 0x34, 0x32, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01,
            0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01,
            0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02,
            0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10,
            0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00,
            0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
            0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42,
            0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
            0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37,
            0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55,
            0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73,
            0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
            0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
            0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
            0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6,
            0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
            0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xda, 0x00, 0x08,
            0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0xfb, 0xd0, 0xff, 0xd9,
        ];
        let req = json!({
            "model": live_model_name(),
            "messages": [user_image_and_text(pixel_jpeg, "What colour is this image? One word.")],
            "max_tokens": 16,
            "temperature": 0.0,
        });
        let resp = c.chat(&req).expect("chat");
        eprintln!("response: {}", serde_json::to_string_pretty(&resp).unwrap());
        let text = extract_text(&resp).expect("content");
        assert!(!text.trim().is_empty(), "empty content");
    }
}
