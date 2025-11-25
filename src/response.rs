use serde_json::Value;

use crate::Result;
use crate::messages::{Message, ReasoningMessage, Role};

#[derive(Debug)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn total(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

#[derive(Debug)]
pub struct GenerateResponse {
    pub messages: Vec<Message>,
    pub usage: Usage,
    pub assistant_text_idx: Option<usize>,
}

impl GenerateResponse {
    pub fn assistant_text(&self) -> Option<&str> {
        let idx = self.assistant_text_idx?;
        match self.messages.get(idx)? {
            Message::Content(content) if matches!(content.role, Role::Assistant) => {
                Some(content.content.as_str())
            }
            _ => None,
        }
    }

    pub(crate) fn from_api_body(body: Value) -> Result<Self> {
        let usage = body.get("usage").ok_or("missing usage in response")?;

        let input_tokens = usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .ok_or("missing input_tokens")?;
        let output_tokens = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .ok_or("missing output_tokens")?;

        let output_list = body
            .get("output")
            .and_then(Value::as_array)
            .ok_or("missing output items")?;

        let mut parsed_messages = Vec::new();
        let mut assistant_index = None;

        for item in output_list {
            let Some(item_type) = item.get("type").and_then(Value::as_str) else {
                return Err("missing type in output item".into());
            };

            match item_type {
                "message" => {
                    let role_str = item
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("assistant");
                    let role = Role::from_api(role_str)
                        .ok_or_else(|| format!("unsupported role `{role_str}` returned by API"))?;

                    let content_list = item
                        .get("content")
                        .and_then(Value::as_array)
                        .ok_or("missing message content list")?;

                    let text = content_list
                        .first()
                        .and_then(|block| block.get("text"))
                        .and_then(Value::as_str)
                        .ok_or("missing message text")?;

                    let idx = parsed_messages.len();
                    parsed_messages.push(Message::content(role, text));

                    if matches!(role, Role::Assistant) && assistant_index.is_none() {
                        assistant_index = Some(idx);
                    }
                }
                "reasoning" => {
                    let encrypted_content =
                        item.get("encrypted_content")
                            .and_then(Value::as_str)
                            .ok_or("missing encrypted_content in reasoning block")?;

                    parsed_messages.push(Message::Reasoning(ReasoningMessage {
                        encrypted_content: encrypted_content.to_string(),
                    }));
                }
                other => {
                    return Err(format!("unsupported output item `{other}`").into());
                }
            }
        }

        if parsed_messages.is_empty() {
            return Err("response returned no messages".into());
        }

        Ok(GenerateResponse {
            messages: parsed_messages,
            usage: Usage {
                input_tokens,
                output_tokens,
            },
            assistant_text_idx: assistant_index,
        })
    }
}
