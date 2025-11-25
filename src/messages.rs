use serde_json::{Value, json};

#[derive(Clone, Debug)]
pub enum Message {
    Content(ContentMessage),
    Reasoning(ReasoningMessage),
}

impl Message {
    pub fn content(role: Role, content: impl Into<String>) -> Self {
        Self::Content(ContentMessage {
            role,
            content: content.into(),
        })
    }

    pub fn to_payload(&self) -> Value {
        match self {
            Message::Content(content) => json!({
                "type": "message",
                "role": content.role.as_str(),
                "content": &content.content,
            }),
            Message::Reasoning(reasoning) => json!({
                "type": "reasoning",
                "encrypted_content": &reasoning.encrypted_content,
                "summary": [],
            }),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContentMessage {
    pub role: Role,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct ReasoningMessage {
    pub encrypted_content: String,
}

#[derive(Clone, Copy, Debug)]
pub enum Role {
    User,
    Assistant,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }

    pub fn from_api(value: &str) -> Option<Self> {
        match value {
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            _ => None,
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
        }
    }
}
