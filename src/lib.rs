use std::time::Duration;

mod messages;
mod model;
mod response;

pub use messages::{ContentMessage, Message, ReasoningEffort, ReasoningMessage, Role};
pub use model::{Model, ModelBuilder};
pub use response::{GenerateResponse, Usage};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub(crate) const OPENAI_RESPONSES_URL: &str = "https://api.openai.com/v1/responses";
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
pub(crate) const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 16_384;
pub(crate) const SUPPORTED_MODELS: &[&str] =
    &["gpt-4.1", "gpt-5-nano", "gpt-5-mini", "gpt-5", "gpt-5.1"];
