use std::env;

use reqwest::{Client, RequestBuilder};
use serde_json::json;

use crate::Result;
use crate::messages::{Message, ReasoningEffort};
use crate::response::GenerateResponse;
use crate::{DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_TIMEOUT, OPENAI_RESPONSES_URL, SUPPORTED_MODELS};

#[derive(Clone, Debug)]
pub struct Model {
    model_id: String,
    api_key: String,
    http_client: Client,
    reasoning_effort: ReasoningEffort,
    max_output_tokens: u32,
    timeout: Option<std::time::Duration>,
}

impl Model {
    pub fn builder(model_id: impl Into<String>, http_client: Client) -> Result<ModelBuilder> {
        let model_id = model_id.into();
        validate_model_id(&model_id)?;
        Ok(ModelBuilder {
            model_id,
            api_key: None,
            http_client,
            reasoning_effort: ReasoningEffort::Low,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            timeout: Some(DEFAULT_TIMEOUT),
        })
    }

    pub async fn generate(&self, messages: &[Message]) -> Result<GenerateResponse> {
        if messages.is_empty() {
            return Err("cannot send an empty conversation".into());
        }

        let input_payload: Vec<serde_json::Value> =
            messages.iter().map(Message::to_payload).collect();

        let payload = json!({
            "model": &self.model_id,
            "max_output_tokens": self.max_output_tokens,
            "store": false,
            "input": input_payload,
            "reasoning": {
                "effort": self.reasoning_effort.as_str(),
            },
            "include": ["reasoning.encrypted_content"],
        });

        let mut request = self
            .http_client
            .post(OPENAI_RESPONSES_URL)
            .bearer_auth(&self.api_key)
            .json(&payload);

        request = apply_timeout(request, self.timeout);

        let http_response = request.send().await?;

        let status = http_response.status();
        if !status.is_success() {
            let body = http_response.text().await?;
            return Err(format!("OpenAI API error ({status}): {body}").into());
        }

        let body: serde_json::Value = http_response.json().await?;

        GenerateResponse::from_api_body(body)
    }
}

#[derive(Clone, Debug)]
pub struct ModelBuilder {
    model_id: String,
    api_key: Option<String>,
    http_client: Client,
    reasoning_effort: ReasoningEffort,
    max_output_tokens: u32,
    timeout: Option<std::time::Duration>,
}

impl ModelBuilder {
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn reasoning_effort(mut self, reasoning_effort: ReasoningEffort) -> Self {
        self.reasoning_effort = reasoning_effort;
        self
    }

    pub fn max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = max_output_tokens.max(1);
        self
    }

    pub fn timeout(mut self, timeout: Option<std::time::Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn build(self) -> Result<Model> {
        let api_key = self
            .api_key
            .or_else(|| env::var("OPENAI_API_KEY").ok())
            .ok_or(
                "Please set the OPENAI_API_KEY environment variable or provide it explicitly.",
            )?;

        if api_key.trim().is_empty() {
            return Err("API key cannot be empty".into());
        }

        Ok(Model {
            model_id: self.model_id,
            api_key,
            http_client: self.http_client,
            reasoning_effort: self.reasoning_effort,
            max_output_tokens: self.max_output_tokens,
            timeout: self.timeout,
        })
    }
}

fn validate_model_id(model_id: &str) -> Result<()> {
    if SUPPORTED_MODELS.contains(&model_id) {
        Ok(())
    } else {
        Err(format!(
            "unsupported model `{model_id}`; supported: {}",
            SUPPORTED_MODELS.join(", ")
        )
        .into())
    }
}

fn apply_timeout(builder: RequestBuilder, timeout: Option<std::time::Duration>) -> RequestBuilder {
    match timeout {
        Some(t) => builder.timeout(t),
        None => builder,
    }
}
