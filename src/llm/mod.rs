pub mod anthropic;
pub mod cache;
pub mod ollama;
pub mod openai;
pub mod pricing;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    Ollama,
    Openai,
    Anthropic,
}

impl Provider {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::Openai => "openai",
            Self::Anthropic => "anthropic",
        }
    }

    pub const fn is_paid(self) -> bool {
        !matches!(self, Self::Ollama)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub repeat_index: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reply {
    pub content: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub stop_reason: String,
    pub truncated: bool,
    #[serde(default)]
    pub cache_hit: bool,
    pub cost_usd: f64,
}

pub trait ChatClient {
    fn chat(
        &mut self,
        request: ChatRequest,
    ) -> impl std::future::Future<Output = Result<Reply, LlmError>> + Send;
}

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("the prompt exceeds the configured context window")]
    ContextOverflow,
    #[error("the model refused the request")]
    Refusal,
    #[error("paid provider configuration is incomplete: {0}")]
    PaidGate(String),
    #[error("model pricing is unavailable: {0}")]
    MissingPricing(String),
    #[error("LLM transport failed: {0}")]
    Transport(String),
    #[error("LLM returned an invalid response: {0}")]
    InvalidResponse(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub fn validate_paid_gate(
    provider: Provider,
    model: Option<&str>,
    max_cost_usd: Option<f64>,
    price_in: Option<f64>,
    price_out: Option<f64>,
) -> Result<(), LlmError> {
    if !provider.is_paid() {
        return Ok(());
    }
    if model.is_none_or(str::is_empty) {
        return Err(LlmError::PaidGate("--model is required".to_owned()));
    }
    if max_cost_usd.is_none_or(|value| value <= 0.0) {
        return Err(LlmError::PaidGate(
            "--max-cost-usd must be positive".to_owned(),
        ));
    }
    if provider == Provider::Openai
        && (price_in.is_none_or(|value| value < 0.0) || price_out.is_none_or(|value| value < 0.0))
    {
        return Err(LlmError::MissingPricing(
            "OpenAI requires --price-in and --price-out".to_owned(),
        ));
    }
    Ok(())
}
