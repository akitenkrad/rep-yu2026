use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};

use super::{ChatRequest, LlmError, Reply};

pub const NUM_CTX: usize = 32_768;
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_RETRIES: usize = 3;

pub fn ollama_retryable(attempt: usize, status: Option<u16>, transport_error: bool) -> bool {
    attempt <= MAX_RETRIES
        && (transport_error || status.is_some_and(|value| (500..600).contains(&value)))
}

pub fn request_body(model: &str, request: &ChatRequest) -> Value {
    json!({
        "model": model,
        "messages": request.messages,
        "stream": false,
        "truncate": false,
        "shift": false,
        "options": {
            "temperature": 0.0,
            "seed": 0,
            "num_ctx": NUM_CTX,
            "num_predict": request.max_tokens,
        },
        "keep_alive": "30m",
    })
}

pub fn is_context_overflow(status: u16, body: &str) -> bool {
    status == 400
        && (body.contains("exceeds the available context size")
            || body.contains("prompt is longer than the context length"))
}

pub fn parse_response(value: Value) -> Result<Reply, LlmError> {
    let response: OllamaResponse = serde_json::from_value(value)?;
    if response
        .prompt_eval_count
        .saturating_add(response.eval_count)
        >= NUM_CTX as u64
    {
        return Err(LlmError::ContextOverflow);
    }
    Ok(Reply {
        content: response.message.content,
        prompt_tokens: response.prompt_eval_count,
        completion_tokens: response.eval_count,
        truncated: response.done_reason == "length",
        cache_hit: false,
        stop_reason: response.done_reason,
        cost_usd: 0.0,
    })
}

#[derive(Debug, Deserialize)]
struct OllamaResponse {
    message: OllamaMessage,
    #[allow(dead_code)]
    done: bool,
    done_reason: String,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    eval_count: u64,
}

#[derive(Debug, Deserialize)]
struct OllamaMessage {
    content: String,
}

#[derive(Debug, Clone)]
pub struct OllamaClient {
    client: reqwest::Client,
    base_url: String,
    model: String,
    digest: String,
}

impl OllamaClient {
    pub async fn connect(base_url: &str, model: &str) -> Result<Self, LlmError> {
        let client = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|error| LlmError::Transport(error.to_string()))?;
        let base_url = base_url.trim_end_matches('/').to_owned();
        let tags_url = format!("{base_url}/api/tags");
        let (status, body) = send_text_with_retry(|| client.get(&tags_url)).await?;
        if !status.is_success() {
            return Err(LlmError::Transport(format!(
                "Ollama /api/tags returned HTTP {}",
                status
            )));
        }
        let tags: TagsResponse = serde_json::from_str(&body)
            .map_err(|error| LlmError::InvalidResponse(error.to_string()))?;
        let digest = tags
            .models
            .into_iter()
            .find(|entry| entry.name == model || entry.model.as_deref() == Some(model))
            .map(|entry| entry.digest)
            .ok_or_else(|| {
                LlmError::InvalidResponse(format!("Ollama model is not installed: {model}"))
            })?;
        Ok(Self {
            client,
            base_url,
            model: model.to_owned(),
            digest,
        })
    }

    pub async fn chat(&self, request: &ChatRequest) -> Result<Reply, LlmError> {
        let url = format!("{}/api/chat", self.base_url);
        let body = request_body(&self.model, request);
        let (status, body) = send_text_with_retry(|| self.client.post(&url).json(&body)).await?;
        if is_context_overflow(status.as_u16(), &body) {
            return Err(LlmError::ContextOverflow);
        }
        if !status.is_success() {
            return Err(LlmError::Transport(format!(
                "Ollama returned HTTP {status}: {}",
                body.chars().take(500).collect::<String>()
            )));
        }
        parse_response(serde_json::from_str(&body)?)
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }
    pub fn model(&self) -> &str {
        &self.model
    }
    pub fn endpoint(&self) -> String {
        format!("{}/api/chat", self.base_url)
    }
}

async fn send_text_with_retry(
    request: impl Fn() -> reqwest::RequestBuilder,
) -> Result<(reqwest::StatusCode, String), LlmError> {
    for attempt in 1..=MAX_RETRIES + 1 {
        match request().send().await {
            Ok(response) if ollama_retryable(attempt, Some(response.status().as_u16()), false) => {
                tokio::time::sleep(Duration::from_secs(attempt as u64)).await;
            }
            Ok(response) => {
                let status = response.status();
                match response.text().await {
                    Ok(body) => return Ok((status, body)),
                    Err(_error) if ollama_retryable(attempt, None, true) => {
                        tokio::time::sleep(Duration::from_secs(attempt as u64)).await;
                    }
                    Err(error) => return Err(LlmError::Transport(error.to_string())),
                }
            }
            Err(_error) if ollama_retryable(attempt, None, true) => {
                tokio::time::sleep(Duration::from_secs(attempt as u64)).await;
            }
            Err(error) => return Err(LlmError::Transport(error.to_string())),
        }
    }
    unreachable!("the final attempt always returns")
}

impl super::ChatClient for OllamaClient {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        OllamaClient::chat(self, &request).await
    }
}

#[derive(Debug, Deserialize)]
struct TagsResponse {
    models: Vec<TagModel>,
}

#[derive(Debug, Deserialize)]
struct TagModel {
    name: String,
    model: Option<String>,
    digest: String,
}
