use std::time::Duration;

use reqwest::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{ChatRequest, LlmError, Reply};

pub fn request_body(model: &str, request: &ChatRequest) -> Value {
    json!({
        "model": model,
        "messages": request.messages,
        "temperature": 0.0,
        "max_completion_tokens": request.max_tokens,
    })
}

#[derive(Debug, Clone)]
pub struct OpenAiClient {
    client: reqwest::Client,
    model: String,
    endpoint: String,
    input_per_million: f64,
    output_per_million: f64,
    max_attempts: usize,
}

impl OpenAiClient {
    pub fn from_env(
        model: impl Into<String>,
        input_per_million: f64,
        output_per_million: f64,
    ) -> Result<Self, LlmError> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| LlmError::Transport("OPENAI_API_KEY is not set".to_owned()))?;
        let mut headers = reqwest::header::HeaderMap::new();
        let mut authorization = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|_| LlmError::Transport("OPENAI_API_KEY is invalid".to_owned()))?;
        authorization.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, authorization);
        let client = reqwest::Client::builder()
            .default_headers(headers)
            .build()
            .map_err(|error| LlmError::Transport(error.to_string()))?;
        Ok(Self {
            client,
            model: model.into(),
            endpoint: "https://api.openai.com/v1/chat/completions".to_owned(),
            input_per_million,
            output_per_million,
            max_attempts: 5,
        })
    }

    pub async fn chat(&self, request: &ChatRequest) -> Result<Reply, LlmError> {
        let body = request_body(&self.model, request);
        for attempt in 0..self.max_attempts {
            let result = self.client.post(&self.endpoint).json(&body).send().await;
            match result {
                Ok(response) if response.status().is_success() => {
                    let response: OpenAiResponse = response
                        .json()
                        .await
                        .map_err(|error| LlmError::InvalidResponse(error.to_string()))?;
                    let choice =
                        response.choices.into_iter().next().ok_or_else(|| {
                            LlmError::InvalidResponse("choices is empty".to_owned())
                        })?;
                    let prompt = response.usage.prompt_tokens;
                    let completion = response.usage.completion_tokens;
                    return Ok(Reply {
                        content: choice.message.content.unwrap_or_default(),
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        truncated: choice.finish_reason == "length",
                        cache_hit: false,
                        stop_reason: choice.finish_reason,
                        cost_usd: (prompt as f64 * self.input_per_million
                            + completion as f64 * self.output_per_million)
                            / 1_000_000.0,
                    });
                }
                Ok(response)
                    if response.status() == StatusCode::TOO_MANY_REQUESTS
                        || response.status().is_server_error() =>
                {
                    if attempt + 1 == self.max_attempts {
                        return Err(LlmError::Transport(format!(
                            "OpenAI returned HTTP {} after {} attempts",
                            response.status(),
                            self.max_attempts
                        )));
                    }
                    let delay = response
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.parse::<u64>().ok())
                        .map(Duration::from_secs)
                        .unwrap_or_else(|| Duration::from_secs(1_u64 << attempt.min(5)));
                    tokio::time::sleep(delay).await;
                }
                Ok(response) => {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(LlmError::Transport(format!(
                        "OpenAI returned HTTP {status}: {}",
                        sanitize_error_body(&text)
                    )));
                }
                Err(error) => {
                    if attempt + 1 == self.max_attempts {
                        return Err(LlmError::Transport(error.to_string()));
                    }
                    tokio::time::sleep(Duration::from_secs(1_u64 << attempt.min(5))).await;
                }
            }
        }
        Err(LlmError::Transport(
            "OpenAI retry loop exhausted".to_owned(),
        ))
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl super::ChatClient for OpenAiClient {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        OpenAiClient::chat(self, &request).await
    }
}

fn sanitize_error_body(body: &str) -> String {
    body.chars().take(500).collect()
}

#[derive(Debug, Deserialize)]
struct OpenAiResponse {
    choices: Vec<OpenAiChoice>,
    usage: OpenAiUsage,
}

#[derive(Debug, Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessage,
    finish_reason: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
}
