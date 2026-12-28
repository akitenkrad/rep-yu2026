use anthropic::{
    Client,
    types::messages::{
        EffortLevel, MessageCreateParams, MessageParam, Model, OutputConfig, StopReason,
    },
};
use serde::{Deserialize, Serialize};

use super::pricing::lookup;
use super::{ChatMessage, ChatRequest, LlmError, Provider, Reply, Role};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl From<Effort> for EffortLevel {
    fn from(value: Effort) -> Self {
        match value {
            Effort::Low => Self::Low,
            Effort::Medium => Self::Medium,
            Effort::High => Self::High,
            Effort::Xhigh => Self::XHigh,
            Effort::Max => Self::Max,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicRequestPlan {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub system: Option<String>,
    pub max_tokens: usize,
    pub effort: Effort,
}

pub fn build_request_plan(
    model: &str,
    request: &ChatRequest,
    anthropic_max_tokens: usize,
    effort: Effort,
) -> Result<AnthropicRequestPlan, LlmError> {
    let mut system = None;
    let mut messages = Vec::new();
    for message in &request.messages {
        if message.role == Role::System {
            if system.is_some() {
                return Err(LlmError::InvalidResponse(
                    "Anthropic accepts one top-level system prompt".to_owned(),
                ));
            }
            system = Some(message.content.clone());
        } else {
            messages.push(message.clone());
        }
    }
    Ok(AnthropicRequestPlan {
        model: model.to_owned(),
        messages,
        system,
        max_tokens: anthropic_max_tokens,
        effort,
    })
}

pub fn sdk_params(plan: &AnthropicRequestPlan) -> MessageCreateParams {
    let messages = plan.messages.iter().map(|message| match message.role {
        Role::User => MessageParam::user(message.content.clone()),
        Role::Assistant => MessageParam::assistant(message.content.clone()),
        Role::System => unreachable!("system messages are extracted by build_request_plan"),
    });
    let mut params = MessageCreateParams::new(
        Model::from(plan.model.as_str()),
        messages,
        plan.max_tokens as i64,
    )
    .output_config(OutputConfig::new().effort(EffortLevel::from(plan.effort)));
    if let Some(system) = &plan.system {
        params = params.system(system.clone());
    }
    params
}

pub struct AnthropicClient {
    client: Client,
    model: String,
    max_tokens: usize,
    effort: Effort,
}

impl AnthropicClient {
    pub fn from_env(
        model: impl Into<String>,
        max_tokens: usize,
        effort: Effort,
    ) -> Result<Self, LlmError> {
        let model = model.into();
        if lookup(&model).is_none() {
            return Err(LlmError::MissingPricing(model));
        }
        let client = Client::from_env().map_err(|error| LlmError::Transport(error.to_string()))?;
        Ok(Self {
            client,
            model,
            max_tokens,
            effort,
        })
    }

    pub async fn chat(&self, request: &ChatRequest) -> Result<Reply, LlmError> {
        let plan = build_request_plan(&self.model, request, self.max_tokens, self.effort)?;
        let response = self
            .client
            .messages()
            .create(sdk_params(&plan))
            .await
            .map_err(|error| LlmError::Transport(error.to_string()))?;
        if response.stop_reason == Some(StopReason::Refusal) {
            return Err(LlmError::Refusal);
        }
        if response.stop_reason == Some(StopReason::ModelContextWindowExceeded) {
            return Err(LlmError::ContextOverflow);
        }
        let pricing =
            lookup(&self.model).ok_or_else(|| LlmError::MissingPricing(self.model.clone()))?;
        let prompt_tokens = u64::try_from(response.usage.input_tokens).unwrap_or_default();
        let completion_tokens = u64::try_from(response.usage.output_tokens).unwrap_or_default();
        let stop_reason = response
            .stop_reason
            .as_ref()
            .map_or("unknown", StopReason::as_str)
            .to_owned();
        Ok(Reply {
            content: response.text(),
            prompt_tokens,
            completion_tokens,
            truncated: response.stop_reason == Some(StopReason::MaxTokens),
            cache_hit: false,
            stop_reason,
            cost_usd: pricing.cost(prompt_tokens, completion_tokens),
        })
    }

    pub const fn provider(&self) -> Provider {
        Provider::Anthropic
    }
    pub fn model(&self) -> &str {
        &self.model
    }
}

impl super::ChatClient for AnthropicClient {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        AnthropicClient::chat(self, &request).await
    }
}
