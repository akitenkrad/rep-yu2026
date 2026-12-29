mod contextflow;
pub(crate) mod mas;
mod sas;

use serde::{Deserialize, Serialize};

use crate::config::{Benchmark, Condition, ExecutorRule6, MaxTokensPolicy, Protocol};
use crate::env::{Env, Observation};
use crate::llm::{ChatClient, ChatMessage, LlmError, Reply};
use crate::prompts::OfficialConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepKind {
    Env,
    Handoff,
    FinalAnswer,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepTrace {
    pub kind: StepKind,
    pub worker: String,
    pub stage: usize,
    pub step: usize,
    pub messages: Vec<ChatMessage>,
    pub raw_response: String,
    pub thought: String,
    pub raw_action: String,
    pub processed_action: String,
    pub observation: String,
    pub reward: f64,
    pub done: bool,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub truncated: bool,
    pub cache_hit: bool,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Episode {
    pub success: bool,
    pub reward: f64,
    pub error: Option<String>,
    pub n_ctx_overflow: usize,
    pub n_truncated: usize,
    pub n_llm_calls: usize,
    pub reports: Vec<String>,
    pub steps: Vec<StepTrace>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EpisodeProgress {
    pub stage: usize,
    pub step: usize,
    pub n_env_steps: usize,
    pub n_llm_calls: usize,
    pub cost_usd: f64,
}

pub async fn run_episode<C: ChatClient + Send, E: Env + Send>(
    condition: &Condition,
    config: &OfficialConfig,
    few_shots: &str,
    repeat_index: usize,
    client: &mut C,
    env: &mut E,
) -> Result<Episode, LlmError> {
    run_episode_with_progress(
        condition,
        config,
        few_shots,
        repeat_index,
        client,
        env,
        |_| {},
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn run_episode_with_progress<
    C: ChatClient + Send,
    E: Env + Send,
    F: FnMut(EpisodeProgress),
>(
    condition: &Condition,
    config: &OfficialConfig,
    few_shots: &str,
    repeat_index: usize,
    client: &mut C,
    env: &mut E,
    mut progress: F,
) -> Result<Episode, LlmError> {
    match condition.protocol {
        Protocol::Sas | Protocol::SasPlan => {
            sas::run(
                condition,
                config,
                few_shots,
                repeat_index,
                client,
                env,
                &mut progress,
            )
            .await
        }
        Protocol::Contextflow => {
            contextflow::run(
                condition,
                config,
                few_shots,
                repeat_index,
                client,
                env,
                &mut progress,
            )
            .await
        }
        Protocol::Mas | Protocol::MasRelayInsufficient => {
            mas::run(
                condition,
                config,
                few_shots,
                repeat_index,
                client,
                env,
                &mut progress,
            )
            .await
        }
    }
}

fn process_action(benchmark: Benchmark, action: &str) -> String {
    match benchmark {
        Benchmark::Alfworld => crate::env::alfworld::process_action(action),
        Benchmark::Webshop => crate::env::webshop::process_action(action),
    }
}

fn max_tokens(condition: &Condition, official: usize) -> usize {
    match condition.factors.max_tokens {
        MaxTokensPolicy::Official => official,
        MaxTokensPolicy::Fixed512 => 512,
    }
}

fn task_prompt(condition: &Condition, prompt: &str, stage: usize) -> String {
    const RULE: &str = "6. You MUST take the object before you can move it. \"move\" will fail if you are not carrying the object.";
    if condition.benchmark != Benchmark::Alfworld || stage == 0 {
        return prompt.to_owned();
    }
    match condition.factors.executor_rule6 {
        ExecutorRule6::Included if !prompt.contains(RULE) => {
            format!("{}\n{RULE}", prompt.trim_end())
        }
        ExecutorRule6::Excluded => prompt
            .lines()
            .filter(|line| line.trim() != RULE)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => prompt.to_owned(),
    }
}

impl StepTrace {
    #[allow(clippy::too_many_arguments)]
    fn from_reply(
        kind: StepKind,
        worker: String,
        stage: usize,
        step: usize,
        messages: Vec<ChatMessage>,
        reply: Reply,
        thought: String,
        raw_action: String,
        processed_action: String,
        observation: String,
        reward: f64,
        done: bool,
        latency_ms: u64,
    ) -> Self {
        Self {
            kind,
            worker,
            stage,
            step,
            messages,
            raw_response: reply.content,
            thought,
            raw_action,
            processed_action,
            observation,
            reward,
            done,
            prompt_tokens: reply.prompt_tokens,
            completion_tokens: reply.completion_tokens,
            truncated: reply.truncated,
            cache_hit: reply.cache_hit,
            latency_ms,
        }
    }
}

fn finish<E: Env>(
    env: &E,
    steps: Vec<StepTrace>,
    reports: Vec<String>,
    n_llm_calls: usize,
) -> Episode {
    let (reward, success, _) = env.feedback();
    Episode {
        success,
        reward,
        error: None,
        n_ctx_overflow: 0,
        n_truncated: steps.iter().filter(|step| step.truncated).count(),
        n_llm_calls,
        reports,
        steps,
    }
}

fn execution_error<E: Env>(
    env: &E,
    steps: Vec<StepTrace>,
    reports: Vec<String>,
    n_llm_calls: usize,
    error: LlmError,
) -> Episode {
    let (reward, success, _) = env.feedback();
    let n_ctx_overflow = usize::from(matches!(error, LlmError::ContextOverflow));
    Episode {
        success,
        reward,
        error: Some(error.to_string()),
        n_ctx_overflow,
        n_truncated: steps.iter().filter(|step| step.truncated).count(),
        n_llm_calls,
        reports,
        steps,
    }
}

fn elapsed_ms(started: std::time::Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

async fn env_step<E: Env + Send>(env: &mut E, action: &str) -> Result<Observation, LlmError> {
    env.step(action)
        .await
        .map_err(|error| LlmError::Transport(format!("environment step failed: {error}")))
}

async fn env_reset<E: Env + Send>(env: &mut E) -> Result<(String, String), LlmError> {
    env.reset()
        .await
        .map_err(|error| LlmError::Transport(format!("environment reset failed: {error}")))
}
