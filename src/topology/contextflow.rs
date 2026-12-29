use crate::config::{Condition, EnvBetween, FewshotInjection};
use crate::env::Env;
use crate::llm::{ChatClient, ChatRequest, LlmError};
use crate::prompts::OfficialConfig;
use crate::react::{HistoryEntry, ReactInput, build_messages, parse};

use super::{
    Episode, EpisodeProgress, StepKind, StepTrace, elapsed_ms, env_reset, env_step,
    execution_error, finish, max_tokens, process_action, task_prompt,
};

pub async fn run<C: ChatClient + Send, E: Env + Send, F: FnMut(EpisodeProgress)>(
    condition: &Condition,
    config: &OfficialConfig,
    few_shots: &str,
    repeat_index: usize,
    client: &mut C,
    env: &mut E,
    progress: &mut F,
) -> Result<Episode, LlmError> {
    let mut traces = Vec::new();
    let mut n_llm_calls = 0;
    let mut n_env_steps = 0;
    let mut cost_usd = 0.0;
    let (mut task, mut observation) = match env_reset(env).await {
        Ok(value) => value,
        Err(error) => return Ok(execution_error(env, traces, Vec::new(), n_llm_calls, error)),
    };
    let mut history: Vec<HistoryEntry> = Vec::new();
    let mut terminal = false;
    for (stage, role) in config.topology.roles.iter().enumerate() {
        if stage > 0 && condition.factors.env_between == EnvBetween::Reset {
            match env_reset(env).await {
                Ok((reset_task, reset_observation)) => {
                    task = reset_task;
                    observation = reset_observation;
                    if let Some(last) = history.last_mut() {
                        last.observation_out.push_str("\n\n");
                        last.observation_out.push_str(&observation);
                    }
                }
                Err(error) => {
                    return Ok(execution_error(env, traces, Vec::new(), n_llm_calls, error));
                }
            }
        }
        let budget = role.max_steps.max(1);
        for step in 0..budget {
            progress(EpisodeProgress {
                stage,
                step,
                n_env_steps,
                n_llm_calls,
                cost_usd,
            });
            let messages = build_messages(&ReactInput {
                task: &task,
                observation: &observation,
                task_prompt: &task_prompt(
                    condition,
                    if role.task_prompt.is_empty() {
                        &config.base_task_prompt
                    } else {
                        &role.task_prompt
                    },
                    stage,
                ),
                role_prompt: &role.system_prompt,
                history: history.clone(),
                inbox: Vec::new(),
                few_shots,
                force_few_shots: stage > 0
                    && step == 0
                    && condition.factors.fewshot_injection == FewshotInjection::PerStage,
                memory_context: "",
                step_number: step,
                max_steps: budget,
            });
            n_llm_calls += 1;
            progress(EpisodeProgress {
                stage,
                step,
                n_env_steps,
                n_llm_calls,
                cost_usd,
            });
            let started = std::time::Instant::now();
            let reply = match client
                .chat(ChatRequest {
                    messages: messages.clone(),
                    max_tokens: max_tokens(condition, config.max_tokens),
                    repeat_index,
                })
                .await
            {
                Ok(reply) => reply,
                Err(error) => {
                    return Ok(execution_error(env, traces, Vec::new(), n_llm_calls, error));
                }
            };
            let latency_ms = elapsed_ms(started);
            if !reply.cache_hit {
                cost_usd += reply.cost_usd;
            }
            let parsed = parse(&reply.content);
            let action = parsed.action.trim().to_owned();
            if action.to_ascii_lowercase().starts_with("subtask complete") {
                history.push(HistoryEntry {
                    observation_in: observation.clone(),
                    thought: parsed.thought.clone(),
                    action: action.clone(),
                    observation_out: "Phase complete.".to_owned(),
                });
                traces.push(StepTrace::from_reply(
                    StepKind::Handoff,
                    role.name.clone(),
                    stage,
                    step,
                    messages,
                    reply,
                    parsed.thought,
                    action,
                    String::new(),
                    "Phase complete.".to_owned(),
                    0.0,
                    false,
                    latency_ms,
                ));
                progress(EpisodeProgress {
                    stage,
                    step,
                    n_env_steps,
                    n_llm_calls,
                    cost_usd,
                });
                break;
            }
            let processed = process_action(condition.benchmark, &action);
            let trace_index = traces.len();
            traces.push(StepTrace::from_reply(
                StepKind::Env,
                role.name.clone(),
                stage,
                step,
                messages,
                reply,
                parsed.thought.clone(),
                action,
                processed.clone(),
                String::new(),
                0.0,
                false,
                latency_ms,
            ));
            n_env_steps += 1;
            progress(EpisodeProgress {
                stage,
                step,
                n_env_steps,
                n_llm_calls,
                cost_usd,
            });
            let result = match env_step(env, &processed).await {
                Ok(result) => result,
                Err(error) => {
                    return Ok(execution_error(env, traces, Vec::new(), n_llm_calls, error));
                }
            };
            history.push(HistoryEntry {
                observation_in: observation.clone(),
                thought: parsed.thought.clone(),
                action: processed.clone(),
                observation_out: result.text.clone(),
            });
            traces[trace_index].observation = result.text.clone();
            traces[trace_index].reward = result.reward;
            traces[trace_index].done = result.done;
            observation = result.text;
            if result.done {
                terminal = true;
                break;
            }
        }
        if terminal {
            break;
        }
    }
    Ok(finish(env, traces, Vec::new(), n_llm_calls))
}
