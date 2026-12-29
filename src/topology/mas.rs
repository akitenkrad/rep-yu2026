use crate::config::{
    Condition, EnvBetween, FewshotInjection, HistoryAction, RelayVisibility, TerminalScope,
};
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
    let mut reports: Vec<String> = Vec::new();
    let mut n_llm_calls = 0;
    let mut n_env_steps = 0;
    let mut cost_usd = 0.0;
    let (mut task, mut observation) = match env_reset(env).await {
        Ok(value) => value,
        Err(error) => return Ok(execution_error(env, traces, reports, n_llm_calls, error)),
    };
    let budget = config.topology.max_steps_per_agent.max(1);
    for (stage, role) in config.topology.roles.iter().enumerate() {
        if stage > 0 && condition.factors.env_between == EnvBetween::Reset {
            match env_reset(env).await {
                Ok(value) => (task, observation) = value,
                Err(error) => {
                    return Ok(execution_error(env, traces, reports, n_llm_calls, error));
                }
            }
        }
        let mut history = Vec::new();
        let relay = reports.last().cloned();
        let sender = stage
            .checked_sub(1)
            .map(|index| config.topology.roles[index].name.clone());
        let mut report = "(no report)".to_owned();
        let stage_few_shots =
            if stage > 0 && condition.factors.fewshot_injection == FewshotInjection::Once {
                ""
            } else {
                few_shots
            };
        for step in 0..budget {
            progress(EpisodeProgress {
                stage,
                step,
                n_env_steps,
                n_llm_calls,
                cost_usd,
            });
            let inbox = if stage > 0 && step == 0 {
                relay
                    .iter()
                    .zip(sender.iter())
                    .map(|(content, sender)| (sender.clone(), content.clone()))
                    .collect()
            } else {
                Vec::new()
            };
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
                inbox,
                few_shots: stage_few_shots,
                force_few_shots: false,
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
                    return Ok(execution_error(env, traces, reports, n_llm_calls, error));
                }
            };
            let latency_ms = elapsed_ms(started);
            if !reply.cache_hit {
                cost_usd += reply.cost_usd;
            }
            let parsed = parse(&reply.content);
            let action = parsed.action.trim().to_owned();
            if action.to_ascii_lowercase().starts_with("subtask complete") {
                report = extract_report(&reply.content).unwrap_or_else(|| action.clone());
                history.push(HistoryEntry {
                    observation_in: observation.clone(),
                    thought: parsed.thought.clone(),
                    action: action.clone(),
                    observation_out: "Subtask acknowledged.".to_owned(),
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
                    "Subtask acknowledged.".to_owned(),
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
                action.clone(),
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
                    return Ok(execution_error(env, traces, reports, n_llm_calls, error));
                }
            };
            let mut observation_in = observation.clone();
            if step == 0
                && stage > 0
                && condition.factors.relay_visibility == RelayVisibility::Persistent
                && let (Some(sender), Some(relay)) = (&sender, &relay)
            {
                observation_in.push_str(&format!(
                    "\n\nMessages from teammates:\n  [{sender}]: {relay}"
                ));
            }
            let history_action = if condition.factors.history_action == HistoryAction::Raw {
                action.clone()
            } else {
                processed.clone()
            };
            history.push(HistoryEntry {
                observation_in,
                thought: parsed.thought.clone(),
                action: history_action,
                observation_out: result.text.clone(),
            });
            traces[trace_index].observation = result.text.clone();
            traces[trace_index].reward = result.reward;
            traces[trace_index].done = result.done;
            observation = result.text;
            if result.done {
                break;
            }
        }
        reports.push(report);
        if traces
            .iter()
            .rev()
            .find(|trace| trace.kind == StepKind::Env)
            .is_some_and(|trace| trace.done)
            && condition.factors.terminal_scope == TerminalScope::Episode
        {
            break;
        }
    }
    Ok(finish(env, traces, reports, n_llm_calls))
}

pub(crate) fn extract_report(content: &str) -> Option<String> {
    let start = content.find("<report>")? + "<report>".len();
    let end = content[start..].find("</report>")? + start;
    Some(content[start..end].trim().to_owned())
}
