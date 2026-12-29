use std::collections::VecDeque;

use yu2026::config::{
    Benchmark, Condition, EnvBetween, ExecutorRule6, FewshotInjection, HistoryAction,
    MaxTokensPolicy, Protocol, RelayVisibility, TerminalScope,
};
use yu2026::env::{Env, Observation};
use yu2026::llm::{ChatClient, ChatRequest, LlmError, Reply};
use yu2026::prompts::OfficialConfig;
use yu2026::topology::run_episode;

struct ScriptedClient {
    replies: VecDeque<&'static str>,
    requests: Vec<ChatRequest>,
}

struct FailsAfterOneReply {
    calls: usize,
    context_overflow: bool,
}

impl ChatClient for FailsAfterOneReply {
    async fn chat(&mut self, _request: ChatRequest) -> Result<Reply, LlmError> {
        self.calls += 1;
        if self.calls == 1 {
            Ok(Reply {
                content: "Thought: first\nAction: go to desk 1".into(),
                prompt_tokens: 13,
                completion_tokens: 5,
                stop_reason: "stop".into(),
                truncated: true,
                cache_hit: false,
                cost_usd: 0.25,
            })
        } else {
            if self.context_overflow {
                Err(LlmError::ContextOverflow)
            } else {
                Err(LlmError::Transport("connection lost".into()))
            }
        }
    }
}

impl ScriptedClient {
    fn new(replies: &[&'static str]) -> Self {
        Self {
            replies: replies.iter().copied().collect(),
            requests: Vec::new(),
        }
    }
}

impl ChatClient for ScriptedClient {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        self.requests.push(request);
        Ok(Reply {
            content: self
                .replies
                .pop_front()
                .unwrap_or("Thought: fallback\nAction: look")
                .into(),
            prompt_tokens: 0,
            completion_tokens: 0,
            stop_reason: "stop".into(),
            truncated: false,
            cache_hit: false,
            cost_usd: 0.0,
        })
    }
}

#[derive(Default)]
struct ScriptedEnv {
    actions: Vec<String>,
    resets: usize,
    won: bool,
}

impl Env for ScriptedEnv {
    async fn reset(&mut self) -> anyhow::Result<(String, String)> {
        self.resets += 1;
        Ok(("TASK".into(), "OBS0".into()))
    }

    async fn step(&mut self, action: &str) -> anyhow::Result<Observation> {
        self.actions.push(action.to_owned());
        let won = action == "win";
        self.won |= won;
        Ok(Observation {
            text: format!("obs<{action}>"),
            reward: f64::from(won),
            done: won,
            won,
        })
    }

    fn feedback(&self) -> (f64, bool, String) {
        (f64::from(self.won), self.won, String::new())
    }
}

#[tokio::test]
async fn t07_sas_keeps_one_history_and_uses_the_full_budget_tag() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Sas,
        false,
    )
    .unwrap();
    let mut client = ScriptedClient::new(&[
        "Thought: first\nAction: go to desk 1",
        "Thought: second\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Sas),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .unwrap();
    assert!(episode.success);
    assert_eq!(env.actions, ["go to desk 1", "win"]);
    assert!(
        client.requests[0]
            .messages
            .last()
            .unwrap()
            .content
            .ends_with("[Step 1/50]")
    );
    assert_eq!(client.requests[1].messages.len(), 4);
    assert!(
        client.requests[1]
            .messages
            .last()
            .unwrap()
            .content
            .ends_with("[Step 2/50]")
    );
}

#[tokio::test]
async fn t07_contextflow_swaps_only_role_prompt_and_preserves_history() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Contextflow,
        false,
    )
    .unwrap();
    let mut client = ScriptedClient::new(&[
        "Thought: found\nAction: Subtask Complete\n<report>desk 1</report>",
        "Thought: execute\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Contextflow),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .unwrap();
    assert!(episode.success);
    assert!(
        client.requests[0].messages[0]
            .content
            .contains("exploration agent")
    );
    assert!(
        client.requests[1].messages[0]
            .content
            .contains("execution agent")
    );
    assert_eq!(client.requests[1].messages.len(), 4);
    assert!(
        client.requests[1].messages[2]
            .content
            .contains("Subtask Complete")
    );
    assert!(
        client.requests[1].messages[3]
            .content
            .contains("Phase complete.")
    );
    assert_eq!(env.resets, 1);
}

#[tokio::test]
async fn t27_contextflow_env_between_reset_resets_and_passes_the_fresh_observation() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Contextflow,
        false,
    )
    .unwrap();
    let mut condition = Condition::official(Benchmark::Alfworld, Protocol::Contextflow);
    condition.factors.env_between = EnvBetween::Reset;
    let mut client = ScriptedClient::new(&[
        "Thought: found\nAction: Subtask Complete\n<report>desk 1</report>",
        "Thought: execute\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&condition, &config, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert_eq!(env.resets, 2);
    assert!(
        client.requests[1]
            .messages
            .last()
            .unwrap()
            .content
            .contains("Observation: Phase complete.\n\nOBS0")
    );
}

#[tokio::test]
async fn contextflow_reset_preserves_the_last_budget_exhaustion_observation() {
    let mut config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Contextflow,
        false,
    )
    .unwrap();
    config.topology.roles[0].max_steps = 1;
    let mut condition = Condition::official(Benchmark::Alfworld, Protocol::Contextflow);
    condition.factors.env_between = EnvBetween::Reset;
    let mut client = ScriptedClient::new(&[
        "Thought: inspect\nAction: go to desk 1",
        "Thought: execute\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&condition, &config, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert_eq!(env.resets, 2);
    let final_history_observation = &client.requests[1].messages[3].content;
    assert!(final_history_observation.contains("Observation: obs<go to desk 1>\n\nOBS0"));
}

#[tokio::test]
async fn t07_mas_separates_histories_and_relay_is_first_step_only() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Mas,
        false,
    )
    .unwrap();
    let mut client = ScriptedClient::new(&[
        "Thought: found\nAction: Subtask Complete\n<report>RELAY</report>",
        "Thought: use relay\nAction: go to desk 1",
        "Thought: finish\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Mas),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .unwrap();
    assert!(episode.success);
    assert_eq!(env.resets, 2);
    assert!(client.requests[1].messages[1].content.contains("RELAY"));
    assert!(
        !client.requests[2]
            .messages
            .iter()
            .any(|message| message.content.contains("RELAY"))
    );
    assert!(
        !client.requests[1]
            .messages
            .iter()
            .any(|message| message.content.contains("found"))
    );
}

#[tokio::test]
async fn t09_persistent_relay_remains_in_the_downstream_first_observation() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Mas,
        false,
    )
    .unwrap();
    let mut condition = Condition::official(Benchmark::Alfworld, Protocol::Mas);
    condition.factors.relay_visibility = RelayVisibility::Persistent;
    let mut client = ScriptedClient::new(&[
        "Thought: found\nAction: Subtask Complete\n<report>RELAY</report>",
        "Thought: use relay\nAction: go to desk 1",
        "Thought: finish\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&condition, &config, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert!(client.requests[2].messages[1].content.contains("RELAY"));
    assert!(
        !client.requests[2]
            .messages
            .last()
            .unwrap()
            .content
            .contains("RELAY")
    );
}

#[tokio::test]
async fn t09_each_factor_changes_its_own_execution_surface() {
    let mas = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Mas,
        false,
    )
    .unwrap();

    let mut carry = Condition::official(Benchmark::Alfworld, Protocol::Mas);
    carry.factors.env_between = EnvBetween::Carry;
    let mut client = ScriptedClient::new(&[
        "Thought: report\nAction: Subtask Complete\n<report>R</report>",
        "Thought: done\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&carry, &mas, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert_eq!(env.resets, 1, "D2 changes only the inter-stage reset");

    let mut terminal = Condition::official(Benchmark::Alfworld, Protocol::Mas);
    terminal.factors.terminal_scope = TerminalScope::Episode;
    let mut client = ScriptedClient::new(&["Thought: done\nAction: win"]);
    let mut env = ScriptedEnv::default();
    run_episode(&terminal, &mas, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert_eq!(
        client.requests.len(),
        1,
        "D3 stops the episode after a terminal action"
    );

    let mut processed = Condition::official(Benchmark::Alfworld, Protocol::Mas);
    processed.factors.history_action = HistoryAction::Processed;
    let mut client = ScriptedClient::new(&[
        "Thought: act\nAction: <go to desk 1>\nignored",
        "Thought: report\nAction: Subtask Complete\n<report>R</report>",
        "Thought: done\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&processed, &mas, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert_eq!(
        client.requests[1].messages[2].content,
        "Thought: act\nAction: go to desk 1"
    );

    let contextflow = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Contextflow,
        false,
    )
    .unwrap();
    let mut fixed = Condition::official(Benchmark::Alfworld, Protocol::Contextflow);
    fixed.factors.max_tokens = MaxTokensPolicy::Fixed512;
    fixed.factors.executor_rule6 = ExecutorRule6::Excluded;
    let mut client = ScriptedClient::new(&[
        "Thought: report\nAction: Subtask Complete\n<report>R</report>",
        "Thought: done\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&fixed, &contextflow, "", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert_eq!(
        client.requests[1].max_tokens, 512,
        "D5 overrides only the output limit"
    );
    assert!(
        !client.requests[1].messages[0]
            .content
            .contains("6. You MUST take"),
        "D6 removes the numbered executor rule"
    );

    let mut once = Condition::official(Benchmark::Alfworld, Protocol::Mas);
    once.factors.fewshot_injection = FewshotInjection::Once;
    let mut client = ScriptedClient::new(&[
        "Thought: report\nAction: Subtask Complete\n<report>R</report>",
        "Thought: done\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&once, &mas, "SHOT", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert!(client.requests[0].messages[1].content.starts_with("SHOT"));
    assert!(
        !client.requests[1].messages[1].content.contains("SHOT"),
        "D8 injects once"
    );

    let mut per_stage = Condition::official(Benchmark::Alfworld, Protocol::Contextflow);
    per_stage.factors.fewshot_injection = FewshotInjection::PerStage;
    let mut client = ScriptedClient::new(&[
        "Thought: report\nAction: Subtask Complete\n<report>R</report>",
        "Thought: done\nAction: win",
    ]);
    let mut env = ScriptedEnv::default();
    run_episode(&per_stage, &contextflow, "SHOT", 0, &mut client, &mut env)
        .await
        .unwrap();
    assert!(
        client.requests[1]
            .messages
            .last()
            .unwrap()
            .content
            .starts_with("SHOT"),
        "D8 per-stage injection appears at the new stage boundary"
    );
}

#[tokio::test]
async fn t23_handoff_calls_are_traced_without_becoming_environment_steps() {
    for protocol in [Protocol::Mas, Protocol::Contextflow] {
        let config = OfficialConfig::load(
            yu2026::config::PromptSet::Qwen2_5_7b,
            Benchmark::Alfworld,
            protocol,
            false,
        )
        .unwrap();
        let mut client = ScriptedClient::new(&[
            "Thought: found\nAction: Subtask Complete\n<report>RELAY</report>",
            "Thought: finish\nAction: win",
        ]);
        let mut env = ScriptedEnv::default();
        let episode = run_episode(
            &Condition::official(Benchmark::Alfworld, protocol),
            &config,
            "",
            0,
            &mut client,
            &mut env,
        )
        .await
        .unwrap();
        assert_eq!(episode.steps.len(), 2, "{protocol:?}");
        let handoff = serde_json::to_value(&episode.steps[0]).unwrap();
        assert_eq!(handoff["kind"], "handoff", "{protocol:?}");
        assert_eq!(handoff["processed_action"], "", "{protocol:?}");
        assert_eq!(handoff["done"], false, "{protocol:?}");
        assert!(!handoff["messages"].as_array().unwrap().is_empty());
        assert!(handoff["raw_response"].as_str().unwrap().contains("RELAY"));
        assert_eq!(
            serde_json::to_value(&episode.steps[1]).unwrap()["kind"],
            "env"
        );
    }

    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Sas,
        false,
    )
    .unwrap();
    let mut client = ScriptedClient::new(&["Thought: done\nAction: final answer"]);
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Sas),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .unwrap();
    assert_eq!(
        serde_json::to_value(&episode.steps[0]).unwrap()["kind"],
        "final_answer"
    );
    assert!(env.actions.is_empty());
}

#[tokio::test]
async fn t24_execution_error_preserves_partial_trace_and_actual_counts() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Sas,
        false,
    )
    .unwrap();
    let mut client = FailsAfterOneReply {
        calls: 0,
        context_overflow: false,
    };
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Sas),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .expect("operational failures should return a recordable episode");
    assert!(
        episode
            .error
            .as_deref()
            .unwrap()
            .contains("connection lost")
    );
    assert_eq!(episode.steps.len(), 1);
    let json = serde_json::to_value(&episode).unwrap();
    assert_eq!(json["n_llm_calls"], 2);
    assert_eq!(json["n_ctx_overflow"], 0);
    assert_eq!(json["n_truncated"], 1);
}

#[tokio::test]
async fn t26_step_trace_carries_reply_accounting_metadata() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Sas,
        false,
    )
    .unwrap();
    let mut client = FailsAfterOneReply {
        calls: 0,
        context_overflow: false,
    };
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Sas),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .unwrap();
    let trace = serde_json::to_value(&episode.steps[0]).unwrap();
    assert_eq!(trace["prompt_tokens"], 13);
    assert_eq!(trace["completion_tokens"], 5);
    assert_eq!(trace["truncated"], true);
    assert_eq!(trace["cache_hit"], false);
    assert!(trace["latency_ms"].is_number());
}

#[tokio::test]
async fn t26_context_overflow_is_counted_on_the_error_episode() {
    let config = OfficialConfig::load(
        yu2026::config::PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Sas,
        false,
    )
    .unwrap();
    let mut client = FailsAfterOneReply {
        calls: 0,
        context_overflow: true,
    };
    let mut env = ScriptedEnv::default();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Sas),
        &config,
        "",
        0,
        &mut client,
        &mut env,
    )
    .await
    .unwrap();
    assert_eq!(episode.n_ctx_overflow, 1);
    assert_eq!(episode.n_truncated, 1);
    assert_eq!(episode.n_llm_calls, 2);
}
