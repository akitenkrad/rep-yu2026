use std::collections::BTreeMap;

use yu2026::config::{
    Benchmark, Condition, EnvBetween, ExecutorRule6, FewshotInjection, HistoryAction,
    MaxTokensPolicy, PromptSet, RelayVisibility, TerminalScope,
};
use yu2026::env::alfworld::process_action as process_alfworld_action;
use yu2026::env::webshop::{PageState, sha256_file, transition, validate_fixed_task_instructions};
use yu2026::llm::anthropic::{Effort, build_request_plan};
use yu2026::llm::cache::{CacheIdentity, cache_key};
use yu2026::llm::ollama::{
    REQUEST_TIMEOUT, is_context_overflow, ollama_retryable, parse_response, request_body,
};
use yu2026::llm::openai::request_body as openai_request_body;
use yu2026::llm::pricing::lookup;
use yu2026::llm::{ChatMessage, ChatRequest, Provider, validate_paid_gate};
use yu2026::progress::{ProgressSnapshot, format_progress_line};
use yu2026::prompts::{OfficialConfig, verify_official_files};
use yu2026::react::{HistoryEntry, ReactInput, build_messages, parse};
use yu2026::tasks::{
    TaskId, communication_failure_streak, effective_partial, load, select_positions,
};

#[test]
fn t01_alfworld_uses_all_official_valid_unseen_tasks_in_order() {
    let tasks = load(Benchmark::Alfworld).expect("official ALFWorld task list should load");
    assert_eq!(tasks.len(), 134);
    assert_eq!(tasks[0].id, TaskId::Alfworld(0));
    assert!(tasks[0].text.contains("look at bowl under the desklamp"));
    assert_eq!(tasks[133].id, TaskId::Alfworld(133));

    let counts = tasks.iter().fold(BTreeMap::new(), |mut counts, task| {
        *counts.entry(task.kind.clone()).or_insert(0usize) += 1;
        counts
    });
    assert_eq!(counts["pick_clean_then_place"], 31);
    assert_eq!(counts["pick_and_place"], 24);
    assert_eq!(counts["pick_heat_then_place"], 23);
    assert_eq!(counts["pick_cool_then_place"], 21);
    assert_eq!(counts["look_at_obj"], 18);
    assert_eq!(counts["pick_two_obj"], 17);
}

#[test]
fn t02_webshop_is_exactly_goal_indices_5_through_104() {
    let tasks = load(Benchmark::Webshop).expect("WebShop task list should load");
    assert_eq!(tasks.len(), 100);
    assert_eq!(tasks.first().unwrap().id, TaskId::Webshop(5));
    assert_eq!(tasks.last().unwrap().id, TaskId::Webshop(104));
}

#[test]
fn t06_official_prompts_match_the_checked_in_sha256_manifest() {
    let verified = verify_official_files().expect("all official prompt files should match");
    assert_eq!(verified, 48);

    let cfg = OfficialConfig::load(
        PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        yu2026::config::Protocol::Mas,
        false,
    )
    .unwrap();
    assert_eq!(cfg.total_budget(), 50);
    assert_eq!(cfg.stage_budgets(), vec![25, 25]);
    assert_eq!(cfg.max_tokens, 512);
}

#[test]
fn t07_react_messages_match_official_layer_and_step_order() {
    let input = ReactInput {
        task: "TASK",
        observation: "OBS1",
        task_prompt: "TASKSYS",
        role_prompt: "ROLESYS",
        history: vec![HistoryEntry {
            observation_in: "OBS0".into(),
            thought: "t0".into(),
            action: "a0".into(),
            observation_out: "OBS1".into(),
        }],
        inbox: vec![("up".into(), "REPORT".into())],
        few_shots: "SHOTS",
        force_few_shots: false,
        memory_context: "",
        step_number: 1,
        max_steps: 25,
    };
    let messages = build_messages(&input);
    assert_eq!(messages.len(), 4);
    assert!(
        messages[0]
            .content
            .starts_with("Use the following format for every response:")
    );
    assert!(messages[0].content.ends_with("ROLESYS"));
    assert_eq!(messages[1].content, "Task: TASK\n\nObservation: OBS0");
    assert_eq!(messages[2].content, "Thought: t0\nAction: a0");
    assert_eq!(
        messages[3].content,
        "Observation: OBS1\n\nMessages from teammates:\n  [up]: REPORT\n[Step 2/25]"
    );
}

#[test]
fn t08_react_parser_matches_official_edge_cases() {
    let parsed = parse("Thought: first\nsecond\nAction: call(\n  x=1\n)\nMessage: hello");
    assert_eq!(parsed.thought, "first\nsecond");
    assert_eq!(parsed.action, "call(\n  x=1\n)");
    assert_eq!(parsed.message.as_deref(), Some("hello"));

    let missing = parse("Thought: deliberate\nMessage: relay\nlast fallback");
    assert_eq!(missing.action, "last fallback");

    let labels_only = parse("Thought: deliberate\nMessage: relay");
    assert_eq!(labels_only.action, "");
}

#[test]
fn t09_factor_defaults_are_the_official_behaviour_and_independent() {
    let base = Condition::official(Benchmark::Alfworld, yu2026::config::Protocol::Mas);
    assert_eq!(base.factors.relay_visibility, RelayVisibility::FirstStep);
    assert_eq!(base.factors.env_between, EnvBetween::Reset);
    assert_eq!(base.factors.terminal_scope, TerminalScope::Worker);
    assert_eq!(base.factors.history_action, HistoryAction::Raw);
    assert_eq!(base.factors.max_tokens, MaxTokensPolicy::Official);
    assert_eq!(base.factors.executor_rule6, ExecutorRule6::Excluded);
    assert_eq!(base.factors.fewshot_injection, FewshotInjection::PerWorker);

    let mut changed = base.clone();
    changed.factors.relay_visibility = RelayVisibility::Persistent;
    let before = serde_json::to_value(base.factors).unwrap();
    let after = serde_json::to_value(changed.factors).unwrap();
    let changed_keys = before
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, value)| after[*key] != **value)
        .map(|(key, _)| key.as_str())
        .collect::<Vec<_>>();
    assert_eq!(changed_keys, ["relay_visibility"]);
}

#[test]
fn t10_ollama_body_contains_every_required_deterministic_parameter() {
    let req = ChatRequest {
        messages: vec![ChatMessage::system("sys"), ChatMessage::user("hello")],
        max_tokens: 512,
        repeat_index: 2,
    };
    let body = request_body("qwen2.5:7b-instruct-fp16", &req);
    assert_eq!(body["stream"], false);
    assert_eq!(body["truncate"], false);
    assert_eq!(body["shift"], false);
    assert_eq!(body["keep_alive"], "30m");
    assert_eq!(body["options"]["temperature"], 0.0);
    assert_eq!(body["options"]["seed"], 0);
    assert_eq!(body["options"]["num_ctx"], 32768);
    assert_eq!(body["options"]["num_predict"], 512);
}

#[test]
fn t11_ollama_classifies_context_overflow_and_length_stop() {
    assert!(is_context_overflow(
        400,
        "prompt is longer than the context length"
    ));
    assert!(!is_context_overflow(
        500,
        "prompt is longer than the context length"
    ));

    let reply = parse_response(serde_json::json!({
        "message": {"role": "assistant", "content": "partial"},
        "done": true,
        "done_reason": "length",
        "prompt_eval_count": 100,
        "eval_count": 512
    }))
    .unwrap();
    assert_eq!(reply.content, "partial");
    assert!(reply.truncated);
    assert_eq!(reply.stop_reason, "length");
}

#[test]
fn t11_ollama_rejects_a_response_at_the_context_boundary() {
    let error = parse_response(serde_json::json!({
        "message": {"role": "assistant", "content": "x"},
        "done": true,
        "done_reason": "stop",
        "prompt_eval_count": 32767,
        "eval_count": 1
    }))
    .unwrap_err();
    assert!(matches!(error, yu2026::llm::LlmError::ContextOverflow));
}

#[test]
fn t10_openai_uses_chat_completions_system_role_and_max_completion_tokens() {
    let req = ChatRequest {
        messages: vec![ChatMessage::system("sys"), ChatMessage::user("hello")],
        max_tokens: 512,
        repeat_index: 0,
    };
    let body = openai_request_body("gpt-4o-mini-2024-07-18", &req);
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["max_completion_tokens"], 512);
    assert!(body.get("max_tokens").is_none());
    assert_eq!(body["temperature"], 0.0);
}

#[test]
fn t10_anthropic_request_plan_omits_sampling_and_records_effort() {
    let req = ChatRequest {
        messages: vec![ChatMessage::system("sys"), ChatMessage::user("hello")],
        max_tokens: 512,
        repeat_index: 0,
    };
    let plan = build_request_plan("claude-opus-5-6", &req, 16_000, Effort::Low).unwrap();
    assert_eq!(plan.system.as_deref(), Some("sys"));
    assert_eq!(plan.max_tokens, 16_000);
    assert_eq!(plan.effort, Effort::Low);
    let json = serde_json::to_value(plan).unwrap();
    assert!(json.get("temperature").is_none());
    assert!(json.get("top_p").is_none());
    assert!(json.get("top_k").is_none());
}

#[test]
fn t10_pricing_table_contains_only_confirmed_claude_models() {
    let opus = lookup("claude-opus-5-6").unwrap();
    assert_eq!(
        (opus.input_per_million, opus.output_per_million),
        (4.0, 20.0)
    );
    let sonnet = lookup("claude-sonnet-5-6").unwrap();
    assert_eq!(
        (sonnet.input_per_million, sonnet.output_per_million),
        (2.0, 10.0)
    );
    assert!(lookup("claude-haiku-5-5").is_none());
    assert!(lookup("gpt-4o-mini-2024-07-18").is_none());
}

#[test]
fn t12_paid_provider_gate_fails_before_credentials_or_network() {
    assert!(validate_paid_gate(Provider::Openai, None, Some(1.0), None, None).is_err());
    assert!(validate_paid_gate(Provider::Openai, Some("gpt-x"), Some(1.0), None, None,).is_err());
    assert!(
        validate_paid_gate(
            Provider::Anthropic,
            Some("claude-opus-5-6"),
            None,
            None,
            None,
        )
        .is_err()
    );
    assert!(
        validate_paid_gate(
            Provider::Anthropic,
            Some("claude-opus-5-6"),
            Some(1.0),
            None,
            None,
        )
        .is_ok()
    );
}

#[test]
fn t12_cache_identity_changes_for_repeat_and_all_request_parameters() {
    let req = ChatRequest {
        messages: vec![ChatMessage::user("same")],
        max_tokens: 512,
        repeat_index: 0,
    };
    let base = CacheIdentity::new(Provider::Ollama, "model", Some("digest"), "endpoint", &req);
    let mut repeated = base.clone();
    repeated.request.repeat_index = 1;
    assert_ne!(cache_key(&base), cache_key(&repeated));
    let mut changed = base.clone();
    changed.request.max_tokens = 1024;
    assert_ne!(cache_key(&base), cache_key(&changed));
    let changed_provider_options = base
        .clone()
        .with_provider_options(serde_json::json!({"effort": "high"}));
    assert_ne!(cache_key(&base), cache_key(&changed_provider_options));
}

#[test]
fn t26_cache_key_is_stable_for_the_existing_identity_schema() {
    let request = ChatRequest {
        messages: vec![ChatMessage::system("system"), ChatMessage::user("hello")],
        max_tokens: 512,
        repeat_index: 3,
    };
    let identity = CacheIdentity::new(
        Provider::Ollama,
        "qwen2.5:7b-instruct-fp16",
        Some("sha256:digest"),
        "http://localhost:11434/api/chat",
        &request,
    )
    .with_provider_options(serde_json::json!({
        "keep_alive": "30m",
        "num_ctx": 32768,
        "seed": 0,
        "shift": false,
        "temperature": 0.0,
        "truncate": false
    }));
    assert_eq!(
        cache_key(&identity),
        "a6dd3595add888acc19f4d0bd4575286510da0884390ce6d23c86ffdbab20a27"
    );
}

#[test]
fn t26_legacy_cached_reply_defaults_cache_hit_without_changing_its_schema() {
    let reply: yu2026::llm::Reply = serde_json::from_value(serde_json::json!({
        "content": "cached",
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "stop_reason": "stop",
        "truncated": false,
        "cost_usd": 0.0
    }))
    .unwrap();
    assert!(!reply.cache_hit);
}

#[test]
fn t27_ollama_retries_only_transport_and_5xx_up_to_three_times() {
    assert_eq!(REQUEST_TIMEOUT, std::time::Duration::from_secs(600));
    assert!(ollama_retryable(1, None, true));
    assert!(ollama_retryable(2, Some(503), false));
    assert!(ollama_retryable(3, Some(503), false));
    assert!(!ollama_retryable(4, Some(503), false));
    assert!(!ollama_retryable(1, Some(400), false));
    assert!(!ollama_retryable(1, Some(429), false));
}

#[test]
fn t28_cli_rejects_tasks_with_limit_before_starting_a_run() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_yu2026"))
        .args([
            "--scratch",
            "run",
            "--bench",
            "alfworld",
            "--proto",
            "sas",
            "--tasks",
            "0,27,54",
            "--limit",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot be used with '--limit"));

    let duplicate = std::process::Command::new(env!("CARGO_BIN_EXE_yu2026"))
        .args([
            "--scratch",
            "run",
            "--bench",
            "alfworld",
            "--proto",
            "sas",
            "--tasks",
            "0,0",
        ])
        .output()
        .unwrap();
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("duplicate task position 0"));
}

#[test]
fn t28_task_positions_are_ordered_unique_in_range_and_exclusive() {
    assert_eq!(
        select_positions(100, Some(&[0, 27, 54]), None, 0).unwrap(),
        [0, 27, 54]
    );
    assert!(select_positions(100, Some(&[2, 2]), None, 0).is_err());
    assert!(select_positions(100, Some(&[100]), None, 0).is_err());
    assert!(select_positions(100, Some(&[0]), Some(1), 0).is_err());
    assert!(select_positions(100, Some(&[0]), None, 1).is_err());
    assert!(!effective_partial(false, 100, 100));
    assert!(effective_partial(false, 99, 100));
    assert!(effective_partial(true, 3, 3));
}

#[test]
fn t29_webshop_fixed_sessions_and_goals_digest_are_verified() {
    let check = validate_fixed_task_instructions("same", "same", "different").unwrap();
    assert!(check.same_goal_matches);
    assert!(check.next_goal_differs);
    assert!(validate_fixed_task_instructions("a", "b", "c").is_err());
    assert!(validate_fixed_task_instructions("a", "a", "a").is_err());

    let path = std::env::temp_dir().join(format!(
        "yu2026-goals-sha-{}-{}.json",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    std::fs::write(&path, b"fixed goals\n").unwrap();
    assert_eq!(
        sha256_file(&path).unwrap(),
        "5d2ba07efd518385a971c7442509d6ff40303aff4e9e4347a0a6fa5ad2a7e85e"
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn t30_progress_line_contains_task_stage_steps_elapsed_and_cost() {
    let line = format_progress_line(&ProgressSnapshot {
        completed: 4,
        total: 100,
        task_id: "webshop-9".into(),
        stage: 1,
        step: 6,
        n_env_steps: 5,
        n_llm_calls: 7,
        elapsed_secs: 65,
        cost_usd: 1.25,
    });
    assert_eq!(
        line,
        "progress 4/100 task=webshop-9 stage=2 step=7 env_steps=5 llm_calls=7 elapsed=65s cost_usd=1.250000"
    );
}

#[test]
fn t25_three_consecutive_communication_failures_abort_and_other_errors_reset() {
    let mut streak = 0;
    streak = communication_failure_streak(streak, true);
    assert_eq!(streak, 1);
    streak = communication_failure_streak(streak, true);
    assert_eq!(streak, 2);
    assert!(streak < 3);
    streak = communication_failure_streak(streak, false);
    assert_eq!(streak, 0);
    for _ in 0..3 {
        streak = communication_failure_streak(streak, true);
    }
    assert_eq!(streak, 3);
}

#[test]
fn t13_alfworld_action_processing_matches_official() {
    assert_eq!(
        process_alfworld_action(" <put apple 1 in/on bowl 2>\nignored"),
        "move apple 1 to bowl 2"
    );
    assert_eq!(process_alfworld_action("OK. go to desk 1"), "go to desk 1");
    assert_eq!(process_alfworld_action("think: inspect"), "think: inspect");
}

#[test]
fn t14_webshop_transition_rejects_invalid_state_without_mutation() {
    let state = PageState::initial("fixed_5_0");
    let err = transition(&state, "click[Buy Now]").unwrap_err();
    assert_eq!(
        err.observation,
        "Invalid action: Buy Now is only available on an item page."
    );
    assert_eq!(err.state, state);
}

#[test]
fn t22_alfworld_messages_do_not_leak_gamefile_or_won() {
    let task = load(Benchmark::Alfworld).unwrap().remove(0);
    let gamefile = task.gamefile.as_deref().unwrap();
    let messages = build_messages(&ReactInput {
        task: &task.text,
        observation: "room observation",
        task_prompt: "actions",
        role_prompt: "role",
        history: Vec::new(),
        inbox: Vec::new(),
        few_shots: "",
        force_few_shots: false,
        memory_context: "",
        step_number: 0,
        max_steps: 50,
    });
    let serialized = serde_json::to_string(&messages).unwrap();
    assert!(!serialized.contains(gamefile));
    assert!(!serialized.contains("\"won\""));
}
