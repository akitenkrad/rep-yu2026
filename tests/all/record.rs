use yu2026::config::{Benchmark, Condition, PromptSet, Protocol};
use yu2026::record::{FinalMetrics, Recorder, RunParameters, reference_for};
use yu2026::tasks::effective_partial;
use yu2026::topology::Episode;

#[test]
fn t21_runvault_scratch_run_contains_verified_artifacts() {
    let condition = Condition::official(Benchmark::Alfworld, Protocol::Sas);
    let parameters = RunParameters {
        condition: &condition,
        prompt_set: PromptSet::Qwen2_5_7b,
        fewshot: false,
        model: "mock-qwen2.5-7b",
        model_digest: Some("test-digest"),
        provider: "ollama",
        repeat_index: 0,
        partial: true,
        selected_positions: &[0],
        webshop_goals_sha256: None,
        anthropic_max_tokens: 16_000,
        effort: "low",
        price_in: None,
        price_out: None,
    };
    let recorder = Recorder::start(&parameters, true).unwrap();
    assert!(
        recorder
            .dir()
            .to_string_lossy()
            .contains("results/_scratch/yu2026")
    );
    let directory = recorder
        .finish(
            FinalMetrics {
                success_rate: Some(0.0),
                mean_reward: Some(0.0),
                n_errors: 0,
                n_ctx_overflow: 0,
                n_truncated: 0,
                n_completed: 1,
                n_attempted: 1,
                tokens_in: 0,
                tokens_out: 0,
                n_cache_hits: 0,
                cost_usd: 0.0,
            },
            None,
        )
        .unwrap();
    assert!(directory.join("run.json").is_file());
    assert!(directory.join("manifest.csv").is_file());
    assert!(directory.join("artifacts/episodes.jsonl").is_file());
    assert!(directory.join("artifacts/tasks.csv").is_file());
}

#[test]
fn t25_failed_run_omits_success_metrics_and_records_error_episode_progress() {
    let condition = Condition::official(Benchmark::Alfworld, Protocol::Sas);
    let parameters = RunParameters {
        condition: &condition,
        prompt_set: PromptSet::Qwen2_5_7b,
        fewshot: false,
        model: "mock-qwen2.5-7b",
        model_digest: Some("test-digest"),
        provider: "ollama",
        repeat_index: 25,
        partial: false,
        selected_positions: &(0..134).collect::<Vec<_>>(),
        webshop_goals_sha256: None,
        anthropic_max_tokens: 16_000,
        effort: "low",
        price_in: None,
        price_out: None,
    };
    let mut recorder = Recorder::start(&parameters, true).unwrap();
    let error_episode = Episode {
        success: false,
        reward: 0.0,
        error: Some("LLM transport failed: disconnected".into()),
        n_ctx_overflow: 0,
        n_truncated: 1,
        n_llm_calls: 2,
        reports: Vec::new(),
        steps: Vec::new(),
    };
    recorder
        .record_execution_error("alfworld-0", &error_episode)
        .unwrap();
    let directory = recorder
        .fail(
            FinalMetrics {
                success_rate: None,
                mean_reward: None,
                n_errors: 1,
                n_ctx_overflow: 0,
                n_truncated: 1,
                n_completed: 0,
                n_attempted: 1,
                tokens_in: 13,
                tokens_out: 5,
                n_cache_hits: 0,
                cost_usd: 0.25,
            },
            "execution",
            "no tasks completed",
        )
        .unwrap();

    let status: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("status.json")).unwrap()).unwrap();
    assert_eq!(status["state"], "failed");
    let metrics = std::fs::read_to_string(directory.join("metrics.csv")).unwrap();
    assert!(!metrics.contains("success_rate"));
    assert!(!metrics.contains("mean_reward"));
    assert!(metrics.contains("n_completed"));
    assert!(metrics.contains("n_attempted"));
    assert!(metrics.contains("tokens_in"));
    assert!(metrics.contains("tokens_out"));

    let episodes = std::fs::read_to_string(directory.join("artifacts/episodes.jsonl")).unwrap();
    let line: serde_json::Value = serde_json::from_str(episodes.trim()).unwrap();
    assert_eq!(line["status"], "execution_error");
    assert!(line["error"].as_str().unwrap().contains("disconnected"));
    let tasks = std::fs::read_to_string(directory.join("artifacts/tasks.csv")).unwrap();
    assert!(tasks.lines().next().unwrap().contains("n_env_steps"));
    assert!(tasks.lines().next().unwrap().contains("n_llm_calls"));
    assert!(tasks.contains("alfworld-0,execution_error,,,0,2"));
    assert_eq!(tasks.matches("task_id,status").count(), 1);

    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["parameters"]["partial"], false);
    assert_eq!(
        config["parameters"]["selected_positions"]
            .as_array()
            .unwrap()
            .len(),
        134
    );
    let display_as_partial = effective_partial(false, 1, 134);
    assert!(display_as_partial);
    assert!(
        reference_for(
            "qwen2.5:7b-instruct-fp16",
            PromptSet::Qwen2_5_7b,
            Benchmark::Alfworld,
            Protocol::Sas,
            false,
            display_as_partial,
            false,
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn t21_references_cover_main_fewshot_and_ablation_but_not_partial_or_claude() {
    let fewshot = reference_for(
        "qwen2.5:7b-instruct-fp16",
        PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Mas,
        true,
        false,
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(fewshot.success_rate, 0.624);
    let ablation = reference_for(
        "gpt-4o-mini-2024-07-18",
        PromptSet::FourOMini,
        Benchmark::Webshop,
        Protocol::SasPlan,
        false,
        false,
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ablation.mean_reward, Some(0.492));
    assert!(
        reference_for(
            "qwen2.5:7b-instruct-fp16",
            PromptSet::Qwen2_5_7b,
            Benchmark::Alfworld,
            Protocol::Mas,
            false,
            true,
            false,
        )
        .unwrap()
        .is_none()
    );
    assert!(
        reference_for(
            "claude-opus-5-6",
            PromptSet::FourOMini,
            Benchmark::Alfworld,
            Protocol::Mas,
            false,
            false,
            true,
        )
        .unwrap()
        .is_none()
    );
}
