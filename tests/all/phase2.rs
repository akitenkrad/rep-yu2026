use std::fs;
use std::path::{Path, PathBuf};
use yu2026::config::{
    Benchmark, EnvBetween, ExecutorRule6, HistoryAction, MaxTokensPolicy, Protocol,
    RelayVisibility, TerminalScope, default_sweep_labels, sweep_condition,
};

use yu2026::llm::Provider;
use yu2026::metrics::{behaviour_for_episodes, ensure_comparable, read_runs, summarize_method};
use yu2026::plot::{PlotPoint, write_comparison_svg};
use yu2026::report::{ReportOptions, generate_report};
use yu2026::runner::{ReproducePlanOptions, reproduction_plan};
use yu2026::stats::{
    GainVerdict, Interval, TaskSamples, gain_verdict, paired_bootstrap, quantile_type7,
    summarize_repeats,
};
use yu2026::topology::{Episode, StepKind, StepTrace};

#[test]
fn t15_repeat_summary_uses_sample_and_population_standard_deviation() {
    let summary = summarize_repeats(&[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(summary.mean, 2.0);
    assert!((summary.sample_std_dev.unwrap() - 1.0).abs() < 1e-12);
    assert!((summary.population_std_dev.unwrap() - (2.0_f64 / 3.0).sqrt()).abs() < 1e-12);

    let singleton = summarize_repeats(&[0.75]).unwrap();
    assert_eq!(singleton.mean, 0.75);
    assert_eq!(singleton.sample_std_dev, None);
    assert_eq!(singleton.population_std_dev, None);
    assert!(summarize_repeats(&[]).is_none());
}

#[test]
fn t15_gain_is_the_difference_between_repeat_means() {
    let contextflow = summarize_repeats(&[0.2, 0.4, 0.6]).unwrap();
    let mas = summarize_repeats(&[0.7, 0.8, 0.9]).unwrap();
    assert!((mas.mean - contextflow.mean - 0.4).abs() < 1e-12);
}

#[test]
fn t16_paired_bootstrap_is_reproducible_and_reports_the_contingency_table() {
    let left = vec![
        TaskSamples::new("a", [Some(1.0)]),
        TaskSamples::new("b", [Some(1.0)]),
        TaskSamples::new("c", [Some(0.0)]),
        TaskSamples::new("d", [Some(0.0)]),
    ];
    let right = vec![
        TaskSamples::new("a", [Some(1.0)]),
        TaskSamples::new("b", [Some(0.0)]),
        TaskSamples::new("c", [Some(1.0)]),
        TaskSamples::new("d", [Some(0.0)]),
    ];
    let first = paired_bootstrap(&left, &right, 10_000, 7).unwrap();
    let second = paired_bootstrap(&left, &right, 10_000, 7).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.n_pairs, 4);
    assert_eq!(first.contingency.both_success, 1);
    assert_eq!(first.contingency.left_only_success, 1);
    assert_eq!(first.contingency.right_only_success, 1);
    assert_eq!(first.contingency.both_failure, 1);
    assert_eq!(first.excluded_task_ids, Vec::<String>::new());
}

#[test]
fn t16_constant_paired_difference_has_zero_width_interval_and_averages_repeats_first() {
    let left = vec![
        TaskSamples::new("a", [Some(0.5), Some(0.7)]),
        TaskSamples::new("b", [Some(0.2), Some(0.4)]),
    ];
    let right = vec![
        TaskSamples::new("a", [Some(0.1), Some(0.3)]),
        TaskSamples::new("b", [Some(-0.2), Some(0.0)]),
    ];
    let result = paired_bootstrap(&left, &right, 10_000, 0).unwrap();
    assert!((result.estimate - 0.4).abs() < 1e-12);
    assert!((result.interval.lower - 0.4).abs() < 1e-12);
    assert!((result.interval.upper - 0.4).abs() < 1e-12);
}

#[test]
fn t16_type7_quantile_uses_linear_interpolation() {
    let values = vec![0.0, 10.0, 20.0, 30.0];
    assert_eq!(quantile_type7(&values, 0.25).unwrap(), 7.5);
    assert_eq!(quantile_type7(&values, 0.5).unwrap(), 15.0);
    assert_eq!(quantile_type7(&values, 0.975).unwrap(), 29.25);
}

#[test]
fn t16_gain_verdict_covers_all_three_values_and_reports_sign_uncertainty() {
    let consistent = gain_verdict(0.2, Interval::new(0.1, 0.3), 0.25);
    assert_eq!(consistent.verdict, GainVerdict::Consistent);
    assert!(consistent.ci_excludes_zero);

    let direction = gain_verdict(0.4, Interval::new(0.3, 0.5), 0.2);
    assert_eq!(direction.verdict, GainVerdict::SameDirection);
    assert!(direction.ci_excludes_zero);

    let inconsistent = gain_verdict(-0.2, Interval::new(-0.3, -0.1), 0.2);
    assert_eq!(inconsistent.verdict, GainVerdict::Inconsistent);

    let wide = gain_verdict(0.1, Interval::new(-0.2, 0.3), 0.2);
    assert_eq!(wide.verdict, GainVerdict::Consistent);
    assert!(!wide.ci_excludes_zero);
    assert_eq!(wide.sign_note(), Some("inconclusive about the sign"));
}

#[test]
fn t27_sweep_points_change_only_the_documented_factors() {
    assert_eq!(
        default_sweep_labels(Benchmark::Alfworld),
        ["M1", "M2", "M3", "M4", "M5", "C1", "C2", "C3"]
    );
    assert_eq!(
        default_sweep_labels(Benchmark::Webshop),
        ["M1", "M3", "M4", "M5"]
    );

    let m5 = sweep_condition(Benchmark::Alfworld, "M5").unwrap();
    assert_eq!(m5.condition.protocol, Protocol::Mas);
    assert_eq!(
        m5.condition.factors.relay_visibility,
        RelayVisibility::Persistent
    );
    assert_eq!(m5.condition.factors.env_between, EnvBetween::Carry);
    assert_eq!(m5.condition.factors.terminal_scope, TerminalScope::Episode);
    assert_eq!(
        m5.condition.factors.history_action,
        HistoryAction::Processed
    );
    assert_eq!(m5.condition.factors.max_tokens, MaxTokensPolicy::Official);
    assert_eq!(
        m5.changed_factors,
        [
            "relay_visibility",
            "env_between",
            "terminal_scope",
            "history_action"
        ]
    );

    let c3 = sweep_condition(Benchmark::Alfworld, "C3").unwrap();
    assert_eq!(c3.condition.protocol, Protocol::Contextflow);
    assert_eq!(c3.condition.factors.env_between, EnvBetween::Carry);
    assert_eq!(c3.condition.factors.executor_rule6, ExecutorRule6::Excluded);
    assert_eq!(c3.condition.factors.max_tokens, MaxTokensPolicy::Fixed512);
    assert_eq!(c3.changed_factors, ["executor_rule6", "max_tokens"]);

    assert!(sweep_condition(Benchmark::Webshop, "M2").is_err());
    assert!(sweep_condition(Benchmark::Webshop, "C1").is_err());

    for (label, expected) in [
        ("M0", vec![]),
        ("M1", vec!["relay_visibility"]),
        ("M2", vec!["env_between"]),
        ("M3", vec!["terminal_scope"]),
        ("M4", vec!["history_action"]),
        (
            "M5",
            vec![
                "relay_visibility",
                "env_between",
                "terminal_scope",
                "history_action",
            ],
        ),
        ("C1", vec!["env_between"]),
        ("C2", vec!["executor_rule6"]),
        ("C3", vec!["executor_rule6", "max_tokens"]),
    ] {
        let point = sweep_condition(Benchmark::Alfworld, label).unwrap();
        assert_eq!(point.changed_factors, expected, "{label}");
        let official =
            yu2026::config::Condition::official(Benchmark::Alfworld, point.condition.protocol);
        let before = serde_json::to_value(official.factors).unwrap();
        let after = serde_json::to_value(point.condition.factors).unwrap();
        let actual = before
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, value)| after[*key] != **value)
            .map(|(key, _)| key.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            actual,
            expected
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            "{label}"
        );
    }
}

#[test]
fn report_rate_counts_untagged_reports_but_not_a_bare_completion() {
    let rate = |action: &str| {
        let episode = Episode {
            success: false,
            reward: 0.0,
            error: None,
            n_ctx_overflow: 0,
            n_truncated: 0,
            n_llm_calls: 1,
            reports: Vec::new(),
            steps: vec![trace(StepKind::Handoff, 0, action, "", false)],
        };
        behaviour_for_episodes(Benchmark::Webshop, Protocol::Contextflow, &[episode], 60)
            .report_rate
    };
    assert_eq!(rate("Subtask Complete\nProduct 1: B012345678"), Some(1.0));
    assert_eq!(rate("Subtask Complete"), Some(0.0));
    assert_eq!(rate("subtask complete\n<report></report>"), Some(0.0));
}

#[test]
fn behaviour_metrics_follow_the_recorded_episode_definitions() {
    let report = "<report>Check fridge 1 and B012345678</report>";
    let episode = Episode {
        success: true,
        reward: 1.0,
        error: None,
        n_ctx_overflow: 0,
        n_truncated: 0,
        n_llm_calls: 50,
        reports: vec![report.to_owned()],
        steps: vec![
            trace(StepKind::Env, 0, "take apple 1 from fridge 1", "", false),
            trace(StepKind::Handoff, 0, "", report, false),
            trace(StepKind::Env, 1, "look", "I will inspect FRIDGE 1", false),
        ],
    };
    let summary = behaviour_for_episodes(Benchmark::Alfworld, Protocol::Mas, &[episode], 50);
    assert_eq!(summary.report_rate, Some(1.0));
    assert_eq!(summary.upstream_manipulation_rate, Some(1.0));
    assert_eq!(summary.relay_restatement_denominator, 1);
    assert_eq!(summary.relay_restated_rate, Some(1.0));
    assert_eq!(summary.mean_steps, 3.0);
    assert_eq!(summary.budget_exhaustion_rate, 1.0);
}

#[test]
fn webshop_double_purchase_requires_two_completed_buy_now_environment_steps() {
    let episode = Episode {
        success: false,
        reward: 0.0,
        error: None,
        n_ctx_overflow: 0,
        n_truncated: 0,
        n_llm_calls: 3,
        reports: vec!["(no report)".to_owned()],
        steps: vec![
            trace(StepKind::Env, 0, "click[Buy Now]", "", true),
            trace(StepKind::Env, 0, "click[Buy Now]", "", true),
            trace(StepKind::Handoff, 0, "", "(no report)", false),
        ],
    };
    let summary = behaviour_for_episodes(Benchmark::Webshop, Protocol::Mas, &[episode], 60);
    assert_eq!(summary.report_rate, Some(0.0));
    assert_eq!(summary.double_purchase_rate, Some(1.0));
    assert_eq!(summary.upstream_manipulation_rate, Some(1.0));
    assert_eq!(summary.relay_restatement_denominator, 0);
    assert_eq!(summary.relay_restated_rate, None);
}

#[test]
fn relay_restatement_requires_identifier_boundaries_and_ignores_template_headings() {
    let boundary_episode = Episode {
        success: false,
        reward: 0.0,
        error: None,
        n_ctx_overflow: 0,
        n_truncated: 0,
        n_llm_calls: 2,
        reports: Vec::new(),
        steps: vec![
            trace(
                StepKind::Handoff,
                0,
                "",
                "<report>Target object 1: inspect fridge 1</report>",
                false,
            ),
            trace(StepKind::Env, 1, "look", "Inspect fridge 10", false),
        ],
    };
    let boundary =
        behaviour_for_episodes(Benchmark::Alfworld, Protocol::Mas, &[boundary_episode], 50);
    assert_eq!(boundary.relay_restatement_denominator, 1);
    assert_eq!(boundary.relay_restated_rate, Some(0.0));

    let heading_only_episode = Episode {
        success: false,
        reward: 0.0,
        error: None,
        n_ctx_overflow: 0,
        n_truncated: 0,
        n_llm_calls: 2,
        reports: Vec::new(),
        steps: vec![
            trace(
                StepKind::Handoff,
                0,
                "",
                "<report>Target object 1: Product 1: Receptacle 2:</report>",
                false,
            ),
            trace(
                StepKind::Env,
                1,
                "look",
                "Object 1 product 1 receptacle 2",
                false,
            ),
        ],
    };
    let heading_only = behaviour_for_episodes(
        Benchmark::Alfworld,
        Protocol::Mas,
        &[heading_only_episode],
        50,
    );
    assert_eq!(heading_only.relay_restatement_denominator, 0);
    assert_eq!(heading_only.relay_restated_rate, None);
}

#[test]
fn relay_insufficient_mas_emits_all_mas_behaviour_metrics() {
    let episode = Episode {
        success: false,
        reward: 0.0,
        error: None,
        n_ctx_overflow: 0,
        n_truncated: 0,
        n_llm_calls: 2,
        reports: Vec::new(),
        steps: vec![
            trace(StepKind::Env, 0, "take apple 1 from fridge 1", "", false),
            trace(
                StepKind::Handoff,
                0,
                "",
                "<report>Inspect fridge 1</report>",
                false,
            ),
            trace(StepKind::Env, 1, "look", "Inspect fridge 1", false),
        ],
    };
    let summary = behaviour_for_episodes(
        Benchmark::Alfworld,
        Protocol::MasRelayInsufficient,
        std::slice::from_ref(&episode),
        50,
    );
    assert_eq!(summary.report_rate, Some(1.0));
    assert_eq!(summary.upstream_manipulation_rate, Some(1.0));
    assert_eq!(summary.relay_restatement_denominator, 1);
    assert_eq!(summary.relay_restated_rate, Some(1.0));

    let root = temporary_root("relay-insufficient-behaviour");
    synthetic_run_with_protocol(
        &root,
        "relay-insufficient",
        "relay-insufficient",
        Protocol::MasRelayInsufficient,
        "same-digest",
        None,
    );
    fs::write(
        root.join("relay-insufficient/artifacts/episodes.jsonl"),
        format!(
            "{}\n",
            serde_json::json!({
                "task_id": "alfworld-0",
                "status": "ok",
                "episode": episode,
            })
        ),
    )
    .unwrap();
    let scan = read_runs(&root, false).unwrap();
    assert_eq!(scan.runs[0].behaviour.report_rate, Some(1.0));
    assert_eq!(scan.runs[0].behaviour.upstream_manipulation_rate, Some(1.0));
    assert_eq!(scan.runs[0].behaviour.relay_restated_rate, Some(1.0));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn run_reader_accepts_the_repeated_header_of_earlier_runs() {
    let root = temporary_root("repeated-header");
    synthetic_webshop_run(&root, "early", Protocol::Sas, "goals");
    let path = root.join("early/artifacts/tasks.csv");
    let body = fs::read_to_string(&path).unwrap();
    let header = body.lines().next().unwrap().to_owned();
    fs::write(&path, format!("{header}\n{body}")).unwrap();
    let scan = read_runs(&root, false).unwrap();
    assert!(scan.excluded.is_empty(), "{:?}", scan.excluded);
    assert_eq!(scan.runs[0].tasks.len(), 100);
}

#[test]
fn run_reader_rejects_each_invalid_shape_and_keeps_the_newest_duplicate() {
    let root = temporary_root("reader");
    synthetic_run(
        &root,
        "old",
        "old",
        "finished",
        false,
        134,
        TaskShape::Complete,
        "2026-01-02T10:00:00+09:00",
        "digest-a",
        None,
    );
    synthetic_run(
        &root,
        "new",
        "new",
        "finished",
        false,
        134,
        TaskShape::Complete,
        "2026-01-02T09:00:00Z",
        "digest-a",
        None,
    );
    synthetic_run(
        &root,
        "partial",
        "partial",
        "finished",
        true,
        134,
        TaskShape::Complete,
        "2026-01-03T00:00:00Z",
        "digest-a",
        None,
    );
    synthetic_run(
        &root,
        "failed",
        "failed",
        "failed",
        false,
        134,
        TaskShape::Complete,
        "2026-01-03T00:00:00Z",
        "digest-a",
        None,
    );
    synthetic_run(
        &root,
        "short",
        "short",
        "finished",
        false,
        133,
        TaskShape::Complete,
        "2026-01-03T00:00:00Z",
        "digest-a",
        None,
    );
    synthetic_run(
        &root,
        "missing",
        "missing",
        "finished",
        false,
        134,
        TaskShape::Missing,
        "2026-01-03T00:00:00Z",
        "digest-a",
        None,
    );
    synthetic_run(
        &root,
        "duplicate",
        "duplicate",
        "finished",
        false,
        134,
        TaskShape::Duplicate,
        "2026-01-03T00:00:00Z",
        "digest-a",
        None,
    );

    let scan = read_runs(&root, false).unwrap();
    assert_eq!(scan.runs.len(), 1);
    assert_eq!(scan.runs[0].run_uid, "new");
    let reasons = scan
        .excluded
        .iter()
        .map(|item| item.reason.as_str())
        .collect::<Vec<_>>();
    assert!(reasons.iter().any(|reason| reason.contains("superseded")));
    assert!(reasons.iter().any(|reason| reason.contains("partial=true")));
    assert!(reasons.iter().any(|reason| reason.contains("state=failed")));
    assert!(
        reasons
            .iter()
            .any(|reason| reason.contains("n_attempted=133"))
    );
    assert!(
        reasons
            .iter()
            .any(|reason| reason.contains("missing task ids"))
    );
    assert!(
        reasons
            .iter()
            .any(|reason| reason.contains("duplicate task id"))
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn method_summary_excludes_execution_errors_and_reports_failure_assumption_separately() {
    let root = temporary_root("errors");
    synthetic_run(
        &root,
        "errors",
        "errors",
        "finished",
        false,
        134,
        TaskShape::OneError,
        "2026-01-01T00:00:00Z",
        "digest-a",
        None,
    );
    let scan = read_runs(&root, false).unwrap();
    let summary = summarize_method(&scan.runs).unwrap();
    assert_eq!(summary.run_summaries[0].n_errors, 1);
    assert!((summary.run_summaries[0].success_rate.unwrap() - 132.0 / 133.0).abs() < 1e-12);
    assert!(
        (summary.run_summaries[0]
            .success_rate_errors_as_failure
            .unwrap()
            - 132.0 / 134.0)
            .abs()
            < 1e-12
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn comparison_rejects_different_model_digests_and_webshop_goal_hashes() {
    let root = temporary_root("compatibility");
    synthetic_run(
        &root,
        "a",
        "a",
        "finished",
        false,
        134,
        TaskShape::Complete,
        "2026-01-01T00:00:00Z",
        "digest-a",
        None,
    );
    synthetic_run_with_protocol(&root, "b", "b", Protocol::Mas, "digest-b", None);
    let scan = read_runs(&root, false).unwrap();
    assert_eq!(scan.runs.len(), 2);
    assert!(
        ensure_comparable(&scan.runs[0], &scan.runs[1])
            .unwrap_err()
            .to_string()
            .contains("model digest")
    );

    let web_root = temporary_root("goals");
    synthetic_webshop_run(&web_root, "wa", Protocol::Contextflow, "goals-a");
    synthetic_webshop_run(&web_root, "wb", Protocol::Mas, "goals-b");
    let web_scan = read_runs(&web_root, false).unwrap();
    assert!(
        ensure_comparable(&web_scan.runs[0], &web_scan.runs[1])
            .unwrap_err()
            .to_string()
            .contains("goals SHA-256")
    );
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(web_root).unwrap();
}

#[test]
fn report_runs_end_to_end_and_writes_four_csv_files_and_svg() {
    let root = temporary_root("report");
    for (uid, protocol) in [
        ("sas", Protocol::Sas),
        ("contextflow", Protocol::Contextflow),
        ("mas", Protocol::Mas),
    ] {
        synthetic_run_with_protocol(&root, uid, uid, protocol, "same-digest", None);
    }
    let outcome = generate_report(&ReportOptions {
        results_root: root.clone(),
        from_scratch: false,
        model: Some("qwen2.5:7b-instruct-fp16".to_owned()),
        benches: vec![Benchmark::Alfworld],
        table: 9,
        fewshot: false,
        bootstrap: 250,
        seed: 11,
        x1: true,
        scratch: true,
    })
    .unwrap();
    assert!(outcome.markdown.contains("# Reproduction report"));
    assert!(outcome.markdown.contains("MAS - contextflow"));
    assert!(outcome.markdown.contains("M0 - contextflow"));
    for filename in [
        "methods.csv",
        "differences.csv",
        "behaviour.csv",
        "sources.csv",
        "comparison.svg",
    ] {
        assert!(
            outcome
                .run_directory
                .join("artifacts")
                .join(filename)
                .is_file(),
            "{filename}"
        );
    }
    assert!(outcome.run_directory.to_string_lossy().contains("_scratch"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn every_difference_reports_sign_uncertainty_without_requiring_a_paper_value() {
    let root = temporary_root("difference-sign");
    for (uid, protocol) in [
        ("sas", Protocol::Sas),
        ("contextflow", Protocol::Contextflow),
        ("mas", Protocol::Mas),
    ] {
        synthetic_run_with_protocol(&root, uid, uid, protocol, "same-digest", None);
    }
    let outcome = generate_report(&ReportOptions {
        results_root: root.clone(),
        from_scratch: false,
        model: Some("qwen2.5:7b-instruct-fp16".to_owned()),
        benches: vec![Benchmark::Alfworld],
        table: 9,
        fewshot: false,
        bootstrap: 50,
        seed: 0,
        x1: true,
        scratch: true,
    })
    .unwrap();
    let rows = csv_rows(&outcome.run_directory.join("artifacts/differences.csv"));
    let row = rows
        .iter()
        .find(|row| row["comparison"] == "MAS - SAS" && row["metric"] == "success_rate")
        .unwrap();
    assert_eq!(row["paper"], "");
    assert_eq!(row["verdict"], "");
    assert_eq!(row["ci_excludes_zero"], "false");
    assert_eq!(row["sign_note"], "inconclusive about the sign");
    assert!(
        outcome
            .markdown
            .lines()
            .find(|line| line.contains("MAS - SAS") && line.contains("success_rate"))
            .unwrap()
            .contains("inconclusive about the sign")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn reward_differences_leave_the_binary_contingency_table_empty() {
    let root = temporary_root("reward-contingency");
    for (uid, protocol) in [
        ("sas", Protocol::Sas),
        ("contextflow", Protocol::Contextflow),
        ("mas", Protocol::Mas),
    ] {
        synthetic_webshop_run(&root, uid, protocol, "same-goals");
    }
    let outcome = generate_report(&ReportOptions {
        results_root: root.clone(),
        from_scratch: false,
        model: Some("qwen2.5:7b-instruct-fp16".to_owned()),
        benches: vec![Benchmark::Webshop],
        table: 9,
        fewshot: false,
        bootstrap: 50,
        seed: 0,
        x1: false,
        scratch: true,
    })
    .unwrap();
    let rows = csv_rows(&outcome.run_directory.join("artifacts/differences.csv"));
    let reward = rows
        .iter()
        .find(|row| row["comparison"] == "MAS - contextflow" && row["metric"] == "mean_reward")
        .unwrap();
    for column in [
        "both_success",
        "left_only_success",
        "right_only_success",
        "both_failure",
    ] {
        assert_eq!(reward[column], "", "{column}");
    }
    let success = rows
        .iter()
        .find(|row| row["comparison"] == "MAS - contextflow" && row["metric"] == "success_rate")
        .unwrap();
    assert!(!success["both_success"].is_empty());
    let reward_markdown = outcome
        .markdown
        .lines()
        .find(|line| line.contains("MAS - contextflow") && line.contains("mean_reward"))
        .unwrap();
    assert!(reward_markdown.ends_with("|  |"));
    let svg = fs::read_to_string(outcome.run_directory.join("artifacts/comparison.svg")).unwrap();
    assert!(svg.contains("success"));
    assert!(svg.contains("reward"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn report_metrics_use_run_scope_structured_names_and_declared_patterns() {
    let root = temporary_root("report-metric-names");
    for (uid, protocol) in [
        ("sas", Protocol::Sas),
        ("contextflow", Protocol::Contextflow),
        ("mas", Protocol::Mas),
    ] {
        synthetic_run_with_protocol(&root, uid, uid, protocol, "same-digest", None);
    }
    let outcome = generate_report(&ReportOptions {
        results_root: root.clone(),
        from_scratch: false,
        model: Some("qwen2.5:7b-instruct-fp16".to_owned()),
        benches: vec![Benchmark::Alfworld],
        table: 9,
        fewshot: false,
        bootstrap: 50,
        seed: 0,
        x1: false,
        scratch: true,
    })
    .unwrap();
    let rows = csv_rows(&outcome.run_directory.join("metrics.csv"));
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| row["scope"] == "run"));
    for prefix in ["gain", "gain_ci_lower", "gain_ci_upper", "n_pairs"] {
        assert!(rows.iter().any(|row| {
            row["name"] == format!("{prefix}.alfworld.mas_minus_contextflow.success_rate")
        }));
    }
    let meta: serde_json::Value =
        serde_json::from_slice(&fs::read(outcome.run_directory.join("metrics.meta.json")).unwrap())
            .unwrap();
    let patterns = meta["patterns"].as_array().unwrap();
    for prefix in ["gain", "gain_ci_lower", "gain_ci_upper", "n_pairs"] {
        let matched = patterns
            .iter()
            .find(|entry| {
                entry["pattern"] == format!("{prefix}.{{benchmark}}.{{comparison}}.{{metric}}")
            })
            .unwrap();
        assert!(
            matched["meaning"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        );
        assert!(matched["n_matched"].as_u64().unwrap() > 0);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn comparison_plot_labels_metrics_has_a_legend_and_scales_for_twenty_points() {
    let root = temporary_root("plot-layout");
    let path = root.join("comparison.svg");
    let points = (0..20)
        .map(|index| PlotPoint {
            label: format!(
                "method {index} {}",
                if index % 2 == 0 { "success" } else { "reward" }
            ),
            estimate: 0.5,
            lower: 0.4,
            upper: 0.6,
            paper: (index % 3 == 0).then_some(0.55),
        })
        .collect::<Vec<_>>();
    write_comparison_svg(&path, &points).unwrap();
    let svg = fs::read_to_string(path).unwrap();
    assert!(svg.contains("success"));
    assert!(svg.contains("reward"));
    assert!(svg.contains("Replication estimate and 95% CI"));
    assert!(svg.contains("Paper value"));
    let width_start = svg.find("width=\"").unwrap() + "width=\"".len();
    let width_end = svg[width_start..].find('"').unwrap() + width_start;
    assert!(svg[width_start..width_end].parse::<u32>().unwrap() > 900);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn t26_reproduce_plan_uses_provider_defaults_repeat_indices_and_usable_run_skips() {
    let root = temporary_root("reproduce-plan");
    synthetic_run_with_protocol(&root, "mas", "mas", Protocol::Mas, "digest", None);
    let scan = read_runs(&root, false).unwrap();
    let local = reproduction_plan(
        &ReproducePlanOptions {
            table: 9,
            benches: vec![Benchmark::Alfworld],
            model: "qwen2.5:7b-instruct-fp16".to_owned(),
            provider: Provider::Ollama,
            fewshot: false,
            repeats: None,
        },
        &scan.runs,
    )
    .unwrap();
    assert_eq!(local.points.len(), 3);
    assert!(
        local
            .points
            .iter()
            .find(|p| p.protocol == Protocol::Mas)
            .unwrap()
            .skip
    );
    assert!(local.points.iter().all(|point| point.repeat_index == 0));

    let paid = reproduction_plan(
        &ReproducePlanOptions {
            table: 3,
            benches: vec![Benchmark::Alfworld],
            model: "gpt-4o-mini-2024-07-18".to_owned(),
            provider: Provider::Openai,
            fewshot: false,
            repeats: None,
        },
        &[],
    )
    .unwrap();
    assert_eq!(
        paid.points
            .iter()
            .map(|point| point.repeat_index)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!(
        paid.points
            .iter()
            .all(|point| point.protocol == Protocol::SasPlan)
    );

    assert!(
        reproduction_plan(
            &ReproducePlanOptions {
                table: 9,
                benches: vec![Benchmark::Webshop],
                model: "qwen2.5:7b-instruct-fp16".to_owned(),
                provider: Provider::Ollama,
                fewshot: true,
                repeats: Some(1),
            },
            &[],
        )
        .is_err()
    );
    fs::remove_dir_all(root).unwrap();
}

fn trace(
    kind: StepKind,
    stage: usize,
    action: &str,
    response_or_thought: &str,
    done: bool,
) -> StepTrace {
    StepTrace {
        kind,
        worker: format!("worker-{stage}"),
        stage,
        step: 0,
        messages: Vec::new(),
        raw_response: response_or_thought.to_owned(),
        thought: response_or_thought.to_owned(),
        raw_action: action.to_owned(),
        processed_action: action.to_owned(),
        observation: String::new(),
        reward: 0.0,
        done,
        prompt_tokens: 0,
        completion_tokens: 0,
        truncated: false,
        cache_hit: false,
        latency_ms: 0,
    }
}

#[derive(Clone, Copy)]
enum TaskShape {
    Complete,
    Missing,
    Duplicate,
    OneError,
}

fn temporary_root(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "yu2026-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn csv_rows(path: &Path) -> Vec<std::collections::BTreeMap<String, String>> {
    csv::Reader::from_path(path)
        .unwrap()
        .deserialize()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn synthetic_run(
    root: &Path,
    directory: &str,
    uid: &str,
    state: &str,
    partial: bool,
    attempted: usize,
    shape: TaskShape,
    finished_at: &str,
    digest: &str,
    goals: Option<&str>,
) {
    synthetic_run_full(
        root,
        directory,
        uid,
        Benchmark::Alfworld,
        Protocol::Contextflow,
        state,
        partial,
        attempted,
        shape,
        finished_at,
        digest,
        goals,
    )
}

fn synthetic_run_with_protocol(
    root: &Path,
    directory: &str,
    uid: &str,
    protocol: Protocol,
    digest: &str,
    goals: Option<&str>,
) {
    synthetic_run_full(
        root,
        directory,
        uid,
        Benchmark::Alfworld,
        protocol,
        "finished",
        false,
        134,
        TaskShape::Complete,
        "2026-01-04T00:00:00Z",
        digest,
        goals,
    )
}

fn synthetic_webshop_run(root: &Path, uid: &str, protocol: Protocol, goals: &str) {
    synthetic_run_full(
        root,
        uid,
        uid,
        Benchmark::Webshop,
        protocol,
        "finished",
        false,
        100,
        TaskShape::Complete,
        "2026-01-01T00:00:00Z",
        "same-digest",
        Some(goals),
    )
}

#[allow(clippy::too_many_arguments)]
fn synthetic_run_full(
    root: &Path,
    directory: &str,
    uid: &str,
    benchmark: Benchmark,
    protocol: Protocol,
    state: &str,
    partial: bool,
    attempted: usize,
    shape: TaskShape,
    finished_at: &str,
    digest: &str,
    goals: Option<&str>,
) {
    let dir = root.join(directory);
    fs::create_dir_all(dir.join("artifacts")).unwrap();
    let condition = yu2026::config::Condition::official(benchmark, protocol);
    let selected = (0..benchmark.total_tasks()).collect::<Vec<_>>();
    let config = serde_json::json!({
        "run_uid": uid,
        "parameters": {
            "condition": condition,
            "prompt_set": "qwen2.5-7b",
            "fewshot": false,
            "model": "qwen2.5:7b-instruct-fp16",
            "model_digest": digest,
            "provider": "ollama",
            "repeat_index": 0,
            "partial": partial,
            "selected_positions": selected,
            "webshop_goals_sha256": goals,
            "anthropic_max_tokens": 16000,
            "effort": "low",
            "price_in": null,
            "price_out": null
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    let status = serde_json::json!({
        "run_uid": uid,
        "state": state,
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": finished_at,
        "exit_code": if state == "finished" { Some(0) } else { None },
    });
    fs::write(
        dir.join("status.json"),
        serde_json::to_vec_pretty(&status).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("metrics.csv"),
        format!("run_uid,step,step_unit,scope,name,value\n{uid},,,run,n_attempted,{attempted}\n"),
    )
    .unwrap();
    let mut tasks = String::from("task_id,status,success,reward,n_env_steps,n_llm_calls,error\n");
    let total = benchmark.total_tasks();
    for index in 0..total {
        if matches!(shape, TaskShape::Missing) && index + 1 == total {
            continue;
        }
        let id_number = match benchmark {
            Benchmark::Alfworld => index,
            Benchmark::Webshop => index + 5,
        };
        let id = format!("{}-{id_number}", benchmark.as_str());
        if matches!(shape, TaskShape::OneError) && index + 1 == total {
            tasks.push_str(&format!("{id},execution_error,,,0,0,transport\n"));
        } else {
            let success = index < total - 2;
            tasks.push_str(&format!("{id},ok,{success},{},1,1,\n", f64::from(success)));
        }
    }
    if matches!(shape, TaskShape::Duplicate) {
        tasks.push_str(&format!("{}-0,ok,false,0,1,1,\n", benchmark.as_str()));
    }
    fs::write(dir.join("artifacts/tasks.csv"), tasks).unwrap();
    fs::write(dir.join("artifacts/episodes.jsonl"), "").unwrap();
}
