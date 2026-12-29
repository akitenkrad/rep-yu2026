use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;
use runvault::{Origin, Run, RunOptions};
use serde::Deserialize;

use crate::config::{Benchmark, Condition, Protocol, sweep_condition};
use crate::metrics::{
    BehaviourSummary, ExcludedRun, RunData, ensure_comparable, read_runs, summarize_method,
};
use crate::plot::{PlotPoint, write_comparison_svg};
use crate::stats::{
    GainAssessment, PairedBootstrap, TaskSamples, gain_verdict, method_consistent,
    paired_bootstrap, summarize_repeats,
};

#[derive(Debug, Clone)]
pub struct ReportOptions {
    pub results_root: PathBuf,
    pub from_scratch: bool,
    pub model: Option<String>,
    pub benches: Vec<Benchmark>,
    pub table: usize,
    pub fewshot: bool,
    pub bootstrap: usize,
    pub seed: u64,
    pub x1: bool,
    pub scratch: bool,
}

#[derive(Debug, Clone)]
pub struct ReportOutcome {
    pub markdown: String,
    pub run_directory: PathBuf,
}

#[derive(Debug, Clone)]
struct MethodRow {
    model: String,
    benchmark: Benchmark,
    method: String,
    metric: &'static str,
    estimate: f64,
    sample_std_dev: Option<f64>,
    population_std_dev: Option<f64>,
    lower: f64,
    upper: f64,
    paper: Option<f64>,
    verdict: Option<&'static str>,
    n_errors: usize,
    run_uids: Vec<String>,
    run_values: Vec<RunValue>,
}

#[derive(Debug, Clone)]
struct RunValue {
    run_uid: String,
    repeat_index: usize,
    value: Option<f64>,
    errors_as_failure: Option<f64>,
    n_errors: usize,
}

#[derive(Debug, Clone)]
struct DifferenceRow {
    model: String,
    benchmark: Benchmark,
    comparison: String,
    metric: &'static str,
    primary: bool,
    estimate: f64,
    lower: f64,
    upper: f64,
    paper: Option<f64>,
    assessment: Option<GainAssessment>,
    ci_excludes_zero: bool,
    n_pairs: usize,
    excluded_task_ids: Vec<String>,
    error_as_failure: Option<f64>,
    both_success: Option<usize>,
    left_only: Option<usize>,
    right_only: Option<usize>,
    both_failure: Option<usize>,
}

#[derive(Debug, Clone)]
struct BehaviourRow {
    model: String,
    benchmark: Benchmark,
    method: String,
    metric: &'static str,
    value: Option<f64>,
    denominator: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct ReferenceRow {
    model: String,
    prompt_set: String,
    benchmark: String,
    protocol: String,
    fewshot: bool,
    success_rate: f64,
    mean_reward: Option<f64>,
    source: String,
}

#[derive(Debug, Deserialize)]
struct GainReferenceRow {
    model: String,
    benchmark: String,
    metric: String,
    gain: f64,
    source: String,
}

pub fn generate_report(options: &ReportOptions) -> anyhow::Result<ReportOutcome> {
    anyhow::ensure!(
        matches!(options.table, 3 | 4 | 9),
        "--table must be 3, 4, or 9"
    );
    anyhow::ensure!(options.bootstrap > 0, "--bootstrap must be positive");
    let scan = read_runs(&options.results_root, options.from_scratch)?;
    let benches = if options.benches.is_empty() {
        vec![Benchmark::Alfworld, Benchmark::Webshop]
    } else {
        options.benches.clone()
    };
    if options.fewshot && benches.contains(&Benchmark::Webshop) {
        anyhow::bail!("WebShop has no few-shot condition");
    }
    let mut models = scan
        .runs
        .iter()
        .filter(|run| benches.contains(&run.condition.benchmark) && run.fewshot == options.fewshot)
        .map(|run| run.model.clone())
        .collect::<BTreeSet<_>>();
    if let Some(model) = &options.model {
        models.clear();
        models.insert(model.clone());
    }
    if models.is_empty() {
        models.insert(
            options
                .model
                .clone()
                .unwrap_or_else(|| "missing".to_owned()),
        );
    }

    let references = reference_rows()?;
    let gains = gain_reference_rows()?;
    let mut methods = Vec::new();
    let mut differences = Vec::new();
    let mut behaviours = Vec::new();
    let mut missing = Vec::new();
    let mut used_uids = BTreeSet::new();
    let mut plot_points = Vec::new();

    for model in models {
        for &benchmark in &benches {
            let protocols = table_protocols(options.table);
            let mut available: Vec<(Protocol, Vec<&RunData>)> = Vec::new();
            for &protocol in protocols {
                let official = Condition::official(benchmark, protocol);
                let selected = scan
                    .runs
                    .iter()
                    .filter(|run| {
                        run.model == model
                            && run.condition == official
                            && run.fewshot == options.fewshot
                    })
                    .collect::<Vec<_>>();
                if selected.is_empty() {
                    missing.push(format!(
                        "{} / {} / {}",
                        model,
                        benchmark.as_str(),
                        method_name(protocol)
                    ));
                    continue;
                }
                ensure_one_condition(&selected)?;
                for run in &selected {
                    used_uids.insert(run.run_uid.clone());
                }
                add_method_rows(
                    &mut methods,
                    &mut behaviours,
                    &mut plot_points,
                    &references,
                    &model,
                    benchmark,
                    protocol,
                    &selected,
                    options,
                )?;
                available.push((protocol, selected));
            }
            for &(left_protocol, right_protocol, label) in table_comparisons(options.table) {
                let left = available
                    .iter()
                    .find(|(protocol, _)| *protocol == left_protocol)
                    .map(|(_, runs)| runs.as_slice());
                let right = available
                    .iter()
                    .find(|(protocol, _)| *protocol == right_protocol)
                    .map(|(_, runs)| runs.as_slice());
                let (Some(left), Some(right)) = (left, right) else {
                    continue;
                };
                for left_run in left {
                    for right_run in right {
                        ensure_comparable(left_run, right_run)?;
                    }
                }
                add_difference_rows(
                    &mut differences,
                    &gains,
                    &model,
                    benchmark,
                    label,
                    left,
                    right,
                    options,
                )?;
            }
            if options.x1 {
                add_x1_rows(
                    &mut methods,
                    &mut differences,
                    &mut behaviours,
                    &mut plot_points,
                    &mut missing,
                    &mut used_uids,
                    &scan.runs,
                    &model,
                    benchmark,
                    options,
                )?;
            }
        }
    }
    let markdown = render_markdown(
        options,
        &methods,
        &differences,
        &behaviours,
        &missing,
        &scan.excluded,
        &used_uids,
    );
    let mut run = start_report_run(options)?;
    let run_directory = run.dir().to_path_buf();
    let artifacts = run_directory.join("artifacts");
    fs::create_dir_all(&artifacts)?;
    write_methods(&artifacts.join("methods.csv"), &methods)?;
    write_differences(&artifacts.join("differences.csv"), &differences)?;
    write_behaviour(&artifacts.join("behaviour.csv"), &behaviours)?;
    write_sources(
        &artifacts.join("sources.csv"),
        &scan.runs,
        &scan.excluded,
        &used_uids,
    )?;
    write_comparison_svg(&artifacts.join("comparison.svg"), &plot_points)?;
    for row in &differences {
        let suffix = format!(
            "{}.{}.{}",
            row.benchmark.as_str(),
            comparison_component(&row.comparison),
            row.metric
        );
        for (prefix, value) in [
            ("gain", row.estimate),
            ("gain_ci_lower", row.lower),
            ("gain_ci_upper", row.upper),
            ("n_pairs", row.n_pairs as f64),
        ] {
            run.log_metric(format!("{prefix}.{suffix}"), value)
                .scope("run")
                .send()?;
        }
    }
    run.finish()?;
    Ok(ReportOutcome {
        markdown,
        run_directory,
    })
}

fn comparison_component(value: &str) -> String {
    value
        .split(" - ")
        .map(name_component)
        .collect::<Vec<_>>()
        .join("_minus_")
}

fn name_component(value: &str) -> String {
    let mut result = String::new();
    for character in value.chars() {
        if character.is_ascii_alphanumeric() {
            result.push(character.to_ascii_lowercase());
        } else if !result.ends_with('_') {
            result.push('_');
        }
    }
    result.trim_matches('_').to_owned()
}

fn table_protocols(table: usize) -> &'static [Protocol] {
    match table {
        3 => &[Protocol::Sas, Protocol::SasPlan],
        4 => &[Protocol::Mas, Protocol::MasRelayInsufficient],
        _ => &[Protocol::Sas, Protocol::Contextflow, Protocol::Mas],
    }
}

fn table_comparisons(table: usize) -> &'static [(Protocol, Protocol, &'static str)] {
    match table {
        3 => &[(Protocol::SasPlan, Protocol::Sas, "SAS-Plan - SAS")],
        4 => &[(
            Protocol::MasRelayInsufficient,
            Protocol::Mas,
            "relay-insufficient - MAS",
        )],
        _ => &[
            (Protocol::Mas, Protocol::Contextflow, "MAS - contextflow"),
            (Protocol::Mas, Protocol::Sas, "MAS - SAS"),
            (Protocol::Contextflow, Protocol::Sas, "contextflow - SAS"),
        ],
    }
}

fn method_name(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Sas => "SAS",
        Protocol::Contextflow => "contextflow",
        Protocol::Mas => "MAS",
        Protocol::SasPlan => "SAS-Plan",
        Protocol::MasRelayInsufficient => "relay-insufficient",
    }
}

fn ensure_one_condition(runs: &[&RunData]) -> anyhow::Result<()> {
    let Some(first) = runs.first() else {
        return Ok(());
    };
    let mut first_identity = first.parameters.clone();
    first_identity
        .as_object_mut()
        .context("parameters are not an object")?
        .remove("repeat_index");
    let mut repeats = BTreeSet::new();
    for run in runs {
        let mut identity = run.parameters.clone();
        identity
            .as_object_mut()
            .context("parameters are not an object")?
            .remove("repeat_index");
        anyhow::ensure!(
            identity == first_identity,
            "runs selected for one method have different complete conditions"
        );
        anyhow::ensure!(
            repeats.insert(run.repeat_index),
            "runs selected for one method repeat repeat_index {}",
            run.repeat_index
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_method_rows(
    methods: &mut Vec<MethodRow>,
    behaviours: &mut Vec<BehaviourRow>,
    plot_points: &mut Vec<PlotPoint>,
    references: &[ReferenceRow],
    model: &str,
    benchmark: Benchmark,
    protocol: Protocol,
    runs: &[&RunData],
    options: &ReportOptions,
) -> anyhow::Result<()> {
    let owned = runs.iter().map(|run| (*run).clone()).collect::<Vec<_>>();
    let summary = summarize_method(&owned)?;
    let errors = summary.run_summaries.iter().map(|run| run.n_errors).sum();
    for (metric, repeat_summary) in [
        ("success_rate", summary.success_rate),
        ("mean_reward", summary.mean_reward),
    ] {
        if benchmark == Benchmark::Alfworld && metric == "mean_reward" {
            continue;
        }
        let Some(repeat_summary) = repeat_summary else {
            continue;
        };
        let samples = task_samples(runs, metric == "mean_reward");
        let bootstrap = paired_bootstrap(&samples, &samples, options.bootstrap, options.seed)?;
        let interval = bootstrap.left_interval;
        let paper = method_reference(
            references,
            model,
            &runs[0].prompt_set,
            benchmark,
            protocol,
            options.fewshot,
            metric,
        );
        let verdict = paper.map(|value| {
            if method_consistent(interval, value) {
                "consistent"
            } else {
                "inconsistent"
            }
        });
        methods.push(MethodRow {
            model: model.to_owned(),
            benchmark,
            method: method_name(protocol).to_owned(),
            metric,
            estimate: repeat_summary.mean,
            sample_std_dev: repeat_summary.sample_std_dev,
            population_std_dev: repeat_summary.population_std_dev,
            lower: interval.lower,
            upper: interval.upper,
            paper,
            verdict,
            n_errors: errors,
            run_uids: runs.iter().map(|run| run.run_uid.clone()).collect(),
            run_values: summary
                .run_summaries
                .iter()
                .map(|run| RunValue {
                    run_uid: run.run_uid.clone(),
                    repeat_index: run.repeat_index,
                    value: if metric == "success_rate" {
                        run.success_rate
                    } else {
                        run.mean_reward
                    },
                    errors_as_failure: (metric == "success_rate")
                        .then_some(run.success_rate_errors_as_failure)
                        .flatten(),
                    n_errors: run.n_errors,
                })
                .collect(),
        });
        plot_points.push(PlotPoint {
            label: format!(
                "{} / {} {}",
                benchmark.as_str(),
                method_name(protocol),
                plot_metric_name(metric)
            ),
            estimate: repeat_summary.mean,
            lower: interval.lower,
            upper: interval.upper,
            paper,
        });
    }
    add_behaviour_rows(behaviours, model, benchmark, protocol, runs);
    Ok(())
}

fn add_behaviour_rows(
    rows: &mut Vec<BehaviourRow>,
    model: &str,
    benchmark: Benchmark,
    protocol: Protocol,
    runs: &[&RunData],
) {
    let summaries = runs.iter().map(|run| &run.behaviour).collect::<Vec<_>>();
    let values = |pick: fn(&BehaviourSummary) -> Option<f64>| {
        let values = summaries
            .iter()
            .filter_map(|summary| pick(summary))
            .collect::<Vec<_>>();
        summarize_repeats(&values).map(|summary| summary.mean)
    };
    for (metric, value, denominator) in [
        ("report_rate", values(|s| s.report_rate), None),
        (
            "double_purchase_rate",
            values(|s| s.double_purchase_rate),
            None,
        ),
        (
            "upstream_manipulation_rate",
            values(|s| s.upstream_manipulation_rate),
            None,
        ),
        (
            "relay_restated_rate",
            values(|s| s.relay_restated_rate),
            Some(
                summaries
                    .iter()
                    .map(|s| s.relay_restatement_denominator)
                    .sum(),
            ),
        ),
        ("mean_steps", values(|s| Some(s.mean_steps)), None),
        (
            "budget_exhaustion_rate",
            values(|s| Some(s.budget_exhaustion_rate)),
            None,
        ),
    ] {
        rows.push(BehaviourRow {
            model: model.to_owned(),
            benchmark,
            method: method_name(protocol).to_owned(),
            metric,
            value,
            denominator,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn add_difference_rows(
    rows: &mut Vec<DifferenceRow>,
    gains: &[GainReferenceRow],
    model: &str,
    benchmark: Benchmark,
    label: &str,
    left: &[&RunData],
    right: &[&RunData],
    options: &ReportOptions,
) -> anyhow::Result<()> {
    for metric in ["success_rate", "mean_reward"] {
        if benchmark == Benchmark::Alfworld && metric == "mean_reward" {
            continue;
        }
        let result = paired_bootstrap(
            &task_samples(left, metric == "mean_reward"),
            &task_samples(right, metric == "mean_reward"),
            options.bootstrap,
            options.seed,
        )?;
        let paper = (options.table == 9 && label == "MAS - contextflow")
            .then(|| gain_reference(gains, model, benchmark, metric))
            .flatten();
        let assessment = paper.map(|value| gain_verdict(result.estimate, result.interval, value));
        push_difference(
            rows, model, benchmark, label, metric, result, paper, assessment,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_difference(
    rows: &mut Vec<DifferenceRow>,
    model: &str,
    benchmark: Benchmark,
    label: &str,
    metric: &'static str,
    result: PairedBootstrap,
    paper: Option<f64>,
    assessment: Option<GainAssessment>,
) {
    rows.push(DifferenceRow {
        model: model.to_owned(),
        benchmark,
        comparison: label.to_owned(),
        metric,
        primary: matches!(label, "MAS - contextflow" | "M5 - C3" | "M5 - contextflow"),
        estimate: result.estimate,
        lower: result.interval.lower,
        upper: result.interval.upper,
        paper,
        assessment,
        ci_excludes_zero: !result.interval.contains(0.0),
        n_pairs: result.n_pairs,
        excluded_task_ids: result.excluded_task_ids,
        error_as_failure: result.error_as_failure_estimate,
        both_success: (metric == "success_rate").then_some(result.contingency.both_success),
        left_only: (metric == "success_rate").then_some(result.contingency.left_only_success),
        right_only: (metric == "success_rate").then_some(result.contingency.right_only_success),
        both_failure: (metric == "success_rate").then_some(result.contingency.both_failure),
    });
}

fn task_samples(runs: &[&RunData], reward: bool) -> Vec<TaskSamples> {
    let mut values: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
    let mut ordered = runs.to_vec();
    ordered.sort_by_key(|run| run.repeat_index);
    for run in ordered {
        for task in &run.tasks {
            let value = if task.status == "ok" {
                if reward {
                    task.reward
                } else {
                    task.success.map(f64::from)
                }
            } else {
                None
            };
            values.entry(task.task_id.clone()).or_default().push(value);
        }
    }
    values
        .into_iter()
        .map(|(task_id, values)| TaskSamples::new(task_id, values))
        .collect()
}

fn reference_rows() -> anyhow::Result<Vec<ReferenceRow>> {
    let mut reader = csv::Reader::from_reader(include_bytes!("reference.csv").as_slice());
    reader
        .deserialize()
        .collect::<Result<Vec<_>, _>>()
        .context("src/reference.csv is invalid")
}

fn gain_reference_rows() -> anyhow::Result<Vec<GainReferenceRow>> {
    let mut reader = csv::Reader::from_reader(include_bytes!("reference_gain.csv").as_slice());
    reader
        .deserialize()
        .collect::<Result<Vec<_>, _>>()
        .context("src/reference_gain.csv is invalid")
}

#[allow(clippy::too_many_arguments)]
fn method_reference(
    rows: &[ReferenceRow],
    model: &str,
    prompt_set: &str,
    benchmark: Benchmark,
    protocol: Protocol,
    fewshot: bool,
    metric: &str,
) -> Option<f64> {
    rows.iter()
        .find(|row| {
            reference_model(model) == row.model
                && row.prompt_set == prompt_set
                && row.benchmark == benchmark.as_str()
                && row.protocol == protocol.config_stem()
                && row.fewshot == fewshot
                && row.source.starts_with("Table")
        })
        .and_then(|row| match metric {
            "success_rate" => Some(row.success_rate),
            "mean_reward" => row.mean_reward,
            _ => None,
        })
}

fn gain_reference(
    rows: &[GainReferenceRow],
    model: &str,
    benchmark: Benchmark,
    metric: &str,
) -> Option<f64> {
    rows.iter()
        .find(|row| {
            row.model == reference_model(model)
                && row.benchmark == benchmark.as_str()
                && row.metric == metric
                && row.source == "Table 2"
        })
        .map(|row| row.gain)
}

fn reference_model(model: &str) -> String {
    let lower = model.to_ascii_lowercase();
    if lower.contains("qwen2.5") && lower.contains("7b") {
        "qwen2.5-7b".to_owned()
    } else if lower.contains("gpt-4o-mini") {
        "gpt-4o-mini".to_owned()
    } else if lower.contains("qwen3.5") && lower.contains("27b") {
        "qwen3.5-27b".to_owned()
    } else {
        model.to_owned()
    }
}

#[allow(clippy::too_many_arguments)]
fn add_x1_rows(
    methods: &mut Vec<MethodRow>,
    differences: &mut Vec<DifferenceRow>,
    behaviours: &mut Vec<BehaviourRow>,
    plot_points: &mut Vec<PlotPoint>,
    missing: &mut Vec<String>,
    used_uids: &mut BTreeSet<String>,
    all_runs: &[RunData],
    model: &str,
    benchmark: Benchmark,
    options: &ReportOptions,
) -> anyhow::Result<()> {
    let labels: &[&str] = match benchmark {
        Benchmark::Alfworld => &["M0", "M1", "M2", "M3", "M4", "M5", "C1", "C2", "C3"],
        Benchmark::Webshop => &["M0", "M1", "M3", "M4", "M5"],
    };
    let mut available: BTreeMap<String, Vec<&RunData>> = BTreeMap::new();
    for &label in labels {
        let condition = sweep_condition(benchmark, label)?.condition;
        let runs = all_runs
            .iter()
            .filter(|run| run.model == model && run.condition == condition && !run.fewshot)
            .collect::<Vec<_>>();
        if runs.is_empty() {
            missing.push(format!("X1 {model} / {} / {label}", benchmark.as_str()));
        } else {
            ensure_one_condition(&runs)?;
            for run in &runs {
                used_uids.insert(run.run_uid.clone());
            }
            add_named_method_rows(
                methods,
                behaviours,
                plot_points,
                model,
                benchmark,
                label,
                &runs,
                options,
            )?;
            available.insert(label.to_owned(), runs);
        }
    }
    let contextflow_condition = Condition::official(benchmark, Protocol::Contextflow);
    let contextflow = all_runs
        .iter()
        .filter(|run| run.model == model && run.condition == contextflow_condition && !run.fewshot)
        .collect::<Vec<_>>();
    if contextflow.is_empty() {
        missing.push(format!("X1 {model} / {} / contextflow", benchmark.as_str()));
    } else {
        ensure_one_condition(&contextflow)?;
        for run in &contextflow {
            used_uids.insert(run.run_uid.clone());
        }
        add_named_method_rows(
            methods,
            behaviours,
            plot_points,
            model,
            benchmark,
            "contextflow",
            &contextflow,
            options,
        )?;
        available.insert("contextflow".to_owned(), contextflow);
    }

    let mut comparisons = labels
        .iter()
        .map(|label| ((*label).to_owned(), "contextflow".to_owned()))
        .collect::<BTreeSet<_>>();
    comparisons.extend(
        ["M1", "M2", "M3", "M4"]
            .into_iter()
            .filter(|label| labels.contains(label))
            .map(|label| (label.to_owned(), "M0".to_owned())),
    );
    comparisons.insert(match benchmark {
        Benchmark::Alfworld => ("M5".to_owned(), "C3".to_owned()),
        Benchmark::Webshop => ("M5".to_owned(), "contextflow".to_owned()),
    });
    for (left_label, right_label) in comparisons {
        let (Some(left), Some(right)) = (available.get(&left_label), available.get(&right_label))
        else {
            continue;
        };
        for left_run in left {
            for right_run in right {
                ensure_comparable(left_run, right_run)?;
            }
        }
        add_difference_rows(
            differences,
            &[],
            model,
            benchmark,
            &format!("{left_label} - {right_label}"),
            left,
            right,
            options,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_named_method_rows(
    methods: &mut Vec<MethodRow>,
    behaviours: &mut Vec<BehaviourRow>,
    plot_points: &mut Vec<PlotPoint>,
    model: &str,
    benchmark: Benchmark,
    label: &str,
    runs: &[&RunData],
    options: &ReportOptions,
) -> anyhow::Result<()> {
    let method_start = methods.len();
    let behaviour_start = behaviours.len();
    let plot_start = plot_points.len();
    add_method_rows(
        methods,
        behaviours,
        plot_points,
        &[],
        model,
        benchmark,
        runs[0].condition.protocol,
        runs,
        options,
    )?;
    for row in &mut methods[method_start..] {
        row.method = label.to_owned();
        row.paper = None;
        row.verdict = None;
    }
    for row in &mut behaviours[behaviour_start..] {
        row.method = label.to_owned();
    }
    for (point, row) in plot_points[plot_start..]
        .iter_mut()
        .zip(&methods[method_start..])
    {
        point.label = format!(
            "{} / {label} {}",
            benchmark.as_str(),
            plot_metric_name(row.metric)
        );
        point.paper = None;
    }
    Ok(())
}

fn render_markdown(
    options: &ReportOptions,
    methods: &[MethodRow],
    differences: &[DifferenceRow],
    behaviours: &[BehaviourRow],
    missing: &[String],
    excluded: &[ExcludedRun],
    used_uids: &BTreeSet<String>,
) -> String {
    let mut out = format!(
        "# Reproduction report\n\nTable {}. Bootstrap: {} resamples; seed: {}.\n\n",
        options.table, options.bootstrap, options.seed
    );
    out.push_str("## Methods\n\n| Model | Benchmark | Method | Metric | Estimate | Sample SD | Population SD | 95% CI | Paper | Verdict | Errors |\n|---|---|---|---|---:|---:|---:|---|---:|---|---:|\n");
    for row in methods {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {:.6} | {} | {} | [{:.6}, {:.6}] | {} | {} | {} |\n",
            row.model,
            row.benchmark.as_str(),
            row.method,
            row.metric,
            row.estimate,
            optional_number(row.sample_std_dev),
            optional_number(row.population_std_dev),
            row.lower,
            row.upper,
            optional_number(row.paper),
            row.verdict.unwrap_or(""),
            row.n_errors
        ));
    }
    out.push_str("\n## Differences\n\n| Model | Benchmark | Difference | Metric | Primary | Estimate | 95% CI | Paper | Verdict | CI excludes zero | Sign note | n_pairs | Excluded tasks | Error-as-failure gain | 2x2 both/left/right/neither |\n|---|---|---|---|---|---:|---|---:|---|---|---|---:|---|---:|---|\n");
    for row in differences {
        let verdict = row
            .assessment
            .map(|assessment| assessment.verdict.to_string())
            .unwrap_or_default();
        let sign = sign_note(row.ci_excludes_zero);
        let contingency = match (
            row.both_success,
            row.left_only,
            row.right_only,
            row.both_failure,
        ) {
            (Some(both), Some(left), Some(right), Some(neither)) => {
                format!("{both}/{left}/{right}/{neither}")
            }
            _ => String::new(),
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.6} | [{:.6}, {:.6}] | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            row.model,
            row.benchmark.as_str(),
            row.comparison,
            row.metric,
            row.primary,
            row.estimate,
            row.lower,
            row.upper,
            optional_number(row.paper),
            verdict,
            row.ci_excludes_zero,
            sign,
            row.n_pairs,
            row.excluded_task_ids.join(", "),
            optional_number(row.error_as_failure),
            contingency
        ));
    }
    out.push_str("\n## Run values\n\n| Model | Benchmark | Method | Metric | run_uid | Repeat | Value | Errors | Error-as-failure value |\n|---|---|---|---|---|---:|---:|---:|---:|\n");
    for row in methods {
        for run in &row.run_values {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                row.model,
                row.benchmark.as_str(),
                row.method,
                row.metric,
                run.run_uid,
                run.repeat_index,
                optional_number(run.value),
                run.n_errors,
                optional_number(run.errors_as_failure)
            ));
        }
    }
    out.push_str("\n## Behaviour\n\n| Model | Benchmark | Method | Metric | Value | Denominator |\n|---|---|---|---|---:|---:|\n");
    for row in behaviours {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} |\n",
            row.model,
            row.benchmark.as_str(),
            row.method,
            row.metric,
            optional_number(row.value),
            row.denominator
                .map(|value| value.to_string())
                .unwrap_or_default()
        ));
    }
    out.push_str("\n## Missing conditions\n\n");
    if missing.is_empty() {
        out.push_str("None.\n");
    } else {
        for item in missing {
            out.push_str(&format!("- missing: {item}\n"));
        }
    }
    out.push_str("\n## Run sources\n\n| run_uid | Use | Reason |\n|---|---|---|\n");
    for uid in used_uids {
        out.push_str(&format!("| {uid} | used | selected |\n"));
    }
    for item in excluded {
        out.push_str(&format!(
            "| {} | unused | {} |\n",
            item.run_uid.as_deref().unwrap_or("unknown"),
            item.reason.replace('|', "\\|")
        ));
    }
    out
}

fn optional_number(value: Option<f64>) -> String {
    value.map(|value| format!("{value:.6}")).unwrap_or_default()
}

fn optional_integer(value: Option<usize>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

fn plot_metric_name(metric: &str) -> &'static str {
    if metric == "success_rate" {
        "success"
    } else {
        "reward"
    }
}

fn sign_note(ci_excludes_zero: bool) -> &'static str {
    if ci_excludes_zero {
        ""
    } else {
        "inconclusive about the sign"
    }
}

fn start_report_run(options: &ReportOptions) -> anyhow::Result<Run> {
    let parameters = serde_json::json!({
        "results_root": options.results_root,
        "from_scratch": options.from_scratch,
        "model": options.model,
        "bench": options.benches.iter().map(|bench| bench.as_str()).collect::<Vec<_>>(),
        "table": options.table,
        "fewshot": options.fewshot,
        "bootstrap": options.bootstrap,
        "seed": options.seed,
        "x1": options.x1,
    });
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let has_head = std::process::Command::new("git")
        .args(["rev-parse", "--verify", "HEAD"])
        .current_dir(root)
        .output()
        .is_ok_and(|output| output.status.success());
    let run_options = RunOptions::new("yu2026", "report")
        .repo_id("rep-yu2026")
        .domain("analysis")
        .repo_root(root)
        .results_root(&options.results_root)
        .parameters(&parameters)?
        .scratch(options.scratch);
    Run::start(if has_head {
        run_options
    } else {
        run_options.origin(Origin::External)
    })
    .map_err(Into::into)
}

fn write_methods(path: &Path, rows: &[MethodRow]) -> anyhow::Result<()> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record([
        "row_type",
        "model",
        "benchmark",
        "method",
        "metric",
        "run_uid",
        "repeat_index",
        "estimate",
        "errors_as_failure",
        "sample_std_dev",
        "population_std_dev",
        "ci_lower",
        "ci_upper",
        "paper",
        "verdict",
        "n_errors",
        "run_uids",
    ])?;
    for row in rows {
        writer.write_record([
            "aggregate".to_owned(),
            row.model.clone(),
            row.benchmark.as_str().to_owned(),
            row.method.clone(),
            row.metric.to_owned(),
            String::new(),
            String::new(),
            row.estimate.to_string(),
            String::new(),
            row.sample_std_dev
                .map(|value| value.to_string())
                .unwrap_or_default(),
            row.population_std_dev
                .map(|value| value.to_string())
                .unwrap_or_default(),
            row.lower.to_string(),
            row.upper.to_string(),
            row.paper.map(|value| value.to_string()).unwrap_or_default(),
            row.verdict.unwrap_or("").to_owned(),
            row.n_errors.to_string(),
            row.run_uids.join(";"),
        ])?;
        for run in &row.run_values {
            writer.write_record([
                "run".to_owned(),
                row.model.clone(),
                row.benchmark.as_str().to_owned(),
                row.method.clone(),
                row.metric.to_owned(),
                run.run_uid.clone(),
                run.repeat_index.to_string(),
                run.value.map(|value| value.to_string()).unwrap_or_default(),
                run.errors_as_failure
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                run.n_errors.to_string(),
                String::new(),
            ])?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn write_differences(path: &Path, rows: &[DifferenceRow]) -> anyhow::Result<()> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record([
        "model",
        "benchmark",
        "comparison",
        "metric",
        "primary",
        "estimate",
        "ci_lower",
        "ci_upper",
        "paper",
        "verdict",
        "ci_excludes_zero",
        "sign_note",
        "n_pairs",
        "excluded_task_ids",
        "error_as_failure_estimate",
        "both_success",
        "left_only_success",
        "right_only_success",
        "both_failure",
    ])?;
    for row in rows {
        writer.write_record([
            row.model.clone(),
            row.benchmark.as_str().to_owned(),
            row.comparison.clone(),
            row.metric.to_owned(),
            row.primary.to_string(),
            row.estimate.to_string(),
            row.lower.to_string(),
            row.upper.to_string(),
            row.paper.map(|v| v.to_string()).unwrap_or_default(),
            row.assessment
                .map(|a| a.verdict.to_string())
                .unwrap_or_default(),
            row.ci_excludes_zero.to_string(),
            sign_note(row.ci_excludes_zero).to_owned(),
            row.n_pairs.to_string(),
            row.excluded_task_ids.join(";"),
            row.error_as_failure
                .map(|v| v.to_string())
                .unwrap_or_default(),
            optional_integer(row.both_success),
            optional_integer(row.left_only),
            optional_integer(row.right_only),
            optional_integer(row.both_failure),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn write_behaviour(path: &Path, rows: &[BehaviourRow]) -> anyhow::Result<()> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record([
        "model",
        "benchmark",
        "method",
        "metric",
        "value",
        "denominator",
    ])?;
    for row in rows {
        writer.write_record([
            row.model.clone(),
            row.benchmark.as_str().to_owned(),
            row.method.clone(),
            row.metric.to_owned(),
            row.value.map(|v| v.to_string()).unwrap_or_default(),
            row.denominator.map(|v| v.to_string()).unwrap_or_default(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

fn write_sources(
    path: &Path,
    runs: &[RunData],
    excluded: &[ExcludedRun],
    used: &BTreeSet<String>,
) -> anyhow::Result<()> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record(["run_uid", "used", "reason", "path"])?;
    for run in runs {
        writer.write_record([
            run.run_uid.clone(),
            used.contains(&run.run_uid).to_string(),
            if used.contains(&run.run_uid) {
                "selected"
            } else {
                "filtered"
            }
            .to_owned(),
            run.directory.display().to_string(),
        ])?;
    }
    for run in excluded {
        writer.write_record([
            run.run_uid.clone().unwrap_or_default(),
            "false".to_owned(),
            run.reason.clone(),
            run.directory.display().to_string(),
        ])?;
    }
    writer.flush()?;
    Ok(())
}
