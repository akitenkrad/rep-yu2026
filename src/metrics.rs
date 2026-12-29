use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::Context;
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;

use crate::config::{Benchmark, Condition, Protocol};
use crate::stats::{RepeatSummary, summarize_repeats};
use crate::tasks::{TaskId, load};
use crate::topology::mas::extract_report;
use crate::topology::{Episode, StepKind};

#[derive(Debug, Clone, PartialEq)]
pub struct BehaviourSummary {
    pub report_rate: Option<f64>,
    pub double_purchase_rate: Option<f64>,
    pub upstream_manipulation_rate: Option<f64>,
    pub relay_restated_rate: Option<f64>,
    pub relay_restatement_denominator: usize,
    pub mean_steps: f64,
    pub budget_exhaustion_rate: f64,
}

pub fn behaviour_for_episodes(
    benchmark: Benchmark,
    protocol: Protocol,
    episodes: &[Episode],
    total_budget: usize,
) -> BehaviourSummary {
    let has_relay = protocol == Protocol::Contextflow || protocol.is_mas();
    let denominator = episodes.len();
    if denominator == 0 {
        return BehaviourSummary {
            report_rate: has_relay.then_some(0.0),
            double_purchase_rate: (benchmark == Benchmark::Webshop).then_some(0.0),
            upstream_manipulation_rate: has_relay.then_some(0.0),
            relay_restated_rate: None,
            relay_restatement_denominator: 0,
            mean_steps: 0.0,
            budget_exhaustion_rate: 0.0,
        };
    }
    let alfworld_id = Regex::new(r"(?i)\b[a-z][a-z0-9_-]*\s+\d+\b").expect("valid regex");
    let webshop_id = Regex::new(r"(?i)\bB[A-Z0-9]{9}\b").expect("valid regex");
    let mut reports = 0usize;
    let mut double_purchases = 0usize;
    let mut upstream = 0usize;
    let mut restated = 0usize;
    let mut relay_denominator = 0usize;
    let mut total_steps = 0usize;
    let mut exhausted = 0usize;

    for episode in episodes {
        total_steps += episode.steps.len();
        exhausted += usize::from(episode.n_llm_calls >= total_budget);
        let handoff = episode
            .steps
            .iter()
            .find(|step| step.stage == 0 && step.kind == StepKind::Handoff)
            // Like the relay, fall back to the action when the model omits the report tags.
            .map(|step| {
                extract_report(&step.raw_response)
                    .unwrap_or_else(|| untagged_report(&step.raw_action))
            })
            .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("(no report)"));
        reports += usize::from(handoff.is_some());

        if benchmark == Benchmark::Webshop {
            let purchases = episode
                .steps
                .iter()
                .filter(|step| {
                    step.kind == StepKind::Env && step.done && is_buy_now(&step.processed_action)
                })
                .count();
            double_purchases += usize::from(purchases >= 2);
        }

        if has_relay {
            upstream += usize::from(episode.steps.iter().any(|step| {
                step.stage == 0
                    && step.kind == StepKind::Env
                    && forbidden_upstream_action(benchmark, &step.processed_action)
            }));
        }

        if protocol.is_mas()
            && let Some(report) = handoff.as_deref()
        {
            let identifiers = match benchmark {
                Benchmark::Alfworld => alfworld_id
                    .find_iter(report)
                    .map(|value| value.as_str().to_ascii_lowercase())
                    .filter(|identifier| {
                        !matches!(
                            identifier.split_whitespace().next(),
                            Some(
                                "object"
                                    | "product"
                                    | "receptacle"
                                    | "step"
                                    | "target"
                                    | "candidate"
                            )
                        )
                    })
                    .collect::<BTreeSet<_>>(),
                Benchmark::Webshop => webshop_id
                    .find_iter(report)
                    .map(|value| value.as_str().to_ascii_lowercase())
                    .collect::<BTreeSet<_>>(),
            };
            if !identifiers.is_empty() {
                relay_denominator += 1;
                let first_thought = episode
                    .steps
                    .iter()
                    .find(|step| step.stage == 1)
                    .map(|step| step.thought.to_ascii_lowercase())
                    .unwrap_or_default();
                let thought_identifiers = match benchmark {
                    Benchmark::Alfworld => alfworld_id
                        .find_iter(&first_thought)
                        .map(|value| value.as_str().to_ascii_lowercase())
                        .collect::<BTreeSet<_>>(),
                    Benchmark::Webshop => webshop_id
                        .find_iter(&first_thought)
                        .map(|value| value.as_str().to_ascii_lowercase())
                        .collect::<BTreeSet<_>>(),
                };
                restated += usize::from(!identifiers.is_disjoint(&thought_identifiers));
            }
        }
    }

    BehaviourSummary {
        report_rate: has_relay.then_some(reports as f64 / denominator as f64),
        double_purchase_rate: (benchmark == Benchmark::Webshop)
            .then_some(double_purchases as f64 / denominator as f64),
        upstream_manipulation_rate: has_relay.then_some(upstream as f64 / denominator as f64),
        relay_restated_rate: (relay_denominator > 0)
            .then_some(restated as f64 / relay_denominator as f64),
        relay_restatement_denominator: relay_denominator,
        mean_steps: total_steps as f64 / denominator as f64,
        budget_exhaustion_rate: exhausted as f64 / denominator as f64,
    }
}

/// Text after the completion phrase; empty when the stage ended without any report.
fn untagged_report(action: &str) -> String {
    const PHRASE: &str = "subtask complete";
    let action = action.trim();
    let body = match action.get(..PHRASE.len()) {
        Some(head) if head.eq_ignore_ascii_case(PHRASE) => &action[PHRASE.len()..],
        _ => action,
    };
    body.replace("<report>", "")
        .replace("</report>", "")
        .trim()
        .to_owned()
}

fn is_buy_now(action: &str) -> bool {
    action.to_ascii_lowercase().contains("buy now")
}

fn forbidden_upstream_action(benchmark: Benchmark, processed_action: &str) -> bool {
    match benchmark {
        Benchmark::Alfworld => processed_action
            .split_whitespace()
            .next()
            .is_some_and(|verb| {
                matches!(
                    verb.to_ascii_lowercase().as_str(),
                    "take" | "move" | "put" | "clean" | "heat" | "cool" | "use" | "close"
                )
            }),
        Benchmark::Webshop => is_buy_now(processed_action),
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct TaskOutcome {
    pub task_id: String,
    pub status: String,
    pub success: Option<bool>,
    pub reward: Option<f64>,
    pub n_env_steps: usize,
    pub n_llm_calls: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RunData {
    pub directory: PathBuf,
    pub run_uid: String,
    pub parameters: Value,
    pub condition: Condition,
    pub model: String,
    pub prompt_set: String,
    pub fewshot: bool,
    pub model_digest: Option<String>,
    pub webshop_goals_sha256: Option<String>,
    pub repeat_index: usize,
    pub finished_at: String,
    pub finished_order: i128,
    pub tasks: Vec<TaskOutcome>,
    pub behaviour: BehaviourSummary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExcludedRun {
    pub directory: PathBuf,
    pub run_uid: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct RunScan {
    pub runs: Vec<RunData>,
    pub excluded: Vec<ExcludedRun>,
}

pub fn read_runs(results_root: &Path, from_scratch: bool) -> anyhow::Result<RunScan> {
    let directories = if from_scratch {
        runvault::paths::scratch_run_dirs(results_root)?
    } else {
        runvault::paths::run_dirs(results_root)?
    };
    let mut scan = RunScan::default();
    for directory in directories {
        match read_run(&directory) {
            Ok(run) => scan.runs.push(run),
            Err(error) => scan.excluded.push(ExcludedRun {
                run_uid: read_run_uid(&directory),
                directory,
                reason: error.to_string(),
            }),
        }
    }

    let mut newest: BTreeMap<(String, usize), RunData> = BTreeMap::new();
    for run in scan.runs.drain(..) {
        let key = (condition_identity(&run.parameters)?, run.repeat_index);
        if let Some(previous) = newest.remove(&key) {
            let (keep, discard) = if previous.finished_order <= run.finished_order {
                (run, previous)
            } else {
                (previous, run)
            };
            scan.excluded.push(ExcludedRun {
                directory: discard.directory,
                run_uid: Some(discard.run_uid.clone()),
                reason: format!(
                    "superseded by newer run {} for the same condition and repeat_index",
                    keep.run_uid
                ),
            });
            newest.insert(key, keep);
        } else {
            newest.insert(key, run);
        }
    }
    scan.runs = newest.into_values().collect();
    scan.runs.sort_by(|a, b| a.run_uid.cmp(&b.run_uid));
    scan.excluded.sort_by(|a, b| a.directory.cmp(&b.directory));
    Ok(scan)
}

fn read_run(directory: &Path) -> anyhow::Result<RunData> {
    let config: Value = serde_json::from_reader(
        File::open(directory.join("config.json")).context("config.json is missing")?,
    )
    .context("config.json is invalid")?;
    let status: Value = serde_json::from_reader(
        File::open(directory.join("status.json")).context("status.json is missing")?,
    )
    .context("status.json is invalid")?;
    let run_uid = config
        .get("run_uid")
        .and_then(Value::as_str)
        .or_else(|| status.get("run_uid").and_then(Value::as_str))
        .context("run_uid is missing")?
        .to_owned();
    let state = status
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("missing");
    anyhow::ensure!(state == "finished", "state={state}, expected finished");
    let finished_at = status
        .get("finished_at")
        .and_then(Value::as_str)
        .context("finished_at is missing")?
        .to_owned();
    let finished_order = parse_rfc3339_order(&finished_at)?;
    let parameters = config
        .get("parameters")
        .cloned()
        .context("parameters are missing")?;
    anyhow::ensure!(
        parameters.get("partial").and_then(Value::as_bool) == Some(false),
        "partial=true or missing"
    );
    let condition: Condition = serde_json::from_value(
        parameters
            .get("condition")
            .cloned()
            .context("condition is missing")?,
    )
    .context("condition is invalid")?;
    let expected = condition.benchmark.total_tasks();
    let n_attempted_value = read_metric(directory, "n_attempted")?
        .context("n_attempted is missing from metrics.csv")?;
    anyhow::ensure!(
        n_attempted_value.is_finite()
            && n_attempted_value >= 0.0
            && n_attempted_value.fract() == 0.0,
        "n_attempted={n_attempted_value}, expected a non-negative integer"
    );
    let n_attempted = n_attempted_value as usize;
    anyhow::ensure!(
        n_attempted == expected,
        "n_attempted={n_attempted}, expected {expected}"
    );
    let tasks = read_tasks(directory)?;
    validate_task_ids(condition.benchmark, &tasks)?;
    let behaviour = read_behaviour(directory, condition.benchmark, condition.protocol)?;

    Ok(RunData {
        directory: directory.to_path_buf(),
        run_uid,
        model: string_parameter(&parameters, "model")?,
        prompt_set: string_parameter(&parameters, "prompt_set")?,
        fewshot: parameters
            .get("fewshot")
            .and_then(Value::as_bool)
            .context("fewshot is missing")?,
        model_digest: optional_string_parameter(&parameters, "model_digest")?,
        webshop_goals_sha256: optional_string_parameter(&parameters, "webshop_goals_sha256")?,
        repeat_index: parameters
            .get("repeat_index")
            .and_then(Value::as_u64)
            .context("repeat_index is missing")? as usize,
        parameters,
        condition,
        finished_at,
        finished_order,
        tasks,
        behaviour,
    })
}

fn parse_rfc3339_order(value: &str) -> anyhow::Result<i128> {
    let (date, clock_and_zone) = value
        .split_once('T')
        .with_context(|| format!("invalid finished_at {value}"))?;
    let mut date_parts = date.split('-');
    let year = parse_i64(date_parts.next(), "year", value)?;
    let month = parse_i64(date_parts.next(), "month", value)?;
    let day = parse_i64(date_parts.next(), "day", value)?;
    anyhow::ensure!(date_parts.next().is_none(), "invalid finished_at {value}");
    anyhow::ensure!((1..=12).contains(&month), "invalid month in {value}");
    anyhow::ensure!((1..=31).contains(&day), "invalid day in {value}");

    let (clock, offset_seconds) = if let Some(clock) = clock_and_zone.strip_suffix('Z') {
        (clock, 0_i64)
    } else {
        let zone_index = clock_and_zone
            .char_indices()
            .skip(1)
            .find_map(|(index, character)| matches!(character, '+' | '-').then_some(index))
            .with_context(|| format!("timezone missing from finished_at {value}"))?;
        let (clock, zone) = clock_and_zone.split_at(zone_index);
        let sign = if zone.starts_with('+') { 1_i64 } else { -1_i64 };
        let mut zone_parts = zone[1..].split(':');
        let hours = parse_i64(zone_parts.next(), "timezone hour", value)?;
        let minutes = parse_i64(zone_parts.next(), "timezone minute", value)?;
        anyhow::ensure!(zone_parts.next().is_none(), "invalid timezone in {value}");
        anyhow::ensure!(hours <= 23 && minutes <= 59, "invalid timezone in {value}");
        (clock, sign * (hours * 3600 + minutes * 60))
    };
    let mut clock_parts = clock.split(':');
    let hour = parse_i64(clock_parts.next(), "hour", value)?;
    let minute = parse_i64(clock_parts.next(), "minute", value)?;
    let seconds_fraction = clock_parts
        .next()
        .with_context(|| format!("seconds missing from {value}"))?;
    anyhow::ensure!(clock_parts.next().is_none(), "invalid clock in {value}");
    anyhow::ensure!(hour <= 23 && minute <= 59, "invalid clock in {value}");
    let (second_text, fraction_text) = seconds_fraction
        .split_once('.')
        .unwrap_or((seconds_fraction, ""));
    let second = second_text
        .parse::<i64>()
        .with_context(|| format!("invalid seconds in {value}"))?;
    anyhow::ensure!(second <= 60, "invalid seconds in {value}");
    let mut nanos_text = fraction_text.chars().take(9).collect::<String>();
    while nanos_text.len() < 9 {
        nanos_text.push('0');
    }
    let nanos = if nanos_text.is_empty() {
        0_i128
    } else {
        nanos_text
            .parse::<i128>()
            .with_context(|| format!("invalid fractional seconds in {value}"))?
    };
    let days = days_from_civil(year, month, day);
    let seconds = days * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds;
    Ok(seconds as i128 * 1_000_000_000 + nanos)
}

fn parse_i64(part: Option<&str>, name: &str, whole: &str) -> anyhow::Result<i64> {
    part.with_context(|| format!("{name} missing from {whole}"))?
        .parse::<i64>()
        .with_context(|| format!("invalid {name} in {whole}"))
}

fn days_from_civil(mut year: i64, month: i64, day: i64) -> i64 {
    year -= i64::from(month <= 2);
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let adjusted_month = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * adjusted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn read_run_uid(directory: &Path) -> Option<String> {
    for filename in ["config.json", "status.json"] {
        let file = File::open(directory.join(filename)).ok()?;
        let value: Value = serde_json::from_reader(file).ok()?;
        if let Some(uid) = value.get("run_uid").and_then(Value::as_str) {
            return Some(uid.to_owned());
        }
    }
    None
}

fn string_parameter(parameters: &Value, name: &str) -> anyhow::Result<String> {
    parameters
        .get(name)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .with_context(|| format!("parameter {name} is missing"))
}

fn optional_string_parameter(parameters: &Value, name: &str) -> anyhow::Result<Option<String>> {
    match parameters.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => anyhow::bail!("parameter {name} is not a string or null"),
    }
}

fn read_metric(directory: &Path, wanted: &str) -> anyhow::Result<Option<f64>> {
    let mut reader = csv::Reader::from_path(directory.join("metrics.csv"))
        .context("metrics.csv is missing or invalid")?;
    let headers = reader.headers()?.clone();
    let name_index = headers
        .iter()
        .position(|name| name == "name")
        .context("metrics.csv has no name column")?;
    let value_index = headers
        .iter()
        .position(|name| name == "value")
        .context("metrics.csv has no value column")?;
    for record in reader.records() {
        let record = record?;
        if record.get(name_index) == Some(wanted) {
            return record
                .get(value_index)
                .context("metric value is missing")?
                .parse::<f64>()
                .with_context(|| format!("metric {wanted} is not numeric"))
                .map(Some);
        }
    }
    Ok(None)
}

fn read_tasks(directory: &Path) -> anyhow::Result<Vec<TaskOutcome>> {
    let mut reader = csv::Reader::from_path(directory.join("artifacts/tasks.csv"))
        .context("artifacts/tasks.csv is missing or invalid")?;
    let headers = reader
        .headers()
        .context("artifacts/tasks.csv has no header")?
        .clone();
    let mut tasks = Vec::new();
    for record in reader.records() {
        let record = record.context("artifacts/tasks.csv contains an invalid row")?;
        // Runs recorded before the writer was fixed repeat the header as their first row.
        if tasks.is_empty() && record == headers {
            continue;
        }
        tasks.push(
            record
                .deserialize(Some(&headers))
                .context("artifacts/tasks.csv contains an invalid row")?,
        );
    }
    Ok(tasks)
}

fn validate_task_ids(benchmark: Benchmark, tasks: &[TaskOutcome]) -> anyhow::Result<()> {
    let expected = load(benchmark)?
        .into_iter()
        .map(|task| match task.id {
            TaskId::Alfworld(index) => format!("alfworld-{index}"),
            TaskId::Webshop(index) => format!("webshop-{index}"),
        })
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    for task in tasks {
        anyhow::ensure!(
            seen.insert(task.task_id.clone()),
            "duplicate task id {}",
            task.task_id
        );
    }
    let actual = tasks
        .iter()
        .map(|task| task.task_id.clone())
        .collect::<Vec<_>>();
    if actual.len() < expected.len() {
        anyhow::bail!(
            "missing task ids: found {}, expected {}",
            actual.len(),
            expected.len()
        );
    }
    anyhow::ensure!(
        actual.len() == expected.len(),
        "extra task ids: found {}, expected {}",
        actual.len(),
        expected.len()
    );
    anyhow::ensure!(
        actual == expected,
        "task ids do not match the official order"
    );
    Ok(())
}

#[derive(Deserialize)]
struct EpisodeEnvelope {
    status: String,
    episode: Option<Episode>,
}

fn read_behaviour(
    directory: &Path,
    benchmark: Benchmark,
    protocol: Protocol,
) -> anyhow::Result<BehaviourSummary> {
    let has_relay = protocol == Protocol::Contextflow || protocol.is_mas();
    let file = File::open(directory.join("artifacts/episodes.jsonl"))
        .context("artifacts/episodes.jsonl is missing")?;
    let mut count = 0usize;
    let mut report_sum = 0.0;
    let mut purchase_sum = 0.0;
    let mut upstream_sum = 0.0;
    let mut restated_numerator = 0.0;
    let mut restated_denominator = 0usize;
    let mut steps_sum = 0.0;
    let mut exhausted_sum = 0.0;
    for (line_number, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let envelope: EpisodeEnvelope = serde_json::from_str(&line)
            .with_context(|| format!("invalid episodes.jsonl line {}", line_number + 1))?;
        if envelope.status != "ok" {
            continue;
        }
        let episode = envelope
            .episode
            .with_context(|| format!("ok episode missing at line {}", line_number + 1))?;
        let one = behaviour_for_episodes(
            benchmark,
            protocol,
            std::slice::from_ref(&episode),
            benchmark.total_budget(),
        );
        count += 1;
        report_sum += one.report_rate.unwrap_or(0.0);
        purchase_sum += one.double_purchase_rate.unwrap_or(0.0);
        upstream_sum += one.upstream_manipulation_rate.unwrap_or(0.0);
        if one.relay_restatement_denominator > 0 {
            restated_denominator += one.relay_restatement_denominator;
            restated_numerator +=
                one.relay_restated_rate.unwrap_or(0.0) * one.relay_restatement_denominator as f64;
        }
        steps_sum += one.mean_steps;
        exhausted_sum += one.budget_exhaustion_rate;
    }
    let denominator = count.max(1) as f64;
    Ok(BehaviourSummary {
        report_rate: has_relay.then_some(report_sum / denominator),
        double_purchase_rate: (benchmark == Benchmark::Webshop)
            .then_some(purchase_sum / denominator),
        upstream_manipulation_rate: has_relay.then_some(upstream_sum / denominator),
        relay_restated_rate: (restated_denominator > 0)
            .then_some(restated_numerator / restated_denominator as f64),
        relay_restatement_denominator: restated_denominator,
        mean_steps: steps_sum / denominator,
        budget_exhaustion_rate: exhausted_sum / denominator,
    })
}

fn condition_identity(parameters: &Value) -> anyhow::Result<String> {
    let mut value = parameters.clone();
    value
        .as_object_mut()
        .context("parameters are not an object")?
        .remove("repeat_index");
    serde_json::to_string(&value).context("failed to serialize condition identity")
}

pub fn ensure_comparable(left: &RunData, right: &RunData) -> anyhow::Result<()> {
    anyhow::ensure!(
        left.condition.benchmark == right.condition.benchmark,
        "benchmarks differ"
    );
    anyhow::ensure!(left.model == right.model, "models differ");
    anyhow::ensure!(
        left.model_digest == right.model_digest,
        "model digest differs between methods"
    );
    anyhow::ensure!(
        left.webshop_goals_sha256 == right.webshop_goals_sha256,
        "WebShop goals SHA-256 differs between methods"
    );
    let mut left_shared = left.parameters.clone();
    let mut right_shared = right.parameters.clone();
    for value in [&mut left_shared, &mut right_shared] {
        let object = value
            .as_object_mut()
            .context("parameters are not an object")?;
        object.remove("repeat_index");
        object.remove("condition");
    }
    anyhow::ensure!(
        left_shared == right_shared,
        "non-method parameters differ between methods"
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunSummary {
    pub run_uid: String,
    pub repeat_index: usize,
    pub success_rate: Option<f64>,
    pub success_rate_errors_as_failure: Option<f64>,
    pub mean_reward: Option<f64>,
    pub n_ok: usize,
    pub n_errors: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MethodSummary {
    pub run_summaries: Vec<RunSummary>,
    pub success_rate: Option<RepeatSummary>,
    pub mean_reward: Option<RepeatSummary>,
}

pub fn summarize_method(runs: &[RunData]) -> anyhow::Result<MethodSummary> {
    anyhow::ensure!(!runs.is_empty(), "no runs to summarize");
    let mut run_summaries = Vec::with_capacity(runs.len());
    for run in runs {
        let ok = run
            .tasks
            .iter()
            .filter(|task| task.status == "ok")
            .collect::<Vec<_>>();
        let n_errors = run.tasks.len() - ok.len();
        let successes = ok.iter().filter(|task| task.success == Some(true)).count();
        let rewards = ok.iter().filter_map(|task| task.reward).collect::<Vec<_>>();
        run_summaries.push(RunSummary {
            run_uid: run.run_uid.clone(),
            repeat_index: run.repeat_index,
            success_rate: (!ok.is_empty()).then_some(successes as f64 / ok.len() as f64),
            success_rate_errors_as_failure: (n_errors > 0 && !run.tasks.is_empty())
                .then_some(successes as f64 / run.tasks.len() as f64),
            mean_reward: (!rewards.is_empty())
                .then_some(rewards.iter().sum::<f64>() / rewards.len() as f64),
            n_ok: ok.len(),
            n_errors,
        });
    }
    let success_values = run_summaries
        .iter()
        .filter_map(|run| run.success_rate)
        .collect::<Vec<_>>();
    let reward_values = run_summaries
        .iter()
        .filter_map(|run| run.mean_reward)
        .collect::<Vec<_>>();
    Ok(MethodSummary {
        success_rate: summarize_repeats(&success_values),
        mean_reward: summarize_repeats(&reward_values),
        run_summaries,
    })
}
