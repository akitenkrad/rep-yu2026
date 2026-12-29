use std::collections::{BTreeMap, BTreeSet};

use anyhow::Context;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepeatSummary {
    pub mean: f64,
    pub sample_std_dev: Option<f64>,
    pub population_std_dev: Option<f64>,
}

pub fn summarize_repeats(values: &[f64]) -> Option<RepeatSummary> {
    if values.is_empty() {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() == 1 {
        return Some(RepeatSummary {
            mean,
            sample_std_dev: None,
            population_std_dev: None,
        });
    }
    let squared = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>();
    Some(RepeatSummary {
        mean,
        sample_std_dev: Some((squared / (values.len() - 1) as f64).sqrt()),
        population_std_dev: Some((squared / values.len() as f64).sqrt()),
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lower: f64,
    pub upper: f64,
}

impl Interval {
    pub const fn new(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }

    pub fn contains(self, value: f64) -> bool {
        self.lower <= value && value <= self.upper
    }

    pub fn excludes_zero(self) -> bool {
        !self.contains(0.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskSamples {
    pub task_id: String,
    pub values: Vec<Option<f64>>,
}

impl TaskSamples {
    pub fn new<I>(task_id: impl Into<String>, values: I) -> Self
    where
        I: IntoIterator<Item = Option<f64>>,
    {
        Self {
            task_id: task_id.into(),
            values: values.into_iter().collect(),
        }
    }

    fn ok_mean(&self) -> Option<f64> {
        let values = self.values.iter().flatten().copied().collect::<Vec<_>>();
        summarize_repeats(&values).map(|summary| summary.mean)
    }

    fn failure_mean(&self) -> Option<f64> {
        (!self.values.is_empty()).then(|| {
            self.values
                .iter()
                .map(|value| value.unwrap_or(0.0))
                .sum::<f64>()
                / self.values.len() as f64
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContingencyTable {
    pub both_success: usize,
    pub left_only_success: usize,
    pub right_only_success: usize,
    pub both_failure: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PairedBootstrap {
    pub estimate: f64,
    pub interval: Interval,
    pub left_estimate: f64,
    pub left_interval: Interval,
    pub right_estimate: f64,
    pub right_interval: Interval,
    pub n_pairs: usize,
    pub excluded_task_ids: Vec<String>,
    pub error_as_failure_estimate: Option<f64>,
    pub contingency: ContingencyTable,
    pub iterations: usize,
    pub seed: u64,
}

pub fn paired_bootstrap(
    left: &[TaskSamples],
    right: &[TaskSamples],
    iterations: usize,
    seed: u64,
) -> anyhow::Result<PairedBootstrap> {
    anyhow::ensure!(
        iterations > 0,
        "bootstrap iterations must be greater than zero"
    );
    let left_by_id = unique_samples(left, "left")?;
    let right_by_id = unique_samples(right, "right")?;
    let all_ids = left_by_id
        .keys()
        .chain(right_by_id.keys())
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut paired = Vec::new();
    let mut excluded_task_ids = Vec::new();
    let mut failure_pairs = Vec::new();
    let mut contingency = ContingencyTable::default();

    for id in all_ids {
        let left_sample = left_by_id.get(&id);
        let right_sample = right_by_id.get(&id);
        if let (Some(a), Some(b)) = (left_sample, right_sample)
            && let (Some(a_failure), Some(b_failure)) = (a.failure_mean(), b.failure_mean())
        {
            failure_pairs.push(a_failure - b_failure);
        }
        match (
            left_sample.and_then(|sample| sample.ok_mean()),
            right_sample.and_then(|sample| sample.ok_mean()),
        ) {
            (Some(a), Some(b)) => {
                match (a >= 0.5, b >= 0.5) {
                    (true, true) => contingency.both_success += 1,
                    (true, false) => contingency.left_only_success += 1,
                    (false, true) => contingency.right_only_success += 1,
                    (false, false) => contingency.both_failure += 1,
                }
                paired.push((a, b));
            }
            _ => excluded_task_ids.push(id),
        }
    }
    anyhow::ensure!(!paired.is_empty(), "no task has status=ok for both methods");

    let estimate = paired.iter().map(|(a, b)| a - b).sum::<f64>() / paired.len() as f64;
    let left_estimate = paired.iter().map(|(a, _)| a).sum::<f64>() / paired.len() as f64;
    let right_estimate = paired.iter().map(|(_, b)| b).sum::<f64>() / paired.len() as f64;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut differences = Vec::with_capacity(iterations);
    let mut left_values = Vec::with_capacity(iterations);
    let mut right_values = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut difference = 0.0;
        let mut left_value = 0.0;
        let mut right_value = 0.0;
        for _ in 0..paired.len() {
            let (a, b) = paired[rng.random_range(0..paired.len())];
            difference += a - b;
            left_value += a;
            right_value += b;
        }
        differences.push(difference / paired.len() as f64);
        left_values.push(left_value / paired.len() as f64);
        right_values.push(right_value / paired.len() as f64);
    }

    Ok(PairedBootstrap {
        estimate,
        interval: percentile_interval(&differences)?,
        left_estimate,
        left_interval: percentile_interval(&left_values)?,
        right_estimate,
        right_interval: percentile_interval(&right_values)?,
        n_pairs: paired.len(),
        excluded_task_ids,
        error_as_failure_estimate: (!failure_pairs.is_empty())
            .then(|| failure_pairs.iter().sum::<f64>() / failure_pairs.len() as f64),
        contingency,
        iterations,
        seed,
    })
}

fn unique_samples<'a>(
    samples: &'a [TaskSamples],
    side: &str,
) -> anyhow::Result<BTreeMap<String, &'a TaskSamples>> {
    let mut by_id = BTreeMap::new();
    for sample in samples {
        anyhow::ensure!(
            by_id.insert(sample.task_id.clone(), sample).is_none(),
            "duplicate task id {} on {side} side",
            sample.task_id
        );
    }
    Ok(by_id)
}

fn percentile_interval(values: &[f64]) -> anyhow::Result<Interval> {
    Ok(Interval {
        lower: quantile_type7(values, 0.025).context("bootstrap sample is empty")?,
        upper: quantile_type7(values, 0.975).context("bootstrap sample is empty")?,
    })
}

pub fn quantile_type7(values: &[f64], probability: f64) -> Option<f64> {
    if values.is_empty() || !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted.first().copied();
    }
    let position = (sorted.len() - 1) as f64 * probability;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let weight = position - lower as f64;
    Some(sorted[lower] + weight * (sorted[upper] - sorted[lower]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GainVerdict {
    Consistent,
    SameDirection,
    Inconsistent,
}

impl std::fmt::Display for GainVerdict {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Consistent => formatter.write_str("consistent"),
            Self::SameDirection => formatter.write_str("same_direction"),
            Self::Inconsistent => formatter.write_str("inconsistent"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GainAssessment {
    pub verdict: GainVerdict,
    pub ci_excludes_zero: bool,
}

impl GainAssessment {
    pub const fn sign_note(self) -> Option<&'static str> {
        if self.ci_excludes_zero {
            None
        } else {
            Some("inconclusive about the sign")
        }
    }
}

pub fn gain_verdict(estimate: f64, interval: Interval, paper_gain: f64) -> GainAssessment {
    let ci_excludes_zero = interval.excludes_zero();
    let verdict = if interval.contains(paper_gain) {
        GainVerdict::Consistent
    } else if ci_excludes_zero && estimate.signum() == paper_gain.signum() {
        GainVerdict::SameDirection
    } else {
        GainVerdict::Inconsistent
    };
    GainAssessment {
        verdict,
        ci_excludes_zero,
    }
}

pub fn method_consistent(interval: Interval, paper_value: f64) -> bool {
    interval.contains(paper_value)
}
