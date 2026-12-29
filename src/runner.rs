use crate::config::{Benchmark, Condition, Protocol};
use crate::llm::Provider;
use crate::metrics::RunData;

#[derive(Debug, Clone)]
pub struct ReproducePlanOptions {
    pub table: usize,
    pub benches: Vec<Benchmark>,
    pub model: String,
    pub provider: Provider,
    pub fewshot: bool,
    pub repeats: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReproducePoint {
    pub benchmark: Benchmark,
    pub protocol: Protocol,
    pub repeat_index: usize,
    pub skip: bool,
    pub existing_run_uid: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReproducePlan {
    pub repeats: usize,
    pub points: Vec<ReproducePoint>,
}

pub fn reproduction_plan(
    options: &ReproducePlanOptions,
    existing: &[RunData],
) -> anyhow::Result<ReproducePlan> {
    anyhow::ensure!(
        matches!(options.table, 3 | 4 | 9),
        "--table must be 3, 4, or 9"
    );
    let repeats = options.repeats.unwrap_or(match options.provider {
        Provider::Ollama => 1,
        Provider::Openai | Provider::Anthropic => 3,
    });
    anyhow::ensure!(repeats > 0, "--repeats must be positive");
    let benches = if options.benches.is_empty() {
        vec![Benchmark::Alfworld, Benchmark::Webshop]
    } else {
        options.benches.clone()
    };
    if options.fewshot && benches.contains(&Benchmark::Webshop) {
        anyhow::bail!("WebShop has no few-shot condition");
    }
    let protocols: &[Protocol] = match options.table {
        3 => &[Protocol::SasPlan],
        4 => &[Protocol::MasRelayInsufficient],
        _ => &[Protocol::Sas, Protocol::Contextflow, Protocol::Mas],
    };
    let mut points = Vec::new();
    for benchmark in benches {
        for &protocol in protocols {
            let condition = Condition::official(benchmark, protocol);
            for repeat_index in 0..repeats {
                let found = existing.iter().find(|run| {
                    run.condition == condition
                        && run.model == options.model
                        && run.fewshot == options.fewshot
                        && run.repeat_index == repeat_index
                });
                points.push(ReproducePoint {
                    benchmark,
                    protocol,
                    repeat_index,
                    skip: found.is_some(),
                    existing_run_uid: found.map(|run| run.run_uid.clone()),
                });
            }
        }
    }
    Ok(ReproducePlan { repeats, points })
}
