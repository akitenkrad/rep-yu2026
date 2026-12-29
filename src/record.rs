use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use csv::Writer;
use runvault::{Dataset, Lineage, Llm, Origin, Replication, Run, RunOptions, Target, Work};
use serde::{Deserialize, Serialize};

use crate::config::{Benchmark, Condition, PromptSet, Protocol};
use crate::topology::{Episode, StepKind};

#[derive(Debug, Clone, Serialize)]
pub struct RunParameters<'a> {
    pub condition: &'a Condition,
    pub prompt_set: PromptSet,
    pub fewshot: bool,
    pub model: &'a str,
    pub model_digest: Option<&'a str>,
    pub provider: &'a str,
    pub repeat_index: usize,
    pub partial: bool,
    pub selected_positions: &'a [usize],
    pub webshop_goals_sha256: Option<&'a str>,
    pub anthropic_max_tokens: usize,
    pub effort: &'a str,
    pub price_in: Option<f64>,
    pub price_out: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TaskRecord<'a> {
    pub task_id: String,
    pub status: &'a str,
    pub success: Option<bool>,
    pub reward: Option<f64>,
    pub n_env_steps: usize,
    pub n_llm_calls: usize,
    pub error: Option<&'a str>,
}

pub struct Recorder {
    run: Run,
    episodes: BufWriter<File>,
    tasks: Writer<File>,
}

#[derive(Debug, Clone, Default)]
pub struct RunControl {
    pub lineage: Option<Lineage>,
    pub sweep_point: Option<(u64, u64)>,
    pub label: Option<String>,
}

pub struct FinalMetrics {
    pub success_rate: Option<f64>,
    pub mean_reward: Option<f64>,
    pub n_errors: usize,
    pub n_ctx_overflow: usize,
    pub n_truncated: usize,
    pub n_completed: usize,
    pub n_attempted: usize,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub n_cache_hits: usize,
    pub cost_usd: f64,
}

impl Recorder {
    pub fn start(parameters: &RunParameters<'_>, scratch: bool) -> anyhow::Result<Self> {
        Self::start_with_control(parameters, scratch, &RunControl::default())
    }

    pub fn start_with_control(
        parameters: &RunParameters<'_>,
        scratch: bool,
        control: &RunControl,
    ) -> anyhow::Result<Self> {
        let mut work = Work::arxiv("2607.16133")
            .title("When Do Multi-Agent Systems Help? An Information Bottleneck Perspective")
            .year(2026)
            .source_version("arXiv v2");
        work.paper_id = Some("P00004577".to_owned());
        let (target_id, target_label) = match parameters.condition.protocol {
            Protocol::SasPlan => ("table-3", "Table 3"),
            Protocol::MasRelayInsufficient => ("table-4", "Table 4"),
            Protocol::Sas | Protocol::Contextflow | Protocol::Mas => ("table-9", "Table 9"),
        };
        let replication = Replication::new(work)
            .target(Target::table(target_id, target_label))
            .obsidian_note("研究/98_論文レポート/80-再現実験/P00004577/設計書.md");
        let dataset = match parameters.condition.benchmark {
            Benchmark::Alfworld => Dataset::eval("alfworld")
                .dataset_id("alfworld-json-2.1.1-valid-unseen")
                .split("valid_unseen")
                .n(134),
            Benchmark::Webshop => Dataset::eval("webshop")
                .dataset_id("webshop-test-100-goals-5-104")
                .split("test_100")
                .n(100),
        };
        let llm = Llm {
            provider: parameters.provider.to_owned(),
            model_snapshot: parameters.model.to_owned(),
            temperature: (parameters.provider != "anthropic").then_some(0.0),
            system_prompt_hash: None,
        };
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let has_head = std::process::Command::new("git")
            .args(["rev-parse", "--verify", "HEAD"])
            .current_dir(root)
            .output()
            .is_ok_and(|output| output.status.success());
        let mut options = RunOptions::new("yu2026", "run")
            .repo_id("rep-yu2026")
            .domain("nlp")
            .repo_root(root)
            .parameters(parameters)?
            .replicate_index(parameters.repeat_index as u64)
            .llm(llm)
            .data([dataset])
            .replication(replication)
            .scratch(scratch);
        if let Some(lineage) = &control.lineage {
            options = options.lineage(lineage.clone());
        }
        if let Some((index, total)) = control.sweep_point {
            options = options.sweep_point(index, total);
        }
        if let Some(label) = &control.label {
            options = options.label(label);
        }
        let options = if has_head {
            options
        } else {
            options.origin(Origin::External)
        };
        let run = Run::start(options)?;
        let artifacts = run.dir().join("artifacts");
        fs::create_dir_all(&artifacts)?;
        let episodes = BufWriter::new(File::create(artifacts.join("episodes.jsonl"))?);
        // The header is written explicitly so that a run without tasks still has one;
        // serde must not write it a second time.
        let mut tasks = csv::WriterBuilder::new()
            .has_headers(false)
            .from_path(artifacts.join("tasks.csv"))?;
        tasks.write_record([
            "task_id",
            "status",
            "success",
            "reward",
            "n_env_steps",
            "n_llm_calls",
            "error",
        ])?;
        Ok(Self {
            run,
            episodes,
            tasks,
        })
    }

    pub fn dir(&self) -> &Path {
        self.run.dir()
    }
    pub fn stage(&self, total: usize) -> runvault::Stage {
        self.run.stage("tasks", total)
    }

    pub fn record_episode(&mut self, task_id: &str, episode: &Episode) -> anyhow::Result<()> {
        serde_json::to_writer(
            &mut self.episodes,
            &serde_json::json!({
                "task_id": task_id,
                "status": "ok",
                "episode": episode,
            }),
        )?;
        writeln!(self.episodes)?;
        self.episodes.flush()?;
        self.record_task(&TaskRecord {
            task_id: task_id.to_owned(),
            status: "ok",
            success: Some(episode.success),
            reward: Some(episode.reward),
            n_env_steps: episode
                .steps
                .iter()
                .filter(|step| step.kind == StepKind::Env)
                .count(),
            n_llm_calls: episode.n_llm_calls,
            error: None,
        })
    }

    pub fn record_error(&mut self, task_id: &str, error: &str) -> anyhow::Result<()> {
        serde_json::to_writer(
            &mut self.episodes,
            &serde_json::json!({
                "task_id": task_id,
                "status": "execution_error",
                "error": error,
                "steps": [],
                "n_ctx_overflow": 0,
                "n_truncated": 0,
                "n_llm_calls": 0,
            }),
        )?;
        writeln!(self.episodes)?;
        self.episodes.flush()?;
        self.record_task(&TaskRecord {
            task_id: task_id.to_owned(),
            status: "execution_error",
            success: None,
            reward: None,
            n_env_steps: 0,
            n_llm_calls: 0,
            error: Some(error),
        })
    }

    pub fn record_execution_error(
        &mut self,
        task_id: &str,
        episode: &Episode,
    ) -> anyhow::Result<()> {
        let error = episode
            .error
            .as_deref()
            .unwrap_or("unknown execution error");
        serde_json::to_writer(
            &mut self.episodes,
            &serde_json::json!({
                "task_id": task_id,
                "status": "execution_error",
                "error": error,
                "steps": episode.steps,
                "reports": episode.reports,
                "n_ctx_overflow": episode.n_ctx_overflow,
                "n_truncated": episode.n_truncated,
                "n_llm_calls": episode.n_llm_calls,
            }),
        )?;
        writeln!(self.episodes)?;
        self.episodes.flush()?;
        self.record_task(&TaskRecord {
            task_id: task_id.to_owned(),
            status: "execution_error",
            success: None,
            reward: None,
            n_env_steps: episode
                .steps
                .iter()
                .filter(|step| step.kind == StepKind::Env)
                .count(),
            n_llm_calls: episode.n_llm_calls,
            error: Some(error),
        })
    }

    fn record_task(&mut self, task: &TaskRecord<'_>) -> anyhow::Result<()> {
        self.tasks.serialize(task)?;
        self.tasks.flush()?;
        Ok(())
    }

    pub fn finish(
        mut self,
        metrics: FinalMetrics,
        reference: Option<ReferenceRow>,
    ) -> anyhow::Result<PathBuf> {
        self.episodes.flush()?;
        self.tasks.flush()?;
        Self::log_metrics(&mut self.run, &metrics)?;
        if let Some(reference) = reference {
            self.run
                .log_reference("success_rate", reference.success_rate)
                .target("table-9")
                .source(reference.source.clone())
                .send()?;
            if let Some(reward) = reference.mean_reward {
                self.run
                    .log_reference("mean_reward", reward)
                    .target("table-9")
                    .source(reference.source)
                    .send()?;
            }
        }
        Ok(self.run.finish()?)
    }

    pub fn fail(
        mut self,
        metrics: FinalMetrics,
        kind: &str,
        message: &str,
    ) -> anyhow::Result<PathBuf> {
        self.episodes.flush()?;
        self.tasks.flush()?;
        Self::log_metrics(&mut self.run, &metrics)?;
        Ok(self.run.fail(kind, message)?)
    }

    fn log_metrics(run: &mut Run, metrics: &FinalMetrics) -> anyhow::Result<()> {
        let mut values = vec![
            ("n_execution_errors", metrics.n_errors as f64),
            ("n_ctx_overflow", metrics.n_ctx_overflow as f64),
            ("n_truncated", metrics.n_truncated as f64),
            ("n_completed", metrics.n_completed as f64),
            ("n_attempted", metrics.n_attempted as f64),
            ("tokens_in", metrics.tokens_in as f64),
            ("tokens_out", metrics.tokens_out as f64),
            ("n_cache_hits", metrics.n_cache_hits as f64),
            ("cost_usd", metrics.cost_usd),
        ];
        if let Some(value) = metrics.success_rate {
            values.push(("success_rate", value));
        }
        if let Some(value) = metrics.mean_reward {
            values.push(("mean_reward", value));
        }
        run.log_metrics("run", &values)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReferenceRow {
    model: String,
    prompt_set: String,
    benchmark: String,
    protocol: String,
    fewshot: bool,
    pub success_rate: f64,
    pub mean_reward: Option<f64>,
    pub source: String,
}

pub fn reference_for(
    model: &str,
    prompt_set: PromptSet,
    benchmark: Benchmark,
    protocol: Protocol,
    fewshot: bool,
    partial: bool,
    anthropic: bool,
) -> anyhow::Result<Option<ReferenceRow>> {
    if partial || anthropic {
        return Ok(None);
    }
    let model_family = if model.contains("qwen2.5") && model.to_ascii_lowercase().contains("7b") {
        "qwen2.5-7b"
    } else if model.contains("qwen3.5") && model.to_ascii_lowercase().contains("27b") {
        "qwen3.5-27b"
    } else {
        model
    };
    let mut reader = csv::Reader::from_reader(include_str!("reference.csv").as_bytes());
    for row in reader.deserialize::<ReferenceRow>() {
        let row = row?;
        if row.model == model_family
            && row.prompt_set == prompt_set.as_str()
            && row.benchmark == benchmark.as_str()
            && row.protocol == protocol.config_stem()
            && row.fewshot == fewshot
        {
            return Ok(Some(row));
        }
    }
    Ok(None)
}
