use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProgressSnapshot {
    pub completed: usize,
    pub total: usize,
    pub task_id: String,
    pub stage: usize,
    pub step: usize,
    pub n_env_steps: usize,
    pub n_llm_calls: usize,
    pub elapsed_secs: u64,
    pub cost_usd: f64,
}

pub fn format_progress_line(snapshot: &ProgressSnapshot) -> String {
    format!(
        "progress {}/{} task={} stage={} step={} env_steps={} llm_calls={} elapsed={}s cost_usd={:.6}",
        snapshot.completed,
        snapshot.total,
        snapshot.task_id,
        snapshot.stage + 1,
        snapshot.step + 1,
        snapshot.n_env_steps,
        snapshot.n_llm_calls,
        snapshot.elapsed_secs,
        snapshot.cost_usd,
    )
}

pub struct ProgressReporter {
    state: Arc<Mutex<ProgressSnapshot>>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl ProgressReporter {
    pub fn start(run_dir: &Path, total: usize) -> anyhow::Result<Self> {
        let log = run_dir.join("logs/task-progress.log");
        if let Some(parent) = log.parent() {
            fs::create_dir_all(parent)?;
        }
        let state = Arc::new(Mutex::new(ProgressSnapshot {
            total,
            ..ProgressSnapshot::default()
        }));
        let task_state = Arc::clone(&state);
        let (stop, mut stopped) = tokio::sync::oneshot::channel();
        let started = Instant::now();
        let task = tokio::spawn(async move {
            let start = tokio::time::Instant::now() + Duration::from_secs(30);
            let mut interval = tokio::time::interval_at(start, Duration::from_secs(30));
            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        let mut snapshot = task_state.lock().expect("progress state poisoned").clone();
                        snapshot.elapsed_secs = started.elapsed().as_secs();
                        let line = format_progress_line(&snapshot);
                        eprintln!("{line}");
                        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&log) {
                            let _ = writeln!(file, "{line}");
                            let _ = file.flush();
                        }
                    }
                    _ = &mut stopped => break,
                }
            }
        });
        Ok(Self {
            state,
            stop: Some(stop),
            task,
        })
    }

    pub fn begin_task(&self, completed: usize, task_id: impl Into<String>, cost_usd: f64) {
        let mut state = self.state.lock().expect("progress state poisoned");
        state.completed = completed;
        state.task_id = task_id.into();
        state.stage = 0;
        state.step = 0;
        state.n_env_steps = 0;
        state.n_llm_calls = 0;
        state.cost_usd = cost_usd;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &self,
        stage: usize,
        step: usize,
        n_env_steps: usize,
        n_llm_calls: usize,
        cost_usd: f64,
    ) {
        let mut state = self.state.lock().expect("progress state poisoned");
        state.stage = stage;
        state.step = step;
        state.n_env_steps = n_env_steps;
        state.n_llm_calls = n_llm_calls;
        state.cost_usd = cost_usd;
    }

    pub fn complete_task(&self, completed: usize, cost_usd: f64) {
        let mut state = self.state.lock().expect("progress state poisoned");
        state.completed = completed;
        state.cost_usd = cost_usd;
    }

    pub async fn stop(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        let _ = self.task.await;
    }
}
