use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::{Benchmark, PromptSet, Protocol};

#[derive(Debug, Clone, Deserialize)]
pub struct OfficialConfig {
    #[serde(default)]
    pub strategy: StrategyConfig,
    pub topology: TopologyConfig,
    pub task: TaskConfig,
    #[serde(skip)]
    pub max_tokens: usize,
    #[serde(skip)]
    pub base_task_prompt: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StrategyConfig {
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TopologyConfig {
    pub name: String,
    #[serde(default)]
    pub max_steps_per_agent: usize,
    pub roles: Vec<RoleConfig>,
    #[serde(default)]
    pub reset_env_between_agents: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RoleConfig {
    pub name: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub task_prompt: String,
    #[serde(default)]
    pub max_steps: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TaskConfig {
    pub name: String,
    pub max_steps: usize,
}

const fn default_max_tokens() -> usize {
    512
}

impl OfficialConfig {
    pub fn load(
        set: PromptSet,
        bench: Benchmark,
        protocol: Protocol,
        fewshot: bool,
    ) -> anyhow::Result<Self> {
        let suffix = if fewshot && bench == Benchmark::Alfworld {
            "_fewshot"
        } else {
            ""
        };
        let filename = format!("{}{}.yaml", protocol.config_stem(), suffix);
        let path = official_root()
            .join(set.as_str())
            .join(bench.as_str())
            .join(filename);
        let raw = fs::read_to_string(&path)
            .map_err(|error| anyhow::anyhow!("failed to read {}: {error}", path.display()))?;
        let mut config: Self = serde_yaml_ng::from_str(&raw)?;
        config.max_tokens = config.strategy.max_tokens;
        if bench == Benchmark::Alfworld {
            let env_path = official_root()
                .join(set.as_str())
                .join("alfworld/env_config.yaml");
            let env_raw = fs::read_to_string(env_path)?;
            let env_config: serde_yaml_ng::Value = serde_yaml_ng::from_str(&env_raw)?;
            config.base_task_prompt = env_config
                .get("task_prompt")
                .and_then(serde_yaml_ng::Value::as_str)
                .unwrap_or_default()
                .to_owned();
        }
        Ok(config)
    }

    pub fn total_budget(&self) -> usize {
        self.task.max_steps
    }

    pub fn stage_budgets(&self) -> Vec<usize> {
        if self.topology.name == "sas" {
            vec![self.task.max_steps]
        } else if self.topology.name == "sas_contextflow" {
            self.topology
                .roles
                .iter()
                .map(|role| role.max_steps)
                .collect()
        } else {
            vec![self.topology.max_steps_per_agent; self.topology.roles.len()]
        }
    }
}

pub fn verify_official_files() -> anyhow::Result<usize> {
    let root = official_root();
    let manifest = fs::read_to_string(root.join("SHA256SUMS"))?;
    let mut expected = BTreeMap::new();
    for line in manifest.lines().filter(|line| !line.trim().is_empty()) {
        let (digest, path) = line
            .split_once("  ")
            .ok_or_else(|| anyhow::anyhow!("invalid SHA256SUMS line: {line}"))?;
        expected.insert(path.trim_start_matches("./"), digest);
    }
    for (relative, digest) in &expected {
        let bytes = fs::read(root.join(relative))?;
        let actual: String = Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        anyhow::ensure!(actual == **digest, "SHA-256 mismatch for {relative}");
    }
    Ok(expected.len())
}

pub fn official_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("prompts/official")
}

pub fn few_shots(kind: &str) -> anyhow::Result<String> {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../tests/fixtures/golden/official.json"))?;
    Ok(fixture["few_shots_by_kind"][kind]
        .as_str()
        .unwrap_or_default()
        .to_owned())
}
