use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Benchmark {
    Alfworld,
    Webshop,
}

impl Benchmark {
    pub const fn total_tasks(self) -> usize {
        match self {
            Self::Alfworld => 134,
            Self::Webshop => 100,
        }
    }

    pub const fn total_budget(self) -> usize {
        match self {
            Self::Alfworld => 50,
            Self::Webshop => 60,
        }
    }

    pub const fn stage_budget(self) -> usize {
        self.total_budget() / 2
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Alfworld => "alfworld",
            Self::Webshop => "webshop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Protocol {
    Sas,
    Contextflow,
    Mas,
    SasPlan,
    MasRelayInsufficient,
}

impl Protocol {
    pub const fn config_stem(self) -> &'static str {
        match self {
            Self::Sas => "sas",
            Self::Contextflow => "sas_contextflow",
            Self::Mas => "mas",
            Self::SasPlan => "sas_plan",
            Self::MasRelayInsufficient => "mas_relay_insufficient",
        }
    }

    pub const fn is_mas(self) -> bool {
        matches!(self, Self::Mas | Self::MasRelayInsufficient)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
pub enum PromptSet {
    #[serde(rename = "4omini")]
    #[value(name = "4omini")]
    FourOMini,
    #[serde(rename = "qwen2.5-7b")]
    #[value(name = "qwen2.5-7b")]
    Qwen2_5_7b,
    #[serde(rename = "qwen27b")]
    #[value(name = "qwen27b")]
    Qwen27b,
}

impl PromptSet {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FourOMini => "4omini",
            Self::Qwen2_5_7b => "qwen2.5-7b",
            Self::Qwen27b => "qwen27b",
        }
    }

    pub fn infer(model: &str) -> Option<Self> {
        let lower = model.to_ascii_lowercase();
        if lower == "gpt-4o-mini-2024-07-18" || lower == "gpt-4o-mini" {
            Some(Self::FourOMini)
        } else if lower.contains("qwen2.5") && lower.contains("7b") {
            Some(Self::Qwen2_5_7b)
        } else if lower.contains("qwen3.5") && lower.contains("27b") {
            Some(Self::Qwen27b)
        } else {
            None
        }
    }
}

macro_rules! factor_enum {
    ($name:ident { $($variant:ident => $wire:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
        #[serde(rename_all = "kebab-case")]
        pub enum $name { $($variant),+ }
    };
}

factor_enum!(RelayVisibility { FirstStep => "first-step", Persistent => "persistent" });
factor_enum!(EnvBetween { Reset => "reset", Carry => "carry" });
factor_enum!(TerminalScope { Worker => "worker", Episode => "episode" });
factor_enum!(HistoryAction { Raw => "raw", Processed => "processed" });
factor_enum!(MaxTokensPolicy { Official => "official", Fixed512 => "fixed512" });
factor_enum!(ExecutorRule6 { Included => "included", Excluded => "excluded" });
factor_enum!(FewshotInjection { PerWorker => "per-worker", Once => "once", PerStage => "per-stage" });

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Factors {
    pub relay_visibility: RelayVisibility,
    pub env_between: EnvBetween,
    pub terminal_scope: TerminalScope,
    pub history_action: HistoryAction,
    pub max_tokens: MaxTokensPolicy,
    pub executor_rule6: ExecutorRule6,
    pub fewshot_injection: FewshotInjection,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Condition {
    pub benchmark: Benchmark,
    pub protocol: Protocol,
    pub factors: Factors,
}

impl Condition {
    pub fn official(benchmark: Benchmark, protocol: Protocol) -> Self {
        let is_mas = protocol.is_mas();
        let is_alfworld = benchmark == Benchmark::Alfworld;
        Self {
            benchmark,
            protocol,
            factors: Factors {
                relay_visibility: RelayVisibility::FirstStep,
                env_between: if is_mas && is_alfworld {
                    EnvBetween::Reset
                } else {
                    EnvBetween::Carry
                },
                terminal_scope: if is_mas {
                    TerminalScope::Worker
                } else {
                    TerminalScope::Episode
                },
                history_action: if is_mas {
                    HistoryAction::Raw
                } else {
                    HistoryAction::Processed
                },
                max_tokens: MaxTokensPolicy::Official,
                executor_rule6: if protocol == Protocol::Contextflow && is_alfworld {
                    ExecutorRule6::Included
                } else {
                    ExecutorRule6::Excluded
                },
                fewshot_injection: if is_mas {
                    FewshotInjection::PerWorker
                } else {
                    FewshotInjection::Once
                },
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweepCondition {
    pub label: String,
    pub condition: Condition,
    pub changed_factors: Vec<&'static str>,
}

pub fn default_sweep_labels(benchmark: Benchmark) -> Vec<&'static str> {
    match benchmark {
        Benchmark::Alfworld => vec!["M1", "M2", "M3", "M4", "M5", "C1", "C2", "C3"],
        Benchmark::Webshop => vec!["M1", "M3", "M4", "M5"],
    }
}

pub fn sweep_condition(benchmark: Benchmark, raw_label: &str) -> anyhow::Result<SweepCondition> {
    let label = raw_label.trim().to_ascii_uppercase();
    let protocol = if label.starts_with('C') {
        Protocol::Contextflow
    } else {
        Protocol::Mas
    };
    let mut condition = Condition::official(benchmark, protocol);
    let changed_factors = match (benchmark, label.as_str()) {
        (_, "M0") => vec![],
        (_, "M1") => {
            condition.factors.relay_visibility = RelayVisibility::Persistent;
            vec!["relay_visibility"]
        }
        (Benchmark::Alfworld, "M2") => {
            condition.factors.env_between = EnvBetween::Carry;
            vec!["env_between"]
        }
        (_, "M3") => {
            condition.factors.terminal_scope = TerminalScope::Episode;
            vec!["terminal_scope"]
        }
        (_, "M4") => {
            condition.factors.history_action = HistoryAction::Processed;
            vec!["history_action"]
        }
        (Benchmark::Alfworld, "M5") => {
            condition.factors.relay_visibility = RelayVisibility::Persistent;
            condition.factors.env_between = EnvBetween::Carry;
            condition.factors.terminal_scope = TerminalScope::Episode;
            condition.factors.history_action = HistoryAction::Processed;
            vec![
                "relay_visibility",
                "env_between",
                "terminal_scope",
                "history_action",
            ]
        }
        (Benchmark::Webshop, "M5") => {
            condition.factors.relay_visibility = RelayVisibility::Persistent;
            condition.factors.terminal_scope = TerminalScope::Episode;
            condition.factors.history_action = HistoryAction::Processed;
            vec!["relay_visibility", "terminal_scope", "history_action"]
        }
        (Benchmark::Alfworld, "C1") => {
            condition.factors.env_between = EnvBetween::Reset;
            vec!["env_between"]
        }
        (Benchmark::Alfworld, "C2") => {
            condition.factors.executor_rule6 = ExecutorRule6::Excluded;
            vec!["executor_rule6"]
        }
        (Benchmark::Alfworld, "C3") => {
            condition.factors.executor_rule6 = ExecutorRule6::Excluded;
            condition.factors.max_tokens = MaxTokensPolicy::Fixed512;
            vec!["executor_rule6", "max_tokens"]
        }
        (Benchmark::Webshop, "M2" | "C1" | "C2" | "C3") => {
            anyhow::bail!("sweep condition {label} does not apply to WebShop")
        }
        _ => anyhow::bail!("unknown sweep condition {label}"),
    };
    Ok(SweepCondition {
        label,
        condition,
        changed_factors,
    })
}
