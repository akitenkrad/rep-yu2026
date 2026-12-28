use serde::{Deserialize, Serialize};

use crate::config::Benchmark;

pub fn select_positions(
    total: usize,
    tasks: Option<&[usize]>,
    limit: Option<usize>,
    offset: usize,
) -> anyhow::Result<Vec<usize>> {
    if let Some(positions) = tasks {
        anyhow::ensure!(
            limit.is_none() && offset == 0,
            "--tasks cannot be used with --limit or --offset"
        );
        let mut seen = std::collections::BTreeSet::new();
        for &position in positions {
            anyhow::ensure!(position < total, "task position {position} is out of range");
            anyhow::ensure!(seen.insert(position), "duplicate task position {position}");
        }
        return Ok(positions.to_vec());
    }
    anyhow::ensure!(offset <= total, "--offset exceeds task count");
    let count = limit.unwrap_or(total - offset).min(total - offset);
    Ok((offset..offset + count).collect())
}

pub const fn effective_partial(selected_partial: bool, attempted: usize, selected: usize) -> bool {
    selected_partial || attempted < selected
}

pub const fn communication_failure_streak(current: usize, qualifying_error: bool) -> usize {
    if qualifying_error {
        current.saturating_add(1)
    } else {
        0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskId {
    Alfworld(usize),
    Webshop(usize),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    pub id: TaskId,
    pub text: String,
    pub kind: String,
    pub gamefile: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OfficialAlfworldTask {
    goal: String,
    gamefile: String,
}

pub fn load(benchmark: Benchmark) -> anyhow::Result<Vec<Task>> {
    match benchmark {
        Benchmark::Alfworld => load_alfworld(),
        Benchmark::Webshop => Ok((5..=104)
            .map(|goal| Task {
                id: TaskId::Webshop(goal),
                text: String::new(),
                kind: "webshop".to_owned(),
                gamefile: None,
            })
            .collect()),
    }
}

fn load_alfworld() -> anyhow::Result<Vec<Task>> {
    let raw: Vec<OfficialAlfworldTask> = serde_json::from_str(include_str!(
        "../prompts/official/alfworld_tasks_suffix.json"
    ))?;
    anyhow::ensure!(
        raw.len() == 134,
        "official ALFWorld list has {} tasks, expected 134",
        raw.len()
    );
    Ok(raw
        .into_iter()
        .enumerate()
        .map(|(index, item)| Task {
            id: TaskId::Alfworld(index),
            text: item
                .goal
                .split("___")
                .next()
                .unwrap_or(&item.goal)
                .trim()
                .to_owned(),
            kind: infer_kind(&item.gamefile).to_owned(),
            gamefile: Some(item.gamefile),
        })
        .collect())
}

fn infer_kind(gamefile: &str) -> &'static str {
    [
        "pick_and_place",
        "pick_clean_then_place",
        "pick_heat_then_place",
        "pick_cool_then_place",
        "look_at_obj",
        "pick_two_obj",
    ]
    .into_iter()
    .find(|kind| gamefile.contains(kind))
    .unwrap_or("unknown")
}
