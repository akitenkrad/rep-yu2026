use serde::{Deserialize, Serialize};

use crate::llm::ChatMessage;

pub const REACT_SYSTEM_PROMPT: &str = "Use the following format for every response:\n  Thought: <your reasoning about what to do next>\n  Action: <the exact action to take>\n\nRules:\n- Always output exactly ONE action per response.\n- Start with a Thought line, then an Action line.\n";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub observation_in: String,
    pub thought: String,
    pub action: String,
    pub observation_out: String,
}

#[derive(Debug, Clone)]
pub struct ReactInput<'a> {
    pub task: &'a str,
    pub observation: &'a str,
    pub task_prompt: &'a str,
    pub role_prompt: &'a str,
    pub history: Vec<HistoryEntry>,
    pub inbox: Vec<(String, String)>,
    pub few_shots: &'a str,
    pub force_few_shots: bool,
    pub memory_context: &'a str,
    pub step_number: usize,
    pub max_steps: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOutput {
    pub thought: String,
    pub action: String,
    pub message: Option<String>,
}

pub fn build_messages(input: &ReactInput<'_>) -> Vec<ChatMessage> {
    let mut combined = REACT_SYSTEM_PROMPT.trim().to_owned();
    if !input.task_prompt.trim().is_empty() {
        combined.push_str("\n\n");
        combined.push_str(input.task_prompt.trim());
    }
    if !input.role_prompt.trim().is_empty() {
        combined.push_str("\n\n");
        combined.push_str(input.role_prompt.trim());
    }

    let step_tag = if input.max_steps > 0 {
        format!("\n[Step {}/{}]", input.step_number + 1, input.max_steps)
    } else {
        String::new()
    };
    let first_obs = input
        .history
        .first()
        .map_or(input.observation, |entry| entry.observation_in.as_str());
    let mut first = format!("Task: {}\n\nObservation: {first_obs}", input.task);
    if input.history.is_empty() && !input.few_shots.is_empty() {
        first = format!("{}\n\n{first}", input.few_shots);
    }
    if !input.memory_context.is_empty() {
        first = format!("{}\n\n{first}", input.memory_context);
    }
    if input.history.is_empty() && !input.inbox.is_empty() {
        first.push_str("\n\nMessages from teammates:\n");
        first.push_str(&inbox_lines(&input.inbox));
    }
    if input.history.is_empty() {
        first.push_str(&step_tag);
    }

    let mut messages = vec![ChatMessage::system(combined), ChatMessage::user(first)];
    for (index, entry) in input.history.iter().enumerate() {
        messages.push(ChatMessage::assistant(format!(
            "Thought: {}\nAction: {}",
            entry.thought, entry.action
        )));
        let mut observation = format!("Observation: {}", entry.observation_out);
        if index + 1 == input.history.len() {
            if input.force_few_shots && !input.few_shots.is_empty() {
                observation = format!("{}\n\n{observation}", input.few_shots);
            }
            if !input.inbox.is_empty() {
                observation.push_str("\n\nMessages from teammates:\n");
                observation.push_str(&inbox_lines(&input.inbox));
            }
            observation.push_str(&step_tag);
        }
        messages.push(ChatMessage::user(observation));
    }
    messages
}

fn inbox_lines(inbox: &[(String, String)]) -> String {
    inbox
        .iter()
        .map(|(sender, content)| format!("  [{sender}]: {content}"))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn parse(content: &str) -> ParsedOutput {
    let labels = find_labels(content);
    let thought = section(content, &labels, "thought").unwrap_or_default();
    let mut action = section(content, &labels, "action").unwrap_or_default();
    let message = first_line_section(content, &labels, "message").filter(|s| !s.is_empty());
    if action.is_empty() {
        action = content
            .lines()
            .map(str::trim)
            .rfind(|line| {
                !line.is_empty()
                    && !line.to_ascii_lowercase().starts_with("thought:")
                    && !line.to_ascii_lowercase().starts_with("message:")
            })
            .unwrap_or_default()
            .to_owned();
    }
    ParsedOutput {
        thought,
        action,
        message,
    }
}

fn find_labels(content: &str) -> Vec<(usize, usize, &'static str)> {
    let mut labels = Vec::new();
    let mut offset = 0;
    for line in content.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let leading = line.len() - trimmed.len();
        let lower = trimmed.to_ascii_lowercase();
        for (prefix, name) in [
            ("thought:", "thought"),
            ("action:", "action"),
            ("observation:", "observation"),
            ("message:", "message"),
        ] {
            if lower.starts_with(prefix) {
                let start = offset + leading;
                labels.push((start, start + prefix.len(), name));
                break;
            }
        }
        offset += line.len();
    }
    labels
}

fn section(content: &str, labels: &[(usize, usize, &'static str)], name: &str) -> Option<String> {
    let (index, (_, body_start, _)) = labels
        .iter()
        .enumerate()
        .find(|(_, label)| label.2 == name)?;
    let end = labels.get(index + 1).map_or(content.len(), |label| label.0);
    Some(content[*body_start..end].trim().to_owned())
}

fn first_line_section(
    content: &str,
    labels: &[(usize, usize, &'static str)],
    name: &str,
) -> Option<String> {
    let (_, body_start, _) = labels.iter().find(|label| label.2 == name)?;
    Some(
        content[*body_start..]
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_owned(),
    )
}
