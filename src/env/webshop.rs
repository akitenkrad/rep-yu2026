use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::Context;
use scraper::{Html, Node};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{Env, Observation};

const SUBPAGES: [&str; 4] = ["Description", "Features", "Reviews", "Attributes"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedTaskCheck {
    pub same_goal_matches: bool,
    pub next_goal_differs: bool,
}

pub fn validate_fixed_task_instructions(
    fixed_5_0: &str,
    fixed_5_1: &str,
    fixed_6_0: &str,
) -> anyhow::Result<FixedTaskCheck> {
    let check = FixedTaskCheck {
        same_goal_matches: fixed_5_0 == fixed_5_1,
        next_goal_differs: fixed_5_0 != fixed_6_0,
    };
    anyhow::ensure!(
        check.same_goal_matches && check.next_goal_differs,
        "WebShop fixed-task check failed: fixed_5_0==fixed_5_1 is {}, fixed_5_0!=fixed_6_0 is {}",
        check.same_goal_matches,
        check.next_goal_differs
    );
    Ok(check)
}

pub async fn verify_fixed_tasks(server_url: &str) -> anyhow::Result<FixedTaskCheck> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let server_url = server_url.trim_end_matches('/');
    let fixed_5_0 = fetch_fixed_instruction(&client, server_url, "fixed_5_0").await?;
    let fixed_5_1 = fetch_fixed_instruction(&client, server_url, "fixed_5_1").await?;
    let fixed_6_0 = fetch_fixed_instruction(&client, server_url, "fixed_6_0").await?;
    validate_fixed_task_instructions(&fixed_5_0, &fixed_5_1, &fixed_6_0)
}

async fn fetch_fixed_instruction(
    client: &reqwest::Client,
    server_url: &str,
    session: &str,
) -> anyhow::Result<String> {
    let url = format!("{server_url}/{session}");
    let response = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("WebShop fixed-task request failed for {session}"))?;
    let status = response.status();
    anyhow::ensure!(
        status.is_success(),
        "WebShop fixed-task request returned HTTP {status} for {session}"
    );
    let html = response.text().await?;
    let (observation, _) = parse_html(&html, "init", &url);
    Ok(WebshopEnv::parse_instruction(&observation))
}

pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "page_type", rename_all = "snake_case")]
pub enum PageState {
    Init {
        session: String,
    },
    Search {
        session: String,
        query: String,
        page: usize,
        asins: Vec<String>,
    },
    Item {
        session: String,
        query: String,
        page: usize,
        asin: String,
        option_types: BTreeMap<String, String>,
        options: BTreeMap<String, String>,
    },
    ItemSub {
        session: String,
        query: String,
        page: usize,
        asin: String,
        subpage: String,
        option_types: BTreeMap<String, String>,
        options: BTreeMap<String, String>,
    },
    End {
        session: String,
        asin: String,
        options: BTreeMap<String, String>,
    },
}

impl PageState {
    pub fn initial(session: impl Into<String>) -> Self {
        Self::Init {
            session: session.into(),
        }
    }

    fn session(&self) -> &str {
        match self {
            Self::Init { session }
            | Self::Search { session, .. }
            | Self::Item { session, .. }
            | Self::ItemSub { session, .. }
            | Self::End { session, .. } => session,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidTransition {
    pub state: PageState,
    pub observation: String,
}

pub fn transition(state: &PageState, action: &str) -> Result<PageState, Box<InvalidTransition>> {
    let invalid = |observation: String| {
        Box::new(InvalidTransition {
            state: state.clone(),
            observation,
        })
    };
    if let Some(query) = bracket_value(action, "search") {
        return match state {
            PageState::Init { session } => Ok(PageState::Search {
                session: session.clone(),
                query: query.to_owned(),
                page: 1,
                asins: Vec::new(),
            }),
            _ => Err(invalid(
                "Invalid action: search is only valid on the home page.".to_owned(),
            )),
        };
    }
    let Some(button) = bracket_value(action, "click") else {
        return Err(invalid(format!("Invalid action format: {action:?}")));
    };
    match button {
        "Buy Now" => match state {
            PageState::Item {
                session,
                asin,
                options,
                ..
            } => Ok(PageState::End {
                session: session.clone(),
                asin: asin.clone(),
                options: options.clone(),
            }),
            _ => Err(invalid(
                "Invalid action: Buy Now is only available on an item page.".to_owned(),
            )),
        },
        "Back to Search" => Ok(PageState::Init {
            session: state.session().to_owned(),
        }),
        "Next >" => match state {
            PageState::Search {
                session,
                query,
                page,
                asins,
            } => Ok(PageState::Search {
                session: session.clone(),
                query: query.clone(),
                page: page + 1,
                asins: asins.clone(),
            }),
            _ => Err(invalid(
                "Invalid action: Next > is only available on a search page.".to_owned(),
            )),
        },
        "< Prev" => match state {
            PageState::Search {
                session,
                query,
                page,
                asins,
            } => Ok(PageState::Search {
                session: session.clone(),
                query: query.clone(),
                page: (*page).saturating_sub(1).max(1),
                asins: asins.clone(),
            }),
            PageState::ItemSub {
                session,
                query,
                page,
                asin,
                option_types,
                options,
                ..
            } => Ok(PageState::Item {
                session: session.clone(),
                query: query.clone(),
                page: *page,
                asin: asin.clone(),
                option_types: option_types.clone(),
                options: options.clone(),
            }),
            PageState::Item {
                session,
                query,
                page,
                ..
            } => Ok(PageState::Search {
                session: session.clone(),
                query: query.clone(),
                page: *page,
                asins: Vec::new(),
            }),
            _ => Err(invalid(
                "Invalid action: < Prev is not available here.".to_owned(),
            )),
        },
        subpage if SUBPAGES.contains(&subpage) => match state {
            PageState::Item {
                session,
                query,
                page,
                asin,
                option_types,
                options,
            } => Ok(PageState::ItemSub {
                session: session.clone(),
                query: query.clone(),
                page: *page,
                asin: asin.clone(),
                subpage: subpage.to_owned(),
                option_types: option_types.clone(),
                options: options.clone(),
            }),
            _ => Err(invalid(format!(
                "Invalid action: {subpage} sub-page is only available on an item page."
            ))),
        },
        other => match state {
            PageState::Search {
                session,
                query,
                page,
                asins,
            } => {
                if !asins.iter().any(|asin| asin == other) {
                    return Err(invalid(format!(
                        "Invalid action: {other:?} is not a visible product."
                    )));
                }
                Ok(PageState::Item {
                    session: session.clone(),
                    query: query.clone(),
                    page: *page,
                    asin: other.to_owned(),
                    option_types: BTreeMap::new(),
                    options: BTreeMap::new(),
                })
            }
            PageState::Item {
                session,
                query,
                page,
                asin,
                option_types,
                options,
            } => {
                let Some(category) = option_types.get(other) else {
                    return Err(invalid(format!(
                        "Invalid action: {other:?} is not a selectable option."
                    )));
                };
                let mut selected = options.clone();
                selected.insert(category.clone(), other.to_owned());
                Ok(PageState::Item {
                    session: session.clone(),
                    query: query.clone(),
                    page: *page,
                    asin: asin.clone(),
                    option_types: option_types.clone(),
                    options: selected,
                })
            }
            _ => Err(invalid(format!(
                "Invalid action: cannot click {other:?} here."
            ))),
        },
    }
}

fn bracket_value<'a>(action: &'a str, verb: &str) -> Option<&'a str> {
    action
        .strip_prefix(verb)?
        .strip_prefix('[')?
        .strip_suffix(']')
}

pub fn process_action(action: &str) -> String {
    let action = action.trim();
    let action = action
        .strip_prefix("Action:")
        .or_else(|| action.strip_prefix("action:"))
        .unwrap_or(action)
        .trim();
    action.lines().next().unwrap_or_default().trim().to_owned()
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PageInfo {
    pub option_types: BTreeMap<String, String>,
    pub asins: Vec<String>,
    pub reward: Option<f64>,
}

/// Port of the official BeautifulSoup traversal used by WebShopEnv._fetch_page.
pub fn parse_html(html: &str, page_type: &str, url: &str) -> (String, PageInfo) {
    let document = Html::parse_document(html);
    let mut observation = String::new();
    let mut option_type = String::new();
    let mut info = PageInfo::default();
    let mut visible = Vec::new();
    let mut count = 0usize;
    let mut product_count = 0usize;
    let mut just_product = 0usize;

    for node in document.tree.root().descendants() {
        let Node::Text(text) = node.value() else {
            continue;
        };
        let Some(parent) = node.parent() else {
            continue;
        };
        let Some(element) = parent.value().as_element() else {
            continue;
        };
        let name = element.name();
        if ["style", "script", "head", "title", "meta", "[document]"].contains(&name) {
            continue;
        }
        let value = text.text.to_string();
        visible.push(value.clone());
        if value == "\n" || value.replace(['\n', ' '], "").replace("\\n", "").is_empty() {
            continue;
        }
        let processed = if name == "button" {
            format!("\n[{value}] ")
        } else if name == "label" {
            info.option_types.insert(value.clone(), option_type.clone());
            if url.contains(&format!("'{value}'")) {
                format!("[[{value}]]")
            } else {
                format!("[{value}]")
            }
        } else if element.attr("class") == Some("product-link") {
            let output = if product_count < 3 {
                format!("\n[{value}] ")
            } else {
                String::new()
            };
            product_count += 1;
            info.asins.push(value);
            just_product = 0;
            output
        } else {
            let mut output = format!("\n{value} ");
            if count < 2 && page_type != "init" {
                output.clear();
            }
            if just_product <= 2 && product_count >= 4 {
                output.clear();
            }
            option_type = value;
            count += 1;
            output
        };
        just_product += 1;
        observation.push_str(&processed);
    }
    if let Some(index) = visible
        .iter()
        .position(|text| text == "Your score (min 0.0, max 1.0)")
        && let Some(score) = visible
            .get(index + 1)
            .and_then(|score| score.parse::<f64>().ok())
    {
        info.reward = Some(score);
        observation = format!("Your score (min 0.0, max 1.0): {}", visible[index + 1]);
    }
    (observation, info)
}

pub struct WebshopEnv {
    client: reqwest::Client,
    server_url: String,
    state: PageState,
    instruction: String,
    done: bool,
    best_reward: f64,
}

impl WebshopEnv {
    pub fn new(server_url: impl Into<String>, goal: usize, agent: usize) -> Self {
        let session = format!("fixed_{goal}_{agent}");
        Self {
            client: reqwest::Client::new(),
            server_url: server_url.into().trim_end_matches('/').to_owned(),
            state: PageState::initial(session),
            instruction: String::new(),
            done: false,
            best_reward: 0.0,
        }
    }

    fn url(&self) -> String {
        let options = |values: &BTreeMap<String, String>| {
            let entries = values
                .iter()
                .map(|(key, value)| format!("'{key}': '{value}'"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{entries}}}")
        };
        match &self.state {
            PageState::Init { session } => format!("{}/{session}", self.server_url),
            PageState::Search {
                session,
                query,
                page,
                ..
            } => format!(
                "{}/search_results/{session}/{query}/{page}",
                self.server_url
            ),
            PageState::Item {
                session,
                query,
                page,
                asin,
                options: selected,
                ..
            } => {
                format!(
                    "{}/item_page/{session}/{asin}/{query}/{page}/{}",
                    self.server_url,
                    options(selected)
                )
            }
            PageState::ItemSub {
                session,
                query,
                page,
                asin,
                subpage,
                options: selected,
                ..
            } => {
                format!(
                    "{}/item_sub_page/{session}/{asin}/{query}/{page}/{subpage}/{}",
                    self.server_url,
                    options(selected)
                )
            }
            PageState::End {
                session,
                asin,
                options: selected,
            } => {
                format!(
                    "{}/done/{session}/{asin}/{}",
                    self.server_url,
                    options(selected)
                )
            }
        }
    }

    async fn fetch(&mut self) -> anyhow::Result<(String, PageInfo)> {
        let url = self.url();
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .context("WebShop request failed")?;
        let status = response.status();
        if !status.is_success() {
            anyhow::bail!("WebShop server returned HTTP {status} for {url}");
        }
        let html = response
            .text()
            .await
            .context("WebShop response body failed")?;
        let page_type = match self.state {
            PageState::Init { .. } => "init",
            PageState::Search { .. } => "search",
            PageState::Item { .. } => "item",
            PageState::ItemSub { .. } => "item_sub",
            PageState::End { .. } => "end",
        };
        Ok(parse_html(&html, page_type, &url))
    }

    fn merge_info(&mut self, info: &PageInfo) {
        match &mut self.state {
            PageState::Search { asins, .. } => *asins = info.asins.clone(),
            PageState::Item { option_types, .. } | PageState::ItemSub { option_types, .. }
                if !info.option_types.is_empty() =>
            {
                *option_types = info.option_types.clone()
            }
            _ => {}
        }
    }

    fn parse_instruction(observation: &str) -> String {
        let lines = observation
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>();
        for (index, line) in lines.iter().enumerate() {
            if line.to_ascii_lowercase().starts_with("instruction:") {
                let rest = line["instruction:".len()..].trim();
                if !rest.is_empty() {
                    return rest.to_owned();
                }
                if let Some(next) = lines.get(index + 1).filter(|line| !line.starts_with('[')) {
                    return (*next).to_owned();
                }
            }
        }
        observation.trim().to_owned()
    }
}

impl Env for WebshopEnv {
    async fn reset(&mut self) -> anyhow::Result<(String, String)> {
        let session = self.state.session().to_owned();
        self.state = PageState::initial(session);
        self.done = false;
        self.best_reward = 0.0;
        let (observation, info) = self.fetch().await?;
        self.merge_info(&info);
        self.instruction = Self::parse_instruction(&observation);
        Ok((self.instruction.clone(), observation))
    }

    async fn step(&mut self, action: &str) -> anyhow::Result<Observation> {
        let action = process_action(action);
        if action.starts_with("think[") {
            return Ok(Observation {
                text: "OK.".to_owned(),
                reward: 0.0,
                done: self.done,
                won: false,
            });
        }
        let next = match transition(&self.state, &action) {
            Ok(next) => next,
            Err(error) => {
                return Ok(Observation {
                    text: error.observation,
                    reward: 0.0,
                    done: false,
                    won: false,
                });
            }
        };
        let option_feedback = match (&self.state, &next) {
            (
                PageState::Item {
                    options: before, ..
                },
                PageState::Item { options: after, .. },
            ) if before != after => {
                bracket_value(&action, "click").map(|button| format!("You have clicked {button}."))
            }
            _ => None,
        };
        self.state = next;
        let (mut text, info) = self.fetch().await?;
        if let Some(feedback) = option_feedback {
            text = feedback;
        }
        self.merge_info(&info);
        let reward = info.reward.unwrap_or(0.0);
        self.best_reward = self.best_reward.max(reward);
        self.done = matches!(self.state, PageState::End { .. });
        Ok(Observation {
            text,
            reward,
            done: self.done,
            won: reward == 1.0,
        })
    }

    fn feedback(&self) -> (f64, bool, String) {
        (
            self.best_reward,
            self.best_reward == 1.0,
            format!("Your score: {:.2}", self.best_reward),
        )
    }
}
