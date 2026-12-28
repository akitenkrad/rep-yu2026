use std::collections::VecDeque;

use serde::Deserialize;
use yu2026::config::{Benchmark, Condition, PromptSet, Protocol};
use yu2026::env::{Env, Observation};
use yu2026::llm::{ChatClient, ChatMessage, ChatRequest, LlmError, Reply};
use yu2026::prompts::OfficialConfig;
use yu2026::react::parse;
use yu2026::topology::run_episode;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    parse_cases: Vec<ParseCase>,
    webshop_html: Vec<WebshopHtmlCase>,
}

#[derive(Deserialize)]
struct WebshopHtmlCase {
    page_type: String,
    html: String,
    url: String,
    observation: String,
    info: WebshopHtmlInfo,
}

#[derive(Deserialize)]
struct WebshopHtmlInfo {
    #[serde(default)]
    option_types: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    asins: Vec<String>,
    reward: Option<f64>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    prompt_set: String,
    bench: String,
    protocol: String,
    fewshot: bool,
    few_shots: String,
    script: Vec<String>,
    messages: Vec<Vec<ChatMessage>>,
    actions: Vec<String>,
    success: bool,
    reward: f64,
    reports: Vec<String>,
    rewards: std::collections::BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct ParseCase {
    content: String,
    thought: String,
    action: String,
    message: Option<String>,
}

struct MockClient {
    replies: VecDeque<String>,
    messages: Vec<Vec<ChatMessage>>,
}

impl ChatClient for MockClient {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        self.messages.push(request.messages);
        Ok(Reply {
            content: self
                .replies
                .pop_front()
                .unwrap_or_else(|| "Thought: fallback\nAction: look".to_owned()),
            prompt_tokens: 0,
            completion_tokens: 0,
            stop_reason: "stop".to_owned(),
            truncated: false,
            cache_hit: false,
            cost_usd: 0.0,
        })
    }
}

struct MockEnv {
    actions: Vec<String>,
    best: f64,
    rewards: std::collections::BTreeMap<String, f64>,
}

impl Env for MockEnv {
    async fn reset(&mut self) -> anyhow::Result<(String, String)> {
        self.actions.push("RESET".to_owned());
        Ok(("TASK".to_owned(), "OBS0".to_owned()))
    }

    async fn step(&mut self, action: &str) -> anyhow::Result<Observation> {
        self.actions.push(action.to_owned());
        let reward = self.rewards.get(action).copied().unwrap_or(0.0);
        self.best = self.best.max(reward);
        Ok(Observation {
            text: format!("obs<{action}>"),
            reward,
            done: self.rewards.contains_key(action),
            won: reward == 1.0,
        })
    }

    fn feedback(&self) -> (f64, bool, String) {
        (self.best, self.best == 1.0, String::new())
    }
}

#[tokio::test]
async fn t07_official_golden_messages_actions_and_scores_match_byte_for_byte() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../fixtures/golden/official.json")).unwrap();
    assert_eq!(fixture.cases.len(), 52);
    for case in fixture.cases {
        let bench = match case.bench.as_str() {
            "alfworld" => Benchmark::Alfworld,
            "webshop" => Benchmark::Webshop,
            other => panic!("unknown benchmark {other}"),
        };
        let protocol = match case.protocol.as_str() {
            "sas" => Protocol::Sas,
            "sas_contextflow" => Protocol::Contextflow,
            "mas" => Protocol::Mas,
            "sas_plan" => Protocol::SasPlan,
            "mas_relay_insufficient" => Protocol::MasRelayInsufficient,
            other => panic!("unknown protocol {other}"),
        };
        let prompt_set = match case.prompt_set.as_str() {
            "4omini" => PromptSet::FourOMini,
            "qwen2.5-7b" => PromptSet::Qwen2_5_7b,
            "qwen27b" => PromptSet::Qwen27b,
            other => panic!("unknown prompt set {other}"),
        };
        let config = OfficialConfig::load(prompt_set, bench, protocol, case.fewshot).unwrap();
        let mut client = MockClient {
            replies: case.script.into(),
            messages: Vec::new(),
        };
        let mut env = MockEnv {
            actions: Vec::new(),
            best: 0.0,
            rewards: case.rewards,
        };
        let episode = run_episode(
            &Condition::official(bench, protocol),
            &config,
            &case.few_shots,
            0,
            &mut client,
            &mut env,
        )
        .await
        .unwrap();
        assert_eq!(
            client.messages, case.messages,
            "message mismatch: {}",
            case.id
        );
        assert_eq!(env.actions, case.actions, "action mismatch: {}", case.id);
        assert_eq!(
            episode.success, case.success,
            "success mismatch: {}",
            case.id
        );
        assert_eq!(episode.reward, case.reward, "reward mismatch: {}", case.id);
        assert_eq!(
            episode.reports, case.reports,
            "report mismatch: {}",
            case.id
        );
    }
}

#[test]
fn t08_official_golden_parser_cases_match_byte_for_byte() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../fixtures/golden/official.json")).unwrap();
    for case in fixture.parse_cases {
        let actual = parse(&case.content);
        assert_eq!(actual.thought, case.thought);
        assert_eq!(actual.action, case.action);
        assert_eq!(actual.message, case.message);
    }
}

#[test]
fn t14_official_webshop_html_matches_byte_for_byte() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../fixtures/golden/official.json")).unwrap();
    assert_eq!(fixture.webshop_html.len(), 4);
    for case in fixture.webshop_html {
        let (observation, info) =
            yu2026::env::webshop::parse_html(&case.html, &case.page_type, &case.url);
        assert_eq!(
            observation, case.observation,
            "{} observation",
            case.page_type
        );
        assert_eq!(
            info.option_types, case.info.option_types,
            "{} options",
            case.page_type
        );
        assert_eq!(info.asins, case.info.asins, "{} asins", case.page_type);
        assert_eq!(info.reward, case.info.reward, "{} reward", case.page_type);
    }
}
