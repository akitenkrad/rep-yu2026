use std::collections::VecDeque;
use std::path::Path;
use std::time::Duration;

use yu2026::config::{Benchmark, Condition, PromptSet, Protocol};
use yu2026::env::alfworld::AlfworldBridge;
use yu2026::llm::{ChatClient, ChatRequest, LlmError, Reply};
use yu2026::prompts::OfficialConfig;
use yu2026::tasks::load;
use yu2026::topology::run_episode;

struct MockLlm(VecDeque<&'static str>);

impl ChatClient for MockLlm {
    async fn chat(&mut self, _request: ChatRequest) -> Result<Reply, LlmError> {
        Ok(Reply {
            content: self.0.pop_front().unwrap().to_owned(),
            prompt_tokens: 0,
            completion_tokens: 0,
            stop_reason: "stop".to_owned(),
            truncated: false,
            cache_hit: false,
            cost_usd: 0.0,
        })
    }
}

#[tokio::test]
async fn t13_mock_llm_completes_one_real_alfworld_task() {
    let data_root = Path::new("data/alfworld");
    if !data_root.join("json_2.1.1").is_dir() {
        eprintln!(
            "SKIP: ALFWorld data is unavailable at {}",
            data_root.display()
        );
        return;
    }
    let task = load(Benchmark::Alfworld).unwrap().remove(0);
    let mut env = AlfworldBridge::start(&task, data_root, Duration::from_secs(20))
        .await
        .expect("real ALFWorld bridge should start");
    let mut llm = MockLlm(
        [
            "Thought: find bowl\nAction: go to desk 2",
            "Thought: take bowl\nAction: take bowl 1 from desk 2",
            "Thought: find lamp\nAction: go to desk 1",
            "Thought: use lamp\nAction: use desklamp 1",
        ]
        .into(),
    );
    let config = OfficialConfig::load(
        PromptSet::Qwen2_5_7b,
        Benchmark::Alfworld,
        Protocol::Sas,
        false,
    )
    .unwrap();
    let episode = run_episode(
        &Condition::official(Benchmark::Alfworld, Protocol::Sas),
        &config,
        "",
        0,
        &mut llm,
        &mut env,
    )
    .await
    .unwrap();
    assert!(episode.success);
    assert_eq!(episode.steps.len(), 4);
    assert!(episode.steps.last().unwrap().done);
    env.close().await.unwrap();
}
