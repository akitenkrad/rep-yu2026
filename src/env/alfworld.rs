use regex::Regex;
use serde::Deserialize;
use serde_json::json;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::tasks::Task;

use super::{Env, Observation};

pub fn process_action(action: &str) -> String {
    let first = action.trim().replace(['<', '>'], "");
    let first = first.lines().next().unwrap_or_default();
    let cleaned = first.replace("OK.", "").replace("OK", "").trim().to_owned();
    let put = Regex::new(r"(?i)^put\s+(.+?)\s+(?:in/on|in|on)\s+(.+)$")
        .expect("static ALFWorld action regex");
    put.captures(&cleaned).map_or(cleaned.clone(), |captures| {
        format!("move {} to {}", &captures[1], &captures[2])
    })
}

pub fn is_think(action: &str) -> bool {
    action.to_ascii_lowercase().contains("think:")
}

pub struct AlfworldBridge {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    timeout: Duration,
    task: String,
    initial: Option<String>,
    done: bool,
    won: bool,
}

impl AlfworldBridge {
    pub async fn start(task: &Task, data_root: &Path, timeout: Duration) -> anyhow::Result<Self> {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
        let python = repository.join("bridge/.venv/bin/python");
        let script = repository.join("bridge/alfworld_bridge.py");
        let mut child = Command::new(python)
            .arg(script)
            .current_dir(repository)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing bridge stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing bridge stdout"))?;
        let mut bridge = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout).lines(),
            timeout,
            task: task.text.clone(),
            initial: None,
            done: false,
            won: false,
        };
        let gamefile = task
            .gamefile
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("ALFWorld task has no gamefile"))?;
        let response = bridge
            .exchange(json!({
                "op": "init",
                "task": task.text,
                "gamefile": gamefile,
                "data_root": data_root,
            }))
            .await?;
        bridge.initial = Some(response.obs);
        Ok(bridge)
    }

    async fn exchange(&mut self, message: serde_json::Value) -> anyhow::Result<BridgeResponse> {
        let mut encoded = serde_json::to_vec(&message)?;
        encoded.push(b'\n');
        self.stdin.write_all(&encoded).await?;
        self.stdin.flush().await?;
        let line = tokio::time::timeout(self.timeout, self.stdout.next_line())
            .await
            .map_err(|_| anyhow::anyhow!("ALFWorld bridge timed out after {:?}", self.timeout))??
            .ok_or_else(|| {
                let status = self.child.try_wait().ok().flatten();
                anyhow::anyhow!("ALFWorld bridge stopped unexpectedly: {status:?}")
            })?;
        let response: BridgeResponse = serde_json::from_str(&line)?;
        if !response.ok {
            anyhow::bail!(
                response
                    .error
                    .unwrap_or_else(|| "unknown ALFWorld bridge error".to_owned())
            );
        }
        Ok(response)
    }

    pub async fn close(mut self) -> anyhow::Result<()> {
        let _ = self.exchange(json!({"op": "close"})).await?;
        tokio::time::timeout(self.timeout, self.child.wait())
            .await
            .map_err(|_| anyhow::anyhow!("ALFWorld bridge did not exit after close"))??;
        Ok(())
    }
}

impl Env for AlfworldBridge {
    async fn reset(&mut self) -> anyhow::Result<(String, String)> {
        let observation = if let Some(initial) = self.initial.take() {
            initial
        } else {
            self.exchange(json!({"op": "reset"})).await?.obs
        };
        self.done = false;
        self.won = false;
        Ok((self.task.clone(), observation))
    }

    async fn step(&mut self, action: &str) -> anyhow::Result<Observation> {
        let action = process_action(action);
        if is_think(&action) {
            return Ok(Observation {
                text: "OK.".to_owned(),
                reward: -1.0,
                done: self.done,
                won: false,
            });
        }
        let response = self
            .exchange(json!({"op": "step", "action": action}))
            .await?;
        self.done = response.done;
        self.won |= response.won;
        Ok(Observation {
            text: response.obs,
            reward: response.reward,
            done: response.done,
            won: response.won,
        })
    }

    fn feedback(&self) -> (f64, bool, String) {
        (
            f64::from(self.won),
            self.won,
            if self.won {
                "You successfully completed the task!".to_owned()
            } else {
                "You failed to complete the task.".to_owned()
            },
        )
    }
}

#[derive(Debug, Deserialize)]
struct BridgeResponse {
    ok: bool,
    #[serde(default)]
    obs: String,
    #[serde(default)]
    reward: f64,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    won: bool,
    error: Option<String>,
}
