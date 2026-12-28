pub mod alfworld;
pub mod webshop;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub text: String,
    pub reward: f64,
    pub done: bool,
    pub won: bool,
}

pub trait Env {
    fn reset(
        &mut self,
    ) -> impl std::future::Future<Output = anyhow::Result<(String, String)>> + Send;
    fn step(
        &mut self,
        action: &str,
    ) -> impl std::future::Future<Output = anyhow::Result<Observation>> + Send;
    fn feedback(&self) -> (f64, bool, String);
}
