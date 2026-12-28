use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{ChatClient, ChatRequest, LlmError, Provider, Reply};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheIdentity {
    pub provider: Provider,
    pub model: String,
    pub digest: Option<String>,
    pub endpoint: String,
    pub provider_options: serde_json::Value,
    pub request: ChatRequest,
}

pub struct CachedClient<C> {
    inner: C,
    cache: ResponseCache,
    provider: Provider,
    model: String,
    digest: Option<String>,
    endpoint: String,
    provider_options: serde_json::Value,
    cost_usd: f64,
    cache_hits: usize,
    n_ctx_overflow: usize,
    n_truncated: usize,
    tokens_in: u64,
    tokens_out: u64,
}

impl<C> CachedClient<C> {
    pub fn new(
        inner: C,
        provider: Provider,
        model: impl Into<String>,
        digest: Option<String>,
        endpoint: impl Into<String>,
    ) -> Self {
        Self::new_with_provider_options(
            inner,
            provider,
            model,
            digest,
            endpoint,
            serde_json::json!({}),
        )
    }

    pub fn new_with_provider_options(
        inner: C,
        provider: Provider,
        model: impl Into<String>,
        digest: Option<String>,
        endpoint: impl Into<String>,
        provider_options: serde_json::Value,
    ) -> Self {
        Self {
            inner,
            cache: ResponseCache::default_local(),
            provider,
            model: model.into(),
            digest,
            endpoint: endpoint.into(),
            provider_options,
            cost_usd: 0.0,
            cache_hits: 0,
            n_ctx_overflow: 0,
            n_truncated: 0,
            tokens_in: 0,
            tokens_out: 0,
        }
    }

    pub const fn cost_usd(&self) -> f64 {
        self.cost_usd
    }
    pub const fn cache_hits(&self) -> usize {
        self.cache_hits
    }
    pub const fn n_ctx_overflow(&self) -> usize {
        self.n_ctx_overflow
    }
    pub const fn n_truncated(&self) -> usize {
        self.n_truncated
    }
    pub const fn tokens_in(&self) -> u64 {
        self.tokens_in
    }
    pub const fn tokens_out(&self) -> u64 {
        self.tokens_out
    }
}

impl<C: ChatClient + Send> ChatClient for CachedClient<C> {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        let identity = CacheIdentity::new(
            self.provider,
            &self.model,
            self.digest.as_deref(),
            &self.endpoint,
            &request,
        )
        .with_provider_options(self.provider_options.clone());
        if let Some(mut reply) = self.cache.load(&identity)? {
            self.cache_hits += 1;
            self.n_truncated += usize::from(reply.truncated);
            self.tokens_in = self.tokens_in.saturating_add(reply.prompt_tokens);
            self.tokens_out = self.tokens_out.saturating_add(reply.completion_tokens);
            reply.cache_hit = true;
            return Ok(reply);
        }
        let mut reply = match self.inner.chat(request).await {
            Ok(reply) => reply,
            Err(LlmError::ContextOverflow) => {
                self.n_ctx_overflow += 1;
                return Err(LlmError::ContextOverflow);
            }
            Err(error) => return Err(error),
        };
        reply.cache_hit = false;
        self.n_truncated += usize::from(reply.truncated);
        self.tokens_in = self.tokens_in.saturating_add(reply.prompt_tokens);
        self.tokens_out = self.tokens_out.saturating_add(reply.completion_tokens);
        self.cost_usd += reply.cost_usd;
        self.cache.store(&identity, &reply)?;
        Ok(reply)
    }
}

impl CacheIdentity {
    pub fn new(
        provider: Provider,
        model: impl Into<String>,
        digest: Option<&str>,
        endpoint: impl Into<String>,
        request: &ChatRequest,
    ) -> Self {
        Self {
            provider,
            model: model.into(),
            digest: digest.map(str::to_owned),
            endpoint: endpoint.into(),
            provider_options: serde_json::json!({}),
            request: request.clone(),
        }
    }

    pub fn with_provider_options(mut self, options: serde_json::Value) -> Self {
        self.provider_options = options;
        self
    }
}

pub fn cache_key(identity: &CacheIdentity) -> String {
    let canonical = serde_json::to_vec(identity).expect("cache identity is serializable");
    Sha256::digest(canonical)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[derive(Debug, Clone)]
pub struct ResponseCache {
    root: PathBuf,
}

impl ResponseCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn default_local() -> Self {
        Self::new(".llm_cache")
    }

    pub fn load(&self, identity: &CacheIdentity) -> Result<Option<Reply>, LlmError> {
        let path = self.path(identity);
        match fs::read(path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn store(&self, identity: &CacheIdentity, reply: &Reply) -> Result<(), LlmError> {
        fs::create_dir_all(&self.root)?;
        let destination = self.path(identity);
        let temporary = self.root.join(format!(
            ".{}.tmp-{}",
            cache_key(identity),
            std::process::id()
        ));
        let mut file = File::create(&temporary)?;
        serde_json::to_writer(&mut file, reply)?;
        file.flush()?;
        file.sync_all()?;
        fs::rename(temporary, destination)?;
        Ok(())
    }

    fn path(&self, identity: &CacheIdentity) -> PathBuf {
        self.root.join(format!("{}.json", cache_key(identity)))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}
