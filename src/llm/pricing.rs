#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Price {
    pub model: &'static str,
    pub input_per_million: f64,
    pub output_per_million: f64,
    pub checked_at: &'static str,
    pub source: &'static str,
}

impl Price {
    pub fn cost(self, input_tokens: u64, output_tokens: u64) -> f64 {
        (input_tokens as f64 * self.input_per_million
            + output_tokens as f64 * self.output_per_million)
            / 1_000_000.0
    }
}

const PRICES: &[Price] = &[
    Price {
        model: "claude-opus-5-6",
        input_per_million: 4.0,
        output_per_million: 20.0,
        checked_at: "2026-12-10",
        source: "Anthropic pricing documentation",
    },
    Price {
        model: "claude-sonnet-5-6",
        input_per_million: 2.0,
        output_per_million: 10.0,
        checked_at: "2026-12-10",
        source: "Anthropic pricing documentation",
    },
];

pub fn lookup(model: &str) -> Option<Price> {
    PRICES.iter().copied().find(|price| price.model == model)
}
