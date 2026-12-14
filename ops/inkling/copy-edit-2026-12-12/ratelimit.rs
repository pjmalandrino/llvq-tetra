//! Token buckets keyed by client, for a server that answers many clients from one thread.
//!
//! Each client owns a bucket that holds up to `burst` tokens and refills at `rate` tokens a second. A request
//! takes one token, or is refused with the time to wait. Buckets idle for longer than `idle` are dropped by
//! `sweep`, so the table does not grow without bound. Time is passed in by the caller, in milliseconds, so the
//! limiter is deterministic and testable.

use std::collections::HashMap;
use std::fmt;

/// The limiter's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Tokens added a second.
    pub rate: f64,
    /// Tokens a bucket holds at most.
    pub burst: f64,
    /// Milliseconds after which an untouched bucket is dropped.
    pub idle: u64,
}

impl Limits {
    pub fn new(rate: f64, burst: f64, idle: u64) -> Result<Self, LimitError> {
        if !(rate > 0.0 && rate.is_finite()) {
            return Err(LimitError::BadRate(rate));
        }
        if !(burst >= 1.0 && burst.is_finite()) {
            return Err(LimitError::BadBurst(burst));
        }
        Ok(Limits { rate, burst, idle })
    }
}

/// Why the settings were refused.
#[derive(Debug, Clone, PartialEq)]
pub enum LimitError {
    BadRate(f64),
    BadBurst(f64),
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LimitError::BadRate(r) => write!(f, "rate {r}: a positive finite number of tokens a second"),
            LimitError::BadBurst(b) => write!(f, "burst {b}: at least one token"),
        }
    }
}

impl std::error::Error for LimitError {}

/// What a request got.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decision {
    /// Served; the tokens left in the bucket.
    Allowed { left: f64 },
    /// Refused; milliseconds until one token is there.
    Refused { wait_ms: u64 },
}

#[derive(Debug, Clone, Copy)]
struct Bucket {
    tokens: f64,
    last_ms: u64,
}

impl Bucket {
    fn full(limits: &Limits, now_ms: u64) -> Self {
        Bucket { tokens: limits.burst, last_ms: now_ms }
    }

    fn refill(&mut self, limits: &Limits, now_ms: u64) {
        let elapsed = now_ms.saturating_sub(self.last_ms) as f64 / 1000.0;
        self.tokens = (self.tokens + elapsed * limits.rate).min(limits.burst);
        self.last_ms = self.last_ms.max(now_ms);
    }
}

/// The limiter: one bucket a client.
pub struct Limiter {
    limits: Limits,
    buckets: HashMap<String, Bucket>,
    served: u64,
    refused: u64,
}

impl Limiter {
    pub fn new(limits: Limits) -> Self {
        Limiter { limits, buckets: HashMap::new(), served: 0, refused: 0 }
    }

    /// One request of `client` at `now_ms`.
    pub fn check(&mut self, client: &str, now_ms: u64) -> Decision {
        self.check_n(client, 1.0, now_ms)
    }

    /// A request that costs `cost` tokens; a cost above the burst is always refused.
    pub fn check_n(&mut self, client: &str, cost: f64, now_ms: u64) -> Decision {
        let limits = self.limits;
        let bucket = self.buckets.entry(client.to_string()).or_insert_with(|| Bucket::full(&limits, now_ms));
        bucket.refill(&limits, now_ms);
        if cost <= bucket.tokens {
            bucket.tokens -= cost;
            self.served += 1;
            Decision::Allowed { left: bucket.tokens }
        } else {
            self.refused += 1;
            let missing = if cost > limits.burst { f64::INFINITY } else { cost - bucket.tokens };
            let wait = (missing / limits.rate * 1000.0).ceil();
            Decision::Refused { wait_ms: if wait.is_finite() { wait as u64 } else { u64::MAX } }
        }
    }

    /// Drop the buckets untouched since `now_ms - idle`; how many were dropped.
    pub fn sweep(&mut self, now_ms: u64) -> usize {
        let before = self.buckets.len();
        let idle = self.limits.idle;
        self.buckets.retain(|_, b| now_ms.saturating_sub(b.last_ms) < idle);
        before - self.buckets.len()
    }

    /// Clients with a bucket.
    pub fn clients(&self) -> usize {
        self.buckets.len()
    }

    /// Requests served and refused so far.
    pub fn counts(&self) -> (u64, u64) {
        (self.served, self.refused)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limiter() -> Limiter {
        Limiter::new(Limits::new(2.0, 4.0, 10_000).unwrap())
    }

    #[test]
    fn a_burst_then_the_rate() {
        let mut l = limiter();
        for _ in 0..4 {
            assert!(matches!(l.check("a", 0), Decision::Allowed { .. }));
        }
        assert_eq!(l.check("a", 0), Decision::Refused { wait_ms: 500 });
        assert!(matches!(l.check("a", 500), Decision::Allowed { .. }));
        assert_eq!(l.counts(), (5, 1));
    }

    #[test]
    fn clients_do_not_share_a_bucket() {
        let mut l = limiter();
        for _ in 0..4 {
            l.check("a", 0);
        }
        assert!(matches!(l.check("b", 0), Decision::Allowed { left } if left == 3.0));
        assert_eq!(l.clients(), 2);
    }

    #[test]
    fn idle_buckets_are_swept() {
        let mut l = limiter();
        l.check("a", 0);
        l.check("b", 9_000);
        assert_eq!(l.sweep(12_000), 1);
        assert_eq!(l.clients(), 1);
    }

    #[test]
    fn bad_settings_are_refused() {
        assert_eq!(Limits::new(0.0, 4.0, 1), Err(LimitError::BadRate(0.0)));
        assert_eq!(Limits::new(1.0, 0.5, 1), Err(LimitError::BadBurst(0.5)));
        let mut l = limiter();
        assert_eq!(l.check_n("a", 5.0, 0), Decision::Refused { wait_ms: u64::MAX });
    }
}
