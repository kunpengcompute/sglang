//! Per-worker concurrency and in-flight token limiting.
//!
//! The gateway already has a single global token bucket
//! (`max_concurrent_requests`) that caps the total number of in-flight
//! requests across *all* workers. That is not enough when one wants to keep a
//! single worker (say a slow or small one) from being flooded while the other
//! workers stay unrestricted.
//!
//! [`WorkerConcurrencyLimiter`] holds two independent per-worker limits keyed
//! by the worker's base URL: a request-count limit
//! (`worker_concurrency_limits`) and an in-flight prompt-token limit
//! (`worker_token_limits`). Both are enforced at routing time by consulting
//! the worker's live counters (`load()` / `token_load()`), so no extra
//! bookkeeping/permits are required: a worker over a limit is simply skipped
//! in favor of another idle worker.
//!
//! When *every* candidate is over a limit, [`wait_for_capacity`] polls until a
//! slot frees up or a deadline elapses (routing-layer queue).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use crate::core::{Worker, WorkerType};

/// Poll interval while waiting for a worker slot to free up.
pub const WORKER_WAIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Message used when the per-worker wait exceeds its timeout. Shared with
/// routers so the request can be answered with HTTP 408.
pub const WORKER_LIMIT_TIMEOUT_MESSAGE: &str =
    "all workers reached their per-worker request/token limit and the queue wait timed out";

/// Message used when a request's prompt alone exceeds every eligible worker's
/// token limit.
pub const WORKER_REQUEST_TOO_LARGE_MESSAGE: &str =
    "request prompt exceeds the per-worker in-flight token limit";

/// Why [`wait_for_capacity`] could not return a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerCapacityError {
    /// No healthy/available workers at all; waiting would not help.
    NoWorkers,
    /// At least one worker was available but all stayed at their per-worker
    /// limit until the wait deadline.
    Timeout,
    /// Every available worker's token limit is smaller than this single
    /// request, so waiting can never make it fit.
    RequestTooLarge,
}

/// Per-worker limits keyed by worker URL.
///
/// Semantics:
/// - A worker whose URL is present in `limits` may have at most `limit`
///   in-flight requests.
/// - A worker whose URL is present in `token_limits` may have at most `limit`
///   prompt tokens in flight (summed over in-flight requests).
/// - A worker absent from a map is unlimited for that dimension.
/// - Both maps empty (and automatic PP prefill limiting disabled) means the
///   feature is disabled (every worker unlimited).
/// - When both apply, a request must pass both checks.
#[derive(Debug, Clone, Default)]
pub struct WorkerConcurrencyLimiter {
    limits: HashMap<String, usize>,
    token_limits: HashMap<String, usize>,
    pp_prefill_token_limit: bool,
}

impl WorkerConcurrencyLimiter {
    /// Build a limiter from a URL -> request-limit map.
    ///
    /// Entries with a `limit` of `0` are treated as "unlimited" and dropped,
    /// since a hard zero would make the worker permanently unusable.
    pub fn new(limits: HashMap<String, usize>) -> Self {
        Self::new_with_token_limits(limits, HashMap::new())
    }

    /// Build a limiter from a request-count limit map and a token limit map.
    ///
    /// Entries with a `limit` of `0` are treated as "unlimited" and dropped.
    pub fn new_with_token_limits(
        limits: HashMap<String, usize>,
        token_limits: HashMap<String, usize>,
    ) -> Self {
        let limits = limits.into_iter().filter(|(_, limit)| *limit > 0).collect();
        let token_limits = token_limits
            .into_iter()
            .filter(|(_, limit)| *limit > 0)
            .collect();
        Self {
            limits,
            token_limits,
            pp_prefill_token_limit: false,
        }
    }

    /// Automatically bound in-flight prefill prompt tokens for PP > 1 workers
    /// by the worker's reported `max_total_num_tokens` capacity.
    ///
    /// Explicit `worker_token_limits` entries take precedence.
    pub fn with_pp_prefill_token_limit(mut self, enabled: bool) -> Self {
        self.pp_prefill_token_limit = enabled;
        self
    }

    /// Whether any per-worker request-count limit is configured.
    pub fn is_enabled(&self) -> bool {
        !self.limits.is_empty()
    }

    /// Whether any per-worker token limit is configured.
    pub fn is_token_enabled(&self) -> bool {
        !self.token_limits.is_empty() || self.pp_prefill_token_limit
    }

    /// The configured request limit for `worker_url`, or `None` when unlimited.
    pub fn limit_for(&self, worker_url: &str) -> Option<usize> {
        self.limits.get(worker_url).copied()
    }

    /// The configured prompt-token limit for `worker_url`, or `None` when
    /// unlimited.
    pub fn token_limit_for(&self, worker_url: &str) -> Option<usize> {
        self.token_limits.get(worker_url).copied()
    }

    /// Effective in-flight token limit for a worker.
    ///
    /// Explicit URL-scoped limits win. Otherwise, when automatic PP limiting
    /// is enabled, a prefill worker that reports `pp_size > 1` is limited by
    /// its reported `max_total_num_tokens` (the actual L1 KV capacity).
    pub fn effective_token_limit_for_worker(&self, worker: &dyn Worker) -> Option<usize> {
        if let Some(limit) = self.token_limit_for(worker.url()) {
            return Some(limit);
        }
        if !self.pp_prefill_token_limit
            || !matches!(worker.worker_type(), WorkerType::Prefill { .. })
        {
            return None;
        }
        let labels = &worker.metadata().labels;
        let pp_size = labels.get("pp_size")?.parse::<usize>().ok()?;
        if pp_size <= 1 {
            return None;
        }
        labels
            .get("max_total_num_tokens")?
            .parse::<usize>()
            .ok()
            .filter(|limit| *limit > 0)
    }

    /// Whether a worker currently handling `current_load` in-flight requests
    /// can accept one more.
    pub fn has_capacity(&self, worker_url: &str, current_load: usize) -> bool {
        match self.limit_for(worker_url) {
            None => true,
            Some(limit) => current_load < limit,
        }
    }

    /// Whether a worker currently handling `current_tokens` in-flight prompt
    /// tokens can accept a request costing `request_tokens`.
    ///
    /// A request larger than the limit is never admitted, even on an idle
    /// worker; a single prompt cannot fit without violating the bound.
    pub fn has_token_capacity(
        &self,
        worker_url: &str,
        current_tokens: usize,
        request_tokens: usize,
    ) -> bool {
        match self.token_limit_for(worker_url) {
            None => true,
            Some(limit) => current_tokens
                .checked_add(request_tokens)
                .is_some_and(|next| next <= limit),
        }
    }

    /// Whether `worker` can accept a request costing `request_tokens` under
    /// its effective (explicit or automatic PP prefill) token limit.
    pub fn has_worker_token_capacity(
        &self,
        worker: &dyn Worker,
        request_tokens: usize,
    ) -> bool {
        match self.effective_token_limit_for_worker(worker) {
            None => true,
            Some(limit) => worker
                .token_load()
                .checked_add(request_tokens)
                .is_some_and(|next| next <= limit),
        }
    }

    /// Given candidates as `(worker_url, current_load)` pairs in policy order,
    /// return the indices of the candidates that still have per-worker
    /// capacity.
    ///
    /// If *every* candidate is at its limit, an empty vector is returned so the
    /// caller can decide whether to wait or reject. When no limits are
    /// configured this returns all indices, preserving existing behavior.
    pub fn under_limit_indices(&self, candidates: &[(String, usize)]) -> Vec<usize> {
        if !self.is_enabled() {
            return (0..candidates.len()).collect();
        }
        candidates
            .iter()
            .enumerate()
            .filter(|(_, (url, load))| self.has_capacity(url, *load))
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Same as [`Self::under_limit_indices`] for the token dimension. Each
    /// candidate carries its current in-flight prompt-token count.
    pub fn under_token_limit_indices(
        &self,
        candidates: &[(String, usize)],
        request_tokens: usize,
    ) -> Vec<usize> {
        if !self.is_token_enabled() {
            return (0..candidates.len()).collect();
        }
        candidates
            .iter()
            .enumerate()
            .filter(|(_, (url, current))| self.has_token_capacity(url, *current, request_tokens))
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Worker-aware variant of [`Self::under_token_limit_indices`] that also
    /// applies the automatic PP prefill limit.
    pub fn under_token_limit_worker_indices(
        &self,
        candidates: &[Arc<dyn Worker>],
        request_tokens: usize,
    ) -> Vec<usize> {
        if !self.is_token_enabled() {
            return (0..candidates.len()).collect();
        }
        candidates
            .iter()
            .enumerate()
            .filter(|(_, worker)| self.has_worker_token_capacity(worker.as_ref(), request_tokens))
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Wait until at least one candidate worker is under its per-worker limits.
///
/// This is the routing-layer "queue": when every available worker is already
/// at its configured in-flight cap, poll their live counters (`load()` /
/// `token_load()`) until a slot frees up or `timeout` elapses.
///
/// `request_tokens` is the prompt-token cost of the request being admitted;
/// `None` (or no configured token limits) disables the token check.
///
/// Returns the subset of candidates that currently have capacity, in their
/// original order, so the caller can run load balancing over just those.
/// - [`WorkerCapacityError::NoWorkers`] if none are available (fail fast; the
///   wait would not help).
/// - [`WorkerCapacityError::Timeout`] if all stayed full until the deadline.
/// - [`WorkerCapacityError::RequestTooLarge`] if no available worker has a
///   token limit large enough for this request on its own.
///
/// When no per-worker limits are configured this is a cheap pass-through that
/// only filters by `is_available()`, preserving existing behavior.
pub async fn wait_for_capacity(
    limiter: &WorkerConcurrencyLimiter,
    candidates: &[Arc<dyn Worker>],
    request_tokens: Option<usize>,
    timeout: Duration,
) -> Result<Vec<Arc<dyn Worker>>, WorkerCapacityError> {
    let check_tokens = limiter.is_token_enabled() && request_tokens.is_some();

    // Fast path: feature disabled -> behave exactly like before.
    if !limiter.is_enabled() && !check_tokens {
        let available: Vec<Arc<dyn Worker>> = candidates
            .iter()
            .filter(|w| w.is_available())
            .cloned()
            .collect();
        return if available.is_empty() {
            Err(WorkerCapacityError::NoWorkers)
        } else {
            Ok(available)
        };
    }

    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let available: Vec<Arc<dyn Worker>> = candidates
            .iter()
            .filter(|w| w.is_available())
            .cloned()
            .collect();
        if available.is_empty() {
            return Err(WorkerCapacityError::NoWorkers);
        }

        if check_tokens {
            let request_tokens = request_tokens.unwrap_or(0);
            let any_worker_can_fit = available.iter().any(|worker| {
                limiter
                    .effective_token_limit_for_worker(worker.as_ref())
                    .is_none_or(|limit| request_tokens <= limit)
            });
            if !any_worker_can_fit {
                return Err(WorkerCapacityError::RequestTooLarge);
            }
        }

        let load_pairs: Vec<(String, usize)> = available
            .iter()
            .map(|w| (w.url().to_string(), w.load()))
            .collect();
        let mut keep = limiter.under_limit_indices(&load_pairs);

        if check_tokens {
            let token_keep = limiter.under_token_limit_worker_indices(
                &available,
                request_tokens.unwrap_or(0),
            );
            if limiter.is_enabled() {
                keep.retain(|idx| token_keep.contains(idx));
            } else {
                keep = token_keep;
            }
        }

        if !keep.is_empty() {
            return Ok(keep
                .into_iter()
                .map(|idx| available[idx].clone())
                .collect());
        }

        let now = tokio::time::Instant::now();
        if now >= deadline {
            return Err(WorkerCapacityError::Timeout);
        }
        let remaining = deadline - now;
        tokio::time::sleep(WORKER_WAIT_POLL_INTERVAL.min(remaining)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerTokenGuard};

    fn worker_with_extras(
        url: &str,
        worker_type: WorkerType,
        labels: &[(&str, &str)],
    ) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url).worker_type(worker_type);
        for (k, v) in labels {
            builder = builder.label(*k, *v);
        }
        Arc::new(builder.build())
    }

    fn prefill_worker(url: &str, pp_size: usize, max_tokens: Option<usize>) -> Arc<dyn Worker> {
        let pp = pp_size.to_string();
        let max = max_tokens.map(|v| v.to_string());
        let mut labels: Vec<(&str, &str)> = vec![("pp_size", pp.as_str())];
        if let Some(ref m) = max {
            labels.push(("max_total_num_tokens", m.as_str()));
        }
        worker_with_extras(
            url,
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            &labels,
        )
    }

    fn decode_worker(url: &str) -> Arc<dyn Worker> {
        worker_with_extras(url, WorkerType::Decode, &[])
    }

    fn token_limit_limiter(url: &str, limit: usize) -> WorkerConcurrencyLimiter {
        let mut token_limits = HashMap::new();
        token_limits.insert(url.to_string(), limit);
        WorkerConcurrencyLimiter::new_with_token_limits(HashMap::new(), token_limits)
    }

    #[test]
    fn zero_token_limit_is_treated_as_unlimited() {
        let url = "http://w-zero:30000";
        let limiter = token_limit_limiter(url, 0);
        let worker = prefill_worker(url, 1, None);
        assert!(!limiter.is_token_enabled());
        assert_eq!(limiter.effective_token_limit_for_worker(worker.as_ref()), None);
        assert!(limiter.has_worker_token_capacity(worker.as_ref(), usize::MAX / 2));
    }

    #[test]
    fn explicit_token_limit_checks_budget_and_reserves_atomically() {
        let url = "http://w-explicit:30000";
        let limiter = token_limit_limiter(url, 100);
        let worker = prefill_worker(url, 1, None);

        assert_eq!(
            limiter.effective_token_limit_for_worker(worker.as_ref()),
            Some(100)
        );
        assert!(limiter.has_worker_token_capacity(worker.as_ref(), 100));
        assert!(!limiter.has_worker_token_capacity(worker.as_ref(), 101));

        let g1 = WorkerTokenGuard::try_reserve(worker.clone(), 60, 100).expect("60 fits");
        assert_eq!(worker.token_load(), 60);
        // 60 + 50 > 100, atomic reserve must reject.
        assert!(WorkerTokenGuard::try_reserve(worker.clone(), 50, 100).is_none());
        let g2 = WorkerTokenGuard::try_reserve(worker.clone(), 40, 100).expect("40 fits");
        assert_eq!(worker.token_load(), 100);
        assert!(WorkerTokenGuard::try_reserve(worker.clone(), 1, 100).is_none());

        drop(g1);
        assert_eq!(worker.token_load(), 40);
        drop(g2);
        assert_eq!(worker.token_load(), 0);
    }

    #[test]
    fn explicit_limit_takes_precedence_over_pp_auto_limit() {
        let url = "http://w-both:30000";
        let limiter = token_limit_limiter(url, 500).with_pp_prefill_token_limit(true);
        let worker = prefill_worker(url, 16, Some(1024));
        assert_eq!(
            limiter.effective_token_limit_for_worker(worker.as_ref()),
            Some(500)
        );
    }

    #[test]
    fn pp_auto_limit_requires_flag_pp_gt_1_and_capacity_label() {
        let url = "http://pp16:30001";

        // Flag disabled: no limit even for PP=16 with capacity label.
        let off = WorkerConcurrencyLimiter::new(HashMap::new());
        let pp16 = prefill_worker(url, 16, Some(1024));
        assert_eq!(off.effective_token_limit_for_worker(pp16.as_ref()), None);

        let on = WorkerConcurrencyLimiter::new(HashMap::new()).with_pp_prefill_token_limit(true);
        assert_eq!(on.effective_token_limit_for_worker(pp16.as_ref()), Some(1024));
        assert!(on.has_worker_token_capacity(pp16.as_ref(), 1024));
        assert!(!on.has_worker_token_capacity(pp16.as_ref(), 1025));

        // PP=1 is not limited.
        let pp1 = prefill_worker("http://pp1:30001", 1, Some(1024));
        assert_eq!(on.effective_token_limit_for_worker(pp1.as_ref()), None);

        // Non-prefill worker is not limited by the auto PP limit.
        let decode = decode_worker("http://decode:30002");
        assert_eq!(on.effective_token_limit_for_worker(decode.as_ref()), None);

        // Missing or zero max_total_num_tokens label disables the limit.
        let no_cap = prefill_worker("http://no-cap:30001", 16, None);
        assert_eq!(on.effective_token_limit_for_worker(no_cap.as_ref()), None);
        let zero_cap = prefill_worker("http://zero-cap:30001", 16, Some(0));
        assert_eq!(on.effective_token_limit_for_worker(zero_cap.as_ref()), None);
    }

    #[tokio::test]
    async fn wait_for_capacity_rejects_oversized_prompt_even_when_idle() {
        let url = "http://w-oversize:30000";
        let limiter = token_limit_limiter(url, 100);
        let worker = prefill_worker(url, 1, None);
        let candidates = vec![worker];

        let err = wait_for_capacity(&limiter, &candidates, Some(101), Duration::from_millis(50))
            .await
            .expect_err("prompt larger than limit must fail fast");
        assert_eq!(err, WorkerCapacityError::RequestTooLarge);
    }

    #[tokio::test]
    async fn wait_for_capacity_waits_for_in_flight_tokens_to_release() {
        let url = "http://w-wait:30000";
        let limiter = token_limit_limiter(url, 100);
        let worker = prefill_worker(url, 1, None);
        worker.add_tokens(80);
        let candidates = vec![worker.clone()];

        let releaser = worker.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            releaser.sub_tokens(80);
        });

        let got = wait_for_capacity(&limiter, &candidates, Some(30), Duration::from_millis(500))
            .await
            .expect("should acquire once tokens are released");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].url(), url);
    }

    #[tokio::test]
    async fn wait_for_capacity_times_out_when_worker_stays_full() {
        let url = "http://w-full:30000";
        let limiter = token_limit_limiter(url, 100);
        let worker = prefill_worker(url, 1, None);
        worker.add_tokens(100);
        let candidates = vec![worker];

        let err = wait_for_capacity(&limiter, &candidates, Some(1), Duration::from_millis(40))
            .await
            .expect_err("full worker must time out");
        assert_eq!(err, WorkerCapacityError::Timeout);
    }

    #[tokio::test]
    async fn wait_for_capacity_applies_auto_pp_limit_to_prefill() {
        let url = "http://pp16-auto:30001";
        let limiter = WorkerConcurrencyLimiter::new(HashMap::new()).with_pp_prefill_token_limit(true);
        let pp16 = prefill_worker(url, 16, Some(1000));
        let candidates = vec![pp16.clone()];

        // Request alone exceeds the auto limit derived from labels.
        let err = wait_for_capacity(&limiter, &candidates, Some(1001), Duration::from_millis(40))
            .await
            .expect_err("oversized prompt must be rejected");
        assert_eq!(err, WorkerCapacityError::RequestTooLarge);

        // 600 in flight + 500 request > 1000 -> wait, then succeed after release.
        pp16.add_tokens(600);
        let releaser = pp16.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            releaser.sub_tokens(600);
        });
        let got = wait_for_capacity(&limiter, &candidates, Some(500), Duration::from_millis(500))
            .await
            .expect("should acquire after auto-limited worker frees tokens");
        assert_eq!(got.len(), 1);
    }
}
