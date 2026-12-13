//! A decode target over any [`CausalLm`] (Qwen3 on the CPU or on Metal, Inkling through its trait): one served step a
//! token. These backends have no verified rows pass: built with [`LmTarget::new`] the target takes one row
//! (`max_rows` 1), and the engine decodes plainly there whatever the policy, so every model gets the engine and none
//! a speculative pass it cannot verify. [`LmTarget::rows_by_steps`] makes a rows pass of `t` one-row steps, bit for
//! bit the plain loop by construction and `t` times its cost: what the host tests drive the engine's gate with.

use std::time::Instant;

use candle_core::{Result, Tensor};

use super::{check_gate, first_max, Exactness, Target};
use crate::lm::CausalLm;

/// A [`CausalLm`] and its cache as a decode target.
pub struct LmTarget<'a, M: CausalLm> {
    model: &'a M,
    cache: &'a mut M::Cache,
    /// Positions the cache holds.
    held: usize,
    start: (M::Mark, usize),
    max_rows: usize,
    stop: Vec<u32>,
    t0: Instant,
}

/// The first maximum of a logits tensor of one row.
fn pick(logits: &Tensor) -> Result<u32> {
    Ok(first_max(&logits.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?))
}

impl<'a, M: CausalLm> LmTarget<'a, M> {
    /// `cache` holds `held` positions; one row a pass.
    pub fn new(model: &'a M, cache: &'a mut M::Cache, held: usize, stop: &[u32]) -> Self {
        let start = (model.mark(cache), held);
        LmTarget { model, cache, held, start, max_rows: 1, stop: stop.to_vec(), t0: Instant::now() }
    }

    /// A rows pass of up to `max_rows` rows, made of one-row steps then cut back to the rows committed.
    pub fn rows_by_steps(mut self, max_rows: usize) -> Self {
        self.max_rows = max_rows.max(1);
        self
    }

    /// The steps of [`Target::rows`], then the cut to the rows the gate commits. On error the cache may hold steps
    /// past the pass's start: the caller goes back ([`Self::or_back_to`]).
    fn rows_steps(&mut self, rows: &[u32], gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<()>)> {
        let mut marks = vec![self.mark()];
        let mut picks = Vec::with_capacity(rows.len());
        for &r in rows {
            picks.push(self.step(r, false)?.0);
            marks.push(self.mark());
        }
        let (a, c) = gate(&picks);
        check_gate(a, c, rows.len())?;
        let m = marks.swap_remove(c);
        self.rollback(&m)?;
        Ok((picks, a, None))
    }

    /// The steps of [`Target::rows_logits`], then the cut, as [`Self::rows_steps`].
    fn rows_logits_steps(&mut self, rows: &[u32], judge: super::Judge) -> Result<(usize, Option<()>)> {
        let mut marks = vec![self.mark()];
        let mut logits = Vec::with_capacity(rows.len());
        for &r in rows {
            logits.push(self.step_logits(r, false)?.0);
            marks.push(self.mark());
        }
        let (a, c) = judge(&mut |i: usize| Ok(logits[i].clone()))?;
        check_gate(a, c, rows.len())?;
        let m = marks.swap_remove(c);
        self.rollback(&m)?;
        Ok((a, None))
    }

    /// `r`, and on error the cache back at `start`, the pass's first mark: a failed pass leaves no step behind
    /// (audit 2026-12-13 A2).
    fn or_back_to<R>(&mut self, start: &(M::Mark, usize), r: Result<R>) -> Result<R> {
        match r {
            Ok(v) => Ok(v),
            Err(e) => match self.rollback(start) {
                Ok(()) => Err(e),
                Err(b) => Err(candle_core::Error::msg(format!("{e}; and the rollback to the pass's start failed: {b}"))),
            },
        }
    }
}

impl<M: CausalLm> Target for LmTarget<'_, M> {
    type Taps = ();
    type Mark = (M::Mark, usize);

    fn feed(&mut self, prompt: &[u32], _taps: bool) -> Result<(u32, Vec<()>)> {
        if prompt.is_empty() {
            candle_core::bail!("decode: an empty prompt");
        }
        let logits = if self.held == 0 {
            self.model.prefill(prompt, self.cache)?
        } else {
            let mut l = None;
            for (i, &id) in prompt.iter().enumerate() {
                l = Some(self.model.step(id, self.held + i, self.cache)?);
            }
            l.expect("a token")
        };
        self.held += prompt.len();
        Ok((pick(&logits)?, vec![]))
    }

    fn step(&mut self, id: u32, _taps: bool) -> Result<(u32, Option<()>)> {
        let l = self.model.step(id, self.held, self.cache)?;
        self.held += 1;
        Ok((pick(&l)?, None))
    }

    fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn exactness(&self) -> Exactness {
        Exactness::BitIdentical
    }

    fn rows(&mut self, rows: &[u32], _taps: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<()>)> {
        if rows.len() > self.max_rows {
            candle_core::bail!("decode: {} rows, this target takes {}", rows.len(), self.max_rows);
        }
        let start = self.mark();
        let r = self.rows_steps(rows, gate);
        self.or_back_to(&start, r)
    }

    fn hands_logits(&self) -> bool {
        true
    }

    fn step_logits(&mut self, id: u32, _taps: bool) -> Result<(Vec<f32>, Option<()>)> {
        let l = self.model.step(id, self.held, self.cache)?;
        self.held += 1;
        Ok((super::pick::host_row(&l.flatten_all()?, 0)?, None))
    }

    fn rows_logits(&mut self, rows: &[u32], _taps: bool, judge: super::Judge) -> Result<(usize, Option<()>)> {
        if rows.len() > self.max_rows {
            candle_core::bail!("decode: {} rows, this target takes {}", rows.len(), self.max_rows);
        }
        let start = self.mark();
        let r = self.rows_logits_steps(rows, judge);
        self.or_back_to(&start, r)
    }

    fn mark(&self) -> (M::Mark, usize) {
        (self.model.mark(self.cache), self.held)
    }

    fn rollback(&mut self, m: &(M::Mark, usize)) -> Result<()> {
        self.model.rollback(self.cache, &m.0)?;
        self.held = m.1;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        let m = self.start.clone();
        self.rollback(&m)
    }

    fn stop_tokens(&self) -> &[u32] {
        &self.stop
    }

    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::copy::{CopyConfig, CopySource};
    use crate::decode::{generate, AutoK, NoDraft, Policy, Sources};
    use crate::model::tests_support::tiny_model_kernel;

    /// A prompt that repeats a phrase, so the matcher proposes copies; with 30 tokens after it, inside the tiny
    /// model's 64 positions.
    fn prompt() -> Vec<u32> {
        let phrase = [5u32, 9, 2, 7, 11, 3, 8];
        let mut p = vec![1u32];
        for _ in 0..4 {
            p.extend_from_slice(&phrase);
        }
        p.extend_from_slice(&phrase[..3]);
        p
    }

    fn run(rows: usize, policy: Policy, max_new: usize, stop: &[u32]) -> crate::decode::GenOut {
        let m = tiny_model_kernel();
        let mut cache = CausalLm::new_cache(&m);
        let mut t = LmTarget::new(&m, &mut cache, 0, stop).rows_by_steps(rows);
        let mut src = CopySource::new(CopyConfig::default(), 0);
        match policy {
            Policy::Plain => generate(&mut t, &mut NoDraft, &prompt(), max_new, policy),
            _ => generate(&mut t, &mut src, &prompt(), max_new, policy),
        }
        .unwrap()
    }

    /// The engine on the tiny Qwen3 with the copy source, fixed k and auto, through rows passes made of steps: the
    /// tokens of plain decoding, and copies verified (so the gate ran). With one row (the eager backends), every
    /// policy is plain decoding.
    #[test]
    fn the_copy_source_on_the_tiny_qwen_emits_the_plain_tokens() {
        let copy = Sources { copy: Some(CopyConfig { follow: true, ..CopyConfig::default() }), head: false, gate: None };
        for max_new in [1usize, 2, 9, 30] {
            let plain = run(1, Policy::Plain, max_new, &[]);
            assert_eq!(plain.tokens.len(), max_new);
            let mut drafted = 0;
            for k in [1usize, 3, 7] {
                let g = run(8, Policy::Fixed(k), max_new, &[]);
                assert_eq!(g.tokens, plain.tokens, "fixed k {k}, {max_new} tokens");
                drafted += g.drafted;
            }
            let g = run(8, Policy::Auto(AutoK::TUNED, copy), max_new, &[]);
            assert_eq!(g.tokens, plain.tokens, "auto, {max_new} tokens");
            for policy in [Policy::Fixed(3), Policy::Auto(AutoK::TUNED, copy)] {
                let g = run(1, policy, max_new, &[]);
                assert_eq!((g.tokens.clone(), g.drafted), (plain.tokens.clone(), 0), "one row: plain decoding");
            }
            if max_new == 30 {
                assert!(drafted > 0, "no copy verified on a prompt that repeats");
            }
            // A stop token inside the run ends both at the same place.
            if let Some(&s) = plain.tokens.get(max_new / 2) {
                let want = run(1, Policy::Plain, max_new, &[s]).tokens;
                assert_eq!(run(8, Policy::Fixed(3), max_new, &[s]).tokens, want, "stop {s}");
            }
        }
    }

    /// A rows pass that fails after its steps (a gate out of range, a judge that errors) leaves the cache where the
    /// pass started: the next step gives the logits of a cache that never saw the rows. Its mutant: `or_back_to`
    /// that returns the error without the rollback.
    #[test]
    fn a_failed_rows_pass_leaves_the_cache_at_its_start() {
        let m = tiny_model_kernel();
        let p = prompt();
        let mut cache = CausalLm::new_cache(&m);
        let mut t = LmTarget::new(&m, &mut cache, 0, &[]).rows_by_steps(8);
        let (first, _) = t.feed(&p, false).unwrap();
        let (held, base) = (t.held, t.mark());
        let want = t.step_logits(first, false).unwrap().0;
        t.rollback(&base).unwrap();
        assert!(t.rows(&[first, 3, 4], false, &|_| (3, 9)).is_err(), "a gate past the rows is refused");
        assert_eq!(t.held, held, "rows: the cache back at the pass's start");
        assert_eq!(t.step_logits(first, false).unwrap().0, want, "rows: the next step as if no pass had run");
        t.rollback(&base).unwrap();
        let mut judge = |_: crate::decode::RowLogits| -> Result<(usize, usize)> { candle_core::bail!("a NaN row") };
        assert!(t.rows_logits(&[first, 3, 4], false, &mut judge).is_err());
        assert_eq!(t.held, held, "rows_logits: the cache back at the pass's start");
        assert_eq!(t.step_logits(first, false).unwrap().0, want, "rows_logits: the next step as if no pass had run");
    }
}
