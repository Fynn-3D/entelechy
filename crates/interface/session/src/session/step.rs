//! Multi-tick headless causal state stepping (`Session::step_state`).

use std::collections::BTreeSet;

use entelechy_graph::EvaluateError;
use entelechy_kernel::{Context, Handle};

use super::{Backing, Session, no_scene};

impl Session {
    /// Reads the first scalar number of element 0 of `handle` as `f64`.
    fn first_scalar(&mut self, handle: Handle, label: &str) -> Result<f64, String> {
        let data = self.field(handle).map_err(|e| format!("`{label}`: {e}"))?;
        if data.domain().count() == 0 {
            return Err(format!("`{label}` has 0 elements"));
        }
        let schema = data.schema();
        let per = schema.value_words().max(1);
        let words = data.values();
        let numbers = entelechy_kernel::Number::of_element(schema, &words[..per]);
        let Some(first) = numbers.first().copied() else {
            return Err(format!("`{label}` holds no scalar number"));
        };
        Ok(match first {
            entelechy_kernel::Number::Float(v) => f64::from(v),
            entelechy_kernel::Number::Double(v) => v,
            entelechy_kernel::Number::Int(v) => f64::from(v),
            entelechy_kernel::Number::Long(v) => v as f64,
            entelechy_kernel::Number::Bool(v) => f64::from(u8::from(v)),
        })
    }

    /// Steps causal `<~` state forward up to `steps` ticks separated by `dt`
    /// seconds without evaluating unasked viewport or audio outputs, stopping
    /// early when `until` becomes non-zero or non-finite, or once a clockless
    /// scene settles to a fixed point.
    #[allow(clippy::too_many_arguments)]
    pub fn step_state(
        &mut self,
        base_context: &Context,
        time_given: bool,
        steps: u64,
        dt: f64,
        nodes: &[entelechy_graph::NodeId],
        until: Option<&str>,
    ) -> Result<StepOutcome, StepError> {
        const MAX_STEPS: u64 = 100_000;
        if steps == 0 || steps > MAX_STEPS {
            return Err(StepError::Message(format!(
                "`steps` must be between 1 and {MAX_STEPS}, got {steps}"
            )));
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(StepError::Message(format!(
                "`dt` must be a non-negative finite number of seconds, got {dt}"
            )));
        }
        self.confirm().map_err(|error| StepError::Evaluate {
            step: 0,
            context: Box::new(self.last_context),
            error: Box::new(error),
        })?;
        self.one_frame_in_flight();

        let until_target = match until {
            Some(target) => Some((
                target,
                self.resolve_port(target).map_err(StepError::Message)?,
            )),
            None => None,
        };
        let mut requested_producers = Vec::with_capacity(nodes.len());
        for node in nodes {
            let (producer, _) = self
                .resolve_port(node.0.as_str())
                .map_err(StepError::Message)?;
            requested_producers.push(producer);
        }

        let mut temporary_pins = Vec::new();
        for candidate in requested_producers
            .iter()
            .chain(until_target.as_ref().map(|(_, (n, _))| n))
        {
            if !self.pins.contains(candidate) && !temporary_pins.contains(candidate) {
                temporary_pins.push(candidate.clone());
                self.pins.push(candidate.clone());
                self.repin_at = None;
            }
        }
        if self.is_audio_offloaded() {
            self.repin_at = None;
        }
        self.repin();

        let result = (|| -> Result<StepOutcome, StepError> {
            let mut demand: BTreeSet<entelechy_graph::NodeId> =
                requested_producers.into_iter().collect();
            if let Some((_, (ref node, _))) = until_target {
                demand.insert(node.clone());
            }
            demand.extend(self.fed_sources());
            demand.extend(self.written_sources());

            let start_time = if time_given {
                base_context.time
            } else if self.has_evaluated {
                self.last_context.time + dt
            } else {
                0.0
            };
            let clock_moves = dt != 0.0 && self.reads_clock_for(Some(&demand));
            let began = entelechy_kernel::clock::now();
            let mut active = 0u64;
            let mut last_report: Option<entelechy_graph::StateStep> = None;
            let mut final_time = start_time;
            let mut stopped = StepStop::Steps;
            let mut until_value = None;
            let mut ran_steps = 0u64;

            let mut held_input = entelechy_abi::InputState::default();
            held_input.pointer = base_context.input.pointer;
            held_input.sticks = base_context.input.sticks;
            held_input.pads = base_context.input.pads;
            for button in 0..entelechy_abi::BUTTONS {
                if base_context.input.button(button) {
                    held_input.set_button(button, true);
                }
            }
            for code in 0..256 {
                if base_context.input.key(code) {
                    held_input.set_key(code, true);
                }
            }

            for index in 0..steps {
                let mut step_context = *base_context;
                step_context.time = start_time + (index as f64) * dt;
                if index > 0 {
                    step_context.input = held_input;
                }
                self.before_tick(step_context.time, false);
                let graph = self.world.backing.shared_graph().cloned().ok_or_else(|| {
                    StepError::Evaluate {
                        step: index + 1,
                        context: Box::new(step_context),
                        error: Box::new(no_scene()),
                    }
                })?;
                let step = match self.world.evaluator.evaluate_state(
                    &graph,
                    &mut self.runtime,
                    self.world.backing.handles(),
                    &step_context,
                    self.world.backing.params(),
                    &demand,
                ) {
                    Ok(step) => step,
                    Err(error) => {
                        self.tally();
                        let error = self.with_refusal(error);
                        self.failing = Some(self.told(&error));
                        return Err(StepError::Evaluate {
                            step: index + 1,
                            context: Box::new(step_context),
                            error: Box::new(error),
                        });
                    }
                };
                self.last_context = step_context;
                self.after_tick_committed();
                final_time = step_context.time;
                ran_steps = index + 1;
                if !step.committed.is_empty() {
                    active += 1;
                }
                #[cfg(feature = "documents")]
                self.write_confirmed();
                self.write_bundled_confirmed();
                #[cfg(feature = "documents")]
                self.follow_rows();

                if let Some((label, (ref u_node, ref u_port))) = until_target {
                    let handle = self.world.evaluator.cached(u_node, u_port).ok_or_else(|| {
                        StepError::Message(format!(
                            "`{label}` produced no value on step {}",
                            index + 1
                        ))
                    })?;
                    let value = self
                        .first_scalar(handle, label)
                        .map_err(StepError::Message)?;
                    until_value = Some(value);
                    if !value.is_finite() {
                        stopped = StepStop::NonFinite;
                        last_report = Some(step);
                        break;
                    }
                    if value != 0.0 {
                        stopped = StepStop::Until;
                        last_report = Some(step);
                        break;
                    }
                }

                let settled_now = index > 0
                    && !clock_moves
                    && step.executed.is_empty()
                    && step.committed.is_empty()
                    && step.pending.is_empty()
                    && !self.has_running()
                    && !match &self.world.backing {
                        #[cfg(feature = "documents")]
                        Backing::Documents(docs) => docs.resized,
                        Backing::Bundled(_) => false,
                    };
                last_report = Some(step);
                if settled_now {
                    stopped = StepStop::Settled;
                    break;
                }
            }

            Ok(StepOutcome {
                steps: ran_steps,
                active,
                time: final_time,
                elapsed: entelechy_kernel::clock::since(began),
                stopped,
                until_value,
                last: last_report.expect("steps >= 1"),
            })
        })();

        for pin in &temporary_pins {
            self.unpin(pin);
        }
        result
    }
}

/// Why a [`Session::step_state`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStop {
    /// Ran all requested `steps`.
    Steps,
    /// The `until` target's first scalar became non-zero.
    Until,
    /// The `until` target's first scalar became `NaN` or infinite.
    NonFinite,
    /// Reached a fixed point where no state, async run, or clock-reading
    /// node can change further.
    Settled,
}

impl StepStop {
    /// Wire name returned by a multi-step `evaluate`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Steps => "steps",
            Self::Until => "until",
            Self::NonFinite => "nonfinite",
            Self::Settled => "settled",
        }
    }
}

/// Outcome of stepping causal state across many ticks ([`Session::step_state`]).
#[derive(Clone, Debug)]
pub struct StepOutcome {
    /// How many ticks ran.
    pub steps: u64,
    /// How many ticks advanced at least one `<~` state port.
    pub active: u64,
    /// Causal time of the final tick that ran, in seconds.
    pub time: f64,
    /// Wall-clock duration spent stepping.
    pub elapsed: std::time::Duration,
    /// Why stepping stopped.
    pub stopped: StepStop,
    /// Value of `until`'s first scalar on the stopping tick, when `until`
    /// was given.
    pub until_value: Option<f64>,
    /// Summary of the final tick that ran.
    pub last: entelechy_graph::StateStep,
}

/// Why a [`Session::step_state`] could not complete.
#[derive(Debug)]
pub enum StepError {
    /// Invalid target, step count, or probe read failure.
    Message(String),
    /// Graph evaluation failed on `step` (1-based) under `context`.
    Evaluate {
        /// 1-based tick index that faulted.
        step: u64,
        /// Context of the faulting tick.
        context: Box<Context>,
        /// Underlying evaluation error.
        error: Box<EvaluateError>,
    },
}
