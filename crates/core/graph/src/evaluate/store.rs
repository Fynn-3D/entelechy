//! Output caching, word-level fixed-point comparison, and exponential backoff
//! (`Rest`) for device-resident state and small outputs.

use super::*;

/// When a node that runs for its state alone, or whose outputs are small
/// ([`SMALL_COMPARED`]), has its Fields on a device compared with its
/// last: comparing waits for the device, so each time they are found
/// changed, or found unchanged while sparing nothing
/// ([`Evaluator::weigh_alike`]), the next comparison waits twice as many
/// such runs, up to 2^[`REST_WAIT_MOST`]. State that settles is found at
/// rest at once; state that keeps changing waits for the device seldom.
#[derive(Debug, Default)]
pub(super) struct Rest {
    since: u32,
    changed: u32,
}

/// The most doublings of a [`Rest`]'s wait: a node compared at least
/// once in 1024 of its runs.
const REST_WAIT_MOST: u32 = 10;

/// The most bytes of a node's outputs compared on the device when fresh
/// inputs moved it: a choice or a count others are made from, which costs
/// one short wait to find unchanged and spares all that reads it.
const SMALL_COMPARED: usize = 4096;

impl Rest {
    /// Counts a run for state alone; whether this one is compared.
    pub(super) fn due(&mut self) -> bool {
        self.since += 1;
        self.since >= 1 << self.changed.min(REST_WAIT_MOST)
    }

    /// A comparison found the Fields changed.
    pub(super) fn found_changed(&mut self) {
        self.changed += 1;
        self.since = 0;
    }
}

/// Storage size in bytes of a known Field, or `None` when unknown.
pub(super) fn field_bytes(host: &entelechy_kernel::Host, handle: Handle) -> Option<u64> {
    match (host.domain(handle), host.schema(handle)) {
        (Ok(domain), Ok(schema)) => Some(schema.storage_words(domain.count()) as u64 * 4),
        _ => None,
    }
}

/// The bytes `outputs` hold; a handle the Host does not know counts as
/// past any bound.
pub(super) fn outputs_bytes(runtime: &Runtime, outputs: &[Handle]) -> usize {
    let host = runtime.host();
    outputs.iter().fold(0usize, |sum, &handle| {
        field_bytes(host, handle).map_or(usize::MAX, |bytes| sum.saturating_add(bytes as usize))
    })
}

/// Whether two runs' outputs hold the same Fields word for word. Fields
/// in Host memory are compared there, one made from the other on the
/// pages it changed alone (`Host::same`); Fields held on a
/// device alone are compared on it only `on_device`, when the node ran
/// for nothing but the state it reads, or its outputs are no larger than
/// [`SMALL_COMPARED`], and its [`Rest`] is due: a node with larger
/// outputs that runs for fresh inputs waits for no device.
pub(super) fn same_words(
    runtime: &Runtime,
    previous: &[Handle],
    fresh: &[Handle],
    on_device: bool,
) -> bool {
    let host = runtime.host();
    previous.len() == fresh.len()
        && previous.iter().zip(fresh).all(|(old, new)| {
            old == new
                || match host.same(*old, *new) {
                    Some(same) => same,
                    None => on_device && runtime.same_words(*old, *new),
                }
        })
}

impl Evaluator {
    /// Caches a node's fresh outputs and lets go of the ones they replace,
    /// unless they are committed state. Fresh outputs equal word for word
    /// to the ones they replace give way to those, which keep their epoch:
    /// what reads them is not run again.
    pub(super) fn store(
        &mut self,
        id: &NodeId,
        key: CacheKey,
        outputs: Vec<Handle>,
        output_names: Arc<Vec<String>>,
        worth_device_compare: bool,
        runtime: &mut Runtime,
    ) {
        let by_state = self
            .ledger
            .entry(id)
            .is_some_and(|previous| key.moved_by_state_alone(&previous.key));
        // Small outputs are compared on the device whatever moved the
        // node, provided at least one downstream reader could actually be
        // skipped and is costly enough to justify a device sync. Host-RAM
        // comparisons remain unconditional and free.
        let small_output = outputs_bytes(runtime, &outputs) <= SMALL_COMPARED;
        let compared = by_state || (small_output && worth_device_compare);
        let on_device = compared && self.rest.entry(id.clone()).or_default().due();
        if !by_state && !small_output {
            self.rest.remove(id);
        }
        // Equal to what this frame of the remembered run left: those
        // outputs, and their epoch, so what reads them finds its key.
        if let Some((kept, epoch)) = self.recalled_alike(id, &output_names, &outputs, runtime) {
            for output in &outputs {
                if !kept.contains(output)
                    && !self.ledger.is_cached(*output)
                    && !self.is_kept(*output)
                {
                    release(runtime, *output);
                }
            }
            let fresh = Cached {
                key,
                outputs: kept,
                output_names,
                epoch,
            };
            if let Some(previous) = self.ledger.cache_put(id, fresh) {
                for output in previous.outputs {
                    if !self.ledger.is_cached(output) && !self.is_kept(output) {
                        release(runtime, output);
                    }
                }
            }
            return;
        }
        if let Some(previous) = self.ledger.entry(id)
            && previous.output_names == output_names
            && same_words(runtime, &previous.outputs, &outputs, on_device)
        {
            if on_device && !by_state {
                self.alike.push(id.clone());
            } else {
                self.rest.remove(id);
            }
            let kept = previous.outputs.clone();
            let epoch = previous.epoch;
            // If the node moved from device to Host with identical words, attach
            // the Host copy onto the kept handle so subsequent frames compare in
            // Host memory without touching the device again.
            for (&old, &new) in kept.iter().zip(&outputs) {
                if runtime.host().data(old).is_err()
                    && !runtime.host().is_block_compressed(old)
                    && let Ok(data) = runtime.host().data(new)
                    && data.blocks().is_none()
                {
                    let words = data.storage().to_vec();
                    let _ = runtime.host_mut().materialize(old, words);
                }
            }
            for output in &outputs {
                if !kept.contains(output)
                    && !self.ledger.is_cached(*output)
                    && !self.is_kept(*output)
                {
                    release(runtime, *output);
                }
            }
            self.ledger.cache_put(
                id,
                Cached {
                    key,
                    outputs: kept,
                    output_names,
                    epoch,
                },
            );
            return;
        }
        if on_device && let Some(rest) = self.rest.get_mut(id) {
            rest.found_changed();
        }
        self.epoch += 1;
        let fresh = Cached {
            key,
            outputs,
            output_names,
            epoch: self.epoch,
        };
        if let Some(previous) = self.ledger.cache_put(id, fresh) {
            for output in previous.outputs {
                if !self.is_kept(output) {
                    release(runtime, output);
                }
            }
        }
    }

    /// Weighs each small node found unchanged this evaluation: it spared
    /// what reads it only if a reader did not run. Where every `<-` reader
    /// ran all the same, for what else it reads, the comparison waited for the
    /// device for nothing and rests as one that found a change does
    /// ([`Rest`]). A node read as state (`<~`) is checked on the next
    /// evaluation too: if every `<~` reader still ran anyway, it rests rather
    /// than stalling the device every frame, while state that settles keeps
    /// comparing immediately.
    pub(super) fn weigh_alike(&mut self, layout: &Layout, ran: &[bool]) {
        if self.alike.is_empty() && self.alike_state.is_empty() {
            return;
        }
        // A reader ran when its group did, asked by the group's place: a
        // reader fused into another node has no run of its own, and its
        // group is that node's. Only the readers of what was found alike
        // are asked of, however many nodes the frame ran.
        let ran = |reader: &NodeId| {
            layout
                .runs_at
                .get(reader)
                .or_else(|| layout.fused_at.get(reader))
                .is_some_and(|at| ran[*at])
        };
        for id in std::mem::take(&mut self.alike_state) {
            let state_readers = layout.state_readers.get(&id).map_or(&[][..], Vec::as_slice);
            if !state_readers.is_empty() && state_readers.iter().all(ran) {
                let rest = self.rest.entry(id).or_default();
                if rest.since > 0 {
                    rest.found_changed();
                }
            } else {
                self.rest.remove(&id);
            }
        }
        for id in std::mem::take(&mut self.alike) {
            let readers = layout.graph_readers.get(&id).map_or(&[][..], Vec::as_slice);
            let state_readers = layout.state_readers.get(&id).map_or(&[][..], Vec::as_slice);
            let is_output = layout.graph_outputs.contains(&id);
            if !is_output && readers.iter().all(ran) {
                if state_readers.is_empty() {
                    if !readers.is_empty() {
                        self.rest.entry(id).or_default().found_changed();
                    } else {
                        self.rest.remove(&id);
                    }
                } else {
                    self.alike_state.push(id);
                }
            } else {
                self.rest.remove(&id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_that_keeps_changing_is_compared_seldom() {
        // Compared at once; then each change found doubles the runs before
        // the next comparison, up to the most.
        let mut rest = Rest::default();
        let mut compared = Vec::new();
        for run in 1..=2100 {
            if rest.due() {
                compared.push(run);
                rest.found_changed();
            }
        }
        assert_eq!(compared, [1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047]);
    }
}
