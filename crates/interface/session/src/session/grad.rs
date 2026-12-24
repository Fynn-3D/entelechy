//! Reverse-mode automatic differentiation (single-frame and checkpointed
//! multi-frame BPTT) on a live [`Session`].

#[cfg(feature = "documents")]
use std::sync::Arc;

use entelechy_graph::adjoint::{
    BpttConfig, GradSeed, GradTarget, GraphAdjointError, GraphGradients, differentiate_trajectory,
};
use entelechy_kernel::Context;

#[cfg(feature = "documents")]
use super::Backing;
use super::Session;

impl Session {
    /// Differentiates a seeded node output back to `targets` across the active
    /// single-frame subgraph without mutating committed `<~` state.
    ///
    /// Synthesized VJP Kernels and fan-out adders are cached on the session
    /// per `(KernelId, Generation, AdjointTarget)` so repeated `grad` calls
    /// reuse prepared GPU/JIT pipelines and automatically recompile after a
    /// Kernel hot-reload.
    ///
    /// Call [`Session::release_gradients`] once any returned Field handles in
    /// [`GraphGradients::fields`] have been consumed.
    pub fn grad(
        &mut self,
        context: &Context,
        seed: GradSeed,
        targets: &[GradTarget],
    ) -> Result<GraphGradients, GraphAdjointError> {
        self.grad_trajectory(context, seed, targets, BpttConfig::default())
    }

    /// Differentiates a seeded node output across `config.steps` time steps
    /// with $O(\sqrt{T})$ state checkpointing across `<~` feedback cycles,
    /// without mutating committed `<~` state.
    ///
    /// Call [`Session::release_gradients`] once any returned Field handles in
    /// [`GraphGradients::fields`] have been consumed.
    pub fn grad_trajectory(
        &mut self,
        context: &Context,
        seed: GradSeed,
        targets: &[GradTarget],
        config: BpttConfig,
    ) -> Result<GraphGradients, GraphAdjointError> {
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            let store = Arc::clone(docs.scene.store());
            docs.inputs
                .select_frames(store.as_ref(), self.runtime.host_mut(), context.time);
        }
        self.hold_progress();
        let graph = self
            .world
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(|| GraphAdjointError::Invalid("no scene is loaded".to_owned()))?;
        differentiate_trajectory(
            &mut self.world.evaluator,
            &graph,
            &mut self.runtime,
            &mut self.adjoint_cache,
            self.world.backing.handles(),
            context,
            self.world.backing.params(),
            seed,
            targets,
            config,
        )
    }

    /// Releases every Field handle owned by `gradients` back to the Host.
    pub fn release_gradients(&mut self, gradients: &mut GraphGradients) {
        gradients.release_all(&mut self.runtime);
    }
}
