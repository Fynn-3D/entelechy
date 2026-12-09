//! Single-frame reverse-mode automatic differentiation on a live [`Session`].

#[cfg(feature = "documents")]
use std::sync::Arc;

use entelechy_graph::adjoint::{
    GradSeed, GradTarget, GraphAdjointError, GraphGradients, differentiate_graph,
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
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.backing {
            let store = Arc::clone(docs.scene.store());
            docs.inputs
                .select_frames(store.as_ref(), self.runtime.host_mut(), context.time);
        }
        self.hold_progress();
        let graph = self
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(|| GraphAdjointError::Invalid("no scene is loaded".to_owned()))?;
        differentiate_graph(
            &mut self.evaluator,
            &graph,
            &mut self.runtime,
            &mut self.adjoint_cache,
            self.backing.handles(),
            context,
            self.backing.params(),
            seed,
            targets,
        )
    }

    /// Releases every Field handle owned by `gradients` back to the Host.
    pub fn release_gradients(&mut self, gradients: &mut GraphGradients) {
        gradients.release_all(&mut self.runtime);
    }
}
