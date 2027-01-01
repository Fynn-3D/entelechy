//! Backend selection, warm runtime construction, and platform runtime builders.

use entelechy_kernel::{Backend, Runtime};

use super::Session;
use crate::Limits;

#[cfg(all(
    feature = "jit",
    not(target_os = "ios"),
    any(feature = "cpu", target_os = "ios")
))]
pub(crate) const BEST: &[&str] = &["gpu", "jit", "cpu"];
#[cfg(all(
    feature = "jit",
    not(target_os = "ios"),
    not(any(feature = "cpu", target_os = "ios"))
))]
pub(crate) const BEST: &[&str] = &["gpu", "jit"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    ),
    any(feature = "cpu", target_os = "ios")
))]
pub(crate) const BEST: &[&str] = &["gpu", "native", "aot", "cpu"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    ),
    not(any(feature = "cpu", target_os = "ios"))
))]
pub(crate) const BEST: &[&str] = &["gpu", "native"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    not(all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    )),
    any(feature = "cpu", target_os = "ios")
))]
pub(crate) const BEST: &[&str] = &["gpu", "aot", "cpu"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    not(all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    )),
    not(any(feature = "cpu", target_os = "ios"))
))]
pub(crate) const BEST: &[&str] = &["gpu"];

impl crate::Warm {
    /// Opens `backend` (`cpu`, `gpu` or `jit`) once, for many sessions.
    pub fn open(backend: &str, limits: Limits) -> Result<Self, String> {
        let (main, ordered) = Session::backends(backend, entelechy_gpu::Wait::blocking())?;
        Ok(Self::over(main, ordered, limits))
    }

    /// Opens `backend` (`cpu`, `gpu`, `jit`, or `best`) once for a live window
    /// that may switch scenes across sessions while sharing one device display
    /// and compiled Kernel cache.
    pub fn open_for_window(
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
    ) -> Result<(Self, Option<Display>, Vec<String>), String> {
        let mut passed_over = Vec::new();
        let one = [backend];
        let named: &[&str] = match backend {
            "best" => BEST,
            _ => &one,
        };
        for name in named {
            match Session::opened(name, wait) {
                Ok((main, ordered, display)) => {
                    return Ok((Self::over(main, ordered, limits), display, passed_over));
                }
                Err(why) if named.len() > 1 => passed_over.push(format!("{name}: {why}")),
                Err(why) => return Err(why),
            }
        }
        Err(format!("no backend opens: {}", passed_over.join("; ")))
    }
}

/// A main backend and the one for ordered work beside it.
pub(crate) type Backends = (Box<dyn Backend>, Option<Box<dyn Backend>>);
type Display = entelechy_gpu::present::Display;
/// Backends opened, and the main one's display when it has one.
type Opened = (Box<dyn Backend>, Option<Box<dyn Backend>>, Option<Display>);

impl Session {
    /// Builds a runtime over a named backend ([`Session::build`]),
    /// blocking on the device.
    pub fn runtime_for(backend: &str, limits: Limits) -> Result<Runtime, String> {
        Self::build(backend, limits, entelechy_gpu::Wait::blocking()).map(|built| built.runtime)
    }

    /// Builds a runtime over `cpu`, `gpu`, `jit`, or `best` (the first
    /// available backend that opens). The device is waited for as `wait`
    /// says.
    pub fn build(
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
    ) -> Result<crate::Built, String> {
        let mut passed_over = Vec::new();
        let one = [backend];
        let named: &[&str] = match backend {
            "best" => BEST,
            _ => &one,
        };
        for name in named {
            match Self::backend_runtime(name, limits.words, wait) {
                Ok((mut runtime, display)) => {
                    runtime.host_mut().set_work(limits.work);
                    runtime.set_small(limits.small);
                    return Ok(crate::Built {
                        runtime,
                        display,
                        passed_over,
                    });
                }
                Err(why) if named.len() > 1 => passed_over.push(format!("{name}: {why}")),
                Err(why) => return Err(why),
            }
        }
        Err(format!("no backend opens: {}", passed_over.join("; ")))
    }

    fn backend_runtime(
        backend: &str,
        budget_words: usize,
        wait: entelechy_gpu::Wait,
    ) -> Result<(Runtime, Option<Display>), String> {
        let (main, ordered, display) = Self::opened(backend, wait)?;
        Ok((Runtime::with_backends(budget_words, main, ordered), display))
    }

    /// The backends `backend` names, opened: the main one and the one for
    /// ordered work (the JIT beside a GPU).
    pub(crate) fn backends(backend: &str, wait: entelechy_gpu::Wait) -> Result<Backends, String> {
        Self::opened(backend, wait).map(|(main, ordered, _)| (main, ordered))
    }

    fn opened(backend: &str, wait: entelechy_gpu::Wait) -> Result<Opened, String> {
        match backend {
            #[cfg(any(feature = "cpu", target_os = "ios"))]
            "cpu" => Ok((Box::new(entelechy_cpu::CpuBackend), None, None)),
            #[cfg(not(any(feature = "cpu", target_os = "ios")))]
            "cpu" => Err(
                "the interpreter backend is not included in this runtime; use gpu, jit, or best"
                    .to_owned(),
            ),
            "gpu" => {
                let gpu = entelechy_gpu::GpuBackend::with_wait(wait)
                    .map_err(|error| error.to_string())?;
                let display = gpu.display();
                Ok((Box::new(gpu), Self::ordered_beside_gpu(), Some(display)))
            }
            "jit" => Ok((Self::jit()?, None, None)),
            "native" => Ok((Self::native()?, None, None)),
            "aot" => Ok((Self::aot()?, None, None)),
            other => Err(format!(
                "unknown backend `{other}`; use cpu, gpu, jit, native, aot, or best"
            )),
        }
    }

    /// Ahead-of-time statically linked native code, falling back to `cpu` for
    /// any dynamic Kernel not present in the registered AOT tables.
    #[cfg(all(
        not(target_arch = "wasm32"),
        any(
            feature = "jit",
            feature = "native-jit",
            feature = "cpu",
            feature = "aot",
            target_os = "ios"
        )
    ))]
    pub(super) fn aot() -> Result<Box<dyn Backend>, String> {
        if entelechy_jit::aot::registered_aot_count() == 0 {
            return Err("no AOT kernel table is registered in this process".into());
        }
        #[cfg(any(feature = "cpu", target_os = "ios"))]
        let fallback: Option<Box<dyn Backend>> = Some(Box::new(entelechy_cpu::CpuBackend));
        #[cfg(not(any(feature = "cpu", target_os = "ios")))]
        let fallback: Option<Box<dyn Backend>> = None;
        Ok(Box::new(entelechy_jit::aot::AotBackend::new(fallback)))
    }

    #[cfg(not(all(
        not(target_arch = "wasm32"),
        any(
            feature = "jit",
            feature = "native-jit",
            feature = "cpu",
            feature = "aot",
            target_os = "ios"
        )
    )))]
    pub(super) fn aot() -> Result<Box<dyn Backend>, String> {
        Err("the AOT backend is unavailable in this build".into())
    }

    /// The JIT: first-party zero-dependency native machine-code JIT on supported
    /// desktop architectures (`aarch64` / `x86_64`), or WebAssembly JIT on `wasm32`.
    #[cfg(all(feature = "jit", not(target_os = "ios")))]
    pub(super) fn jit() -> Result<Box<dyn Backend>, String> {
        #[cfg(target_arch = "wasm32")]
        {
            entelechy_jit::JitBackend::new().map(|jit| Box::new(jit) as Box<dyn Backend>)
        }
        #[cfg(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        ))]
        {
            entelechy_jit::native::NativeJitBackend::new()
                .map(|native| Box::new(native) as Box<dyn Backend>)
        }
        #[cfg(not(any(
            target_arch = "wasm32",
            all(
                any(target_arch = "aarch64", target_arch = "x86_64"),
                any(target_os = "macos", target_os = "linux", target_os = "windows")
            )
        )))]
        {
            Err(
                "the JIT backend is not available on this target architecture; use cpu or gpu"
                    .into(),
            )
        }
    }

    /// First-party native machine-code JIT (`--backend native`).
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(target_os = "ios"),
        any(feature = "jit", feature = "native-jit")
    ))]
    pub(super) fn native() -> Result<Box<dyn Backend>, String> {
        entelechy_jit::native::NativeJitBackend::new()
            .map(|native| Box::new(native) as Box<dyn Backend>)
    }

    #[cfg(not(all(
        not(target_arch = "wasm32"),
        not(target_os = "ios"),
        any(feature = "jit", feature = "native-jit")
    )))]
    pub(super) fn native() -> Result<Box<dyn Backend>, String> {
        Err("the first-party native JIT backend is unavailable in this build".into())
    }

    /// Unavailable on iOS (no executable pages) or in slim runners built without `jit`.
    #[cfg(not(all(feature = "jit", not(target_os = "ios"))))]
    pub(super) fn jit() -> Result<Box<dyn Backend>, String> {
        if cfg!(target_os = "ios") {
            Err("the JIT is unavailable on iOS: executable memory cannot be mapped".into())
        } else {
            Err(
                "the JIT backend is not included in this runtime; use gpu, aot, cpu, or best"
                    .into(),
            )
        }
    }

    /// The processor backend kept beside a GPU for small or ordered runs:
    /// prefers registered precompiled AOT native code (zero startup compile
    /// latency when bundled), else runtime first-party native JIT, else the
    /// CPU bytecode interpreter.
    fn ordered_beside_gpu() -> Option<Box<dyn Backend>> {
        if let Ok(aot) = Self::aot() {
            return Some(aot);
        }
        if let Ok(jit) = Self::jit() {
            return Some(jit);
        }
        if let Ok(native) = Self::native() {
            return Some(native);
        }
        #[cfg(any(feature = "cpu", target_os = "ios"))]
        {
            Some(Box::new(entelechy_cpu::CpuBackend))
        }
        #[cfg(not(any(feature = "cpu", target_os = "ios")))]
        None
    }

    /// Builds a lightweight processor-only runtime (JIT where available,
    /// otherwise interpreter) for an offloaded real-time sound worker.
    pub fn audio_runtime(budget_words: usize) -> Result<Runtime, String> {
        let backend = Self::ordered_beside_gpu()
            .ok_or_else(|| "no processor backend available for real-time audio".to_owned())?;
        Ok(Runtime::with_backend(budget_words, backend))
    }
}
