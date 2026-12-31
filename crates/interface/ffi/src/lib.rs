//! Entelechy as a library in another process: the session the CLI and the
//! Player run, behind the C ABI in `include/entelechy.h`. A host opens a scene,
//! evaluates it under its own input, and reads Fields in place in the
//! Host's memory; the JSON protocol is reachable one line at a time.
//!
//! A session is used from one thread and one call at a time: a call made
//! while another is inside it is refused ([`EntelechySession`]). Returned
//! strings and pointers belong to the session until the next call on it;
//! a Field's words until the next evaluate, request or close. No panic
//! crosses the boundary: each entry reports one as an error.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::ffi::{CStr, CString, c_char, c_int};
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "full")]
use std::path::Path;

use entelechy_abi::Handle;
#[cfg(feature = "full")]
use entelechy_abi::{Context, InputState, Shape};
use entelechy_session::Session;

/// The version of the header's contract, `ENTELECHY_ABI_VERSION`.
pub const ABI_VERSION: u32 = 2;

/// What an evaluation sees; the layout of `EntelechyInput` in the header.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EntelechyInput {
    pub time: f64,
    pub rate: f32,
    pub pointer: [f32; 2],
    pub wheel: [f32; 2],
    pub window: [f32; 2],
    pub scale: f32,
    pub buttons: u32,
    pub keys: [u32; 8],
}

impl Default for EntelechyInput {
    fn default() -> Self {
        Self {
            time: 0.0,
            rate: 0.0,
            pointer: [0.0, 0.0],
            wheel: [0.0, 0.0],
            window: [0.0, 0.0],
            scale: 1.0,
            buttons: 0,
            keys: [0; 8],
        }
    }
}

/// The scene's pointer as it lies in memory; the layout of
/// `EntelechyPointer` in the header.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EntelechyPointer {
    pub rgba: *const u8,
    pub width: u32,
    pub height: u32,
    pub hotspot_x: u32,
    pub hotspot_y: u32,
}

/// A Field as it lies in memory; the layout of `EntelechyField` in the header.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EntelechyField {
    pub words: *const u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub count: u32,
    pub stride: u32,
    pub shape: u32,
    pub pixels: u32,
    pub schema: *const c_char,
}

/// A session as a caller holds it, and whether a call is inside it. A
/// call made while another is inside (a page reaching in while Entelechy waits
/// for its device) is refused as a NULL session is, so no two calls
/// touch what is held at once.
pub struct EntelechySession {
    inside: Cell<bool>,
    /// Live Kernel preparation progress (`Arc<Mutex<_>>`), readable even while
    /// another call (such as `entelechy_play_turn`) is suspended awaiting a
    /// browser Promise, without aliasing `held`.
    progress: entelechy_kernel::Progress,
    /// Stable active backend label (`"gpu"`, `"webgl2"`, `"jit"`, `"cpu"`),
    /// readable without entering `held`.
    backend: CString,
    /// Verified Post-Quantum `.entc` capsule trust metadata as JSON, populated
    /// when opened from a signed capsule and immutable for the session lifetime.
    capsule_trust: Option<CString>,
    /// Last formatted loading detail string from `entelechy_play_loading`,
    /// kept outside `held` so live progress polling never collides with an
    /// in-flight suspended turn.
    loading_detail: RefCell<CString>,
    held: UnsafeCell<Held>,
}

/// A session entered by one call; what it holds is that call's alone
/// until it leaves.
struct Entered<'a>(&'a EntelechySession);

impl Deref for Entered<'_> {
    type Target = Held;

    fn deref(&self) -> &Held {
        // Only the call that entered reaches what is held ([`enter`]).
        unsafe { &*self.0.held.get() }
    }
}

impl DerefMut for Entered<'_> {
    fn deref_mut(&mut self) -> &mut Held {
        // Only the call that entered reaches what is held ([`enter`]).
        unsafe { &mut *self.0.held.get() }
    }
}

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        self.0.inside.set(false);
    }
}

/// Enters a session for one call; `None` for a NULL session, or one
/// another call is inside.
///
/// # Safety
/// `session` is NULL or a live session.
unsafe fn enter<'a>(session: *const EntelechySession) -> Option<Entered<'a>> {
    let session = unsafe { session.as_ref() }?;
    if session.inside.replace(true) {
        return None;
    }
    Some(Entered(session))
}

/// A running scene and the buffers its answers live in.
struct Held {
    session: Session,
    error: CString,
    #[cfg(feature = "full")]
    report: RefCell<CString>,
    #[cfg(feature = "full")]
    last_report: Option<entelechy_graph::Report>,
    #[cfg(feature = "full")]
    response: CString,
    schema: CString,
    /// Each narrow Field read since the last evaluate or request, its
    /// words widened to the header's 32-bit words; each stays until then,
    /// as a wide Field's words in place do.
    #[cfg(feature = "full")]
    widened: std::collections::BTreeMap<Handle, Vec<u32>>,
    /// The GPU device as a canvas reaches it, on a GPU backend.
    #[cfg_attr(
        not(all(target_arch = "wasm32", target_os = "unknown")),
        allow(dead_code)
    )]
    display: Option<entelechy_gpu::present::Display>,
    /// The canvas id last presented on, and its surface.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    presenter: Option<(String, entelechy_gpu::present::Presenter)>,
    /// The scene played: see `play.rs`.
    play: entelechy_stage::Play,
    /// The last frame's picture and sound, as the play names them.
    shown: Option<(Handle, Option<Handle>)>,
    /// True only when the most recent `entelechy_play_frame` evaluated a fresh
    /// `Frame::Shown` whose sound block has not yet been consumed by
    /// `entelechy_play_sound`. Prevents `Frame::Wait` repaints from re-emitting
    /// stale sound blocks into WebAudio.
    sound_fresh: bool,
    /// The play's messages, for `entelechy_play_said`.
    said: CString,
    /// A frame drawn on the CPU, `0x00RRGGBB`, for `entelechy_play_pixels`.
    pixels: Vec<u32>,
    /// The last picture read back, and its size; shown again when a frame
    /// fails or a picture cannot be read back.
    picture: (Vec<[f32; 4]>, (u32, u32)),
    /// The sound heard now ([`entelechy_stage::Play::heard`]), for
    /// `entelechy_play_sound`.
    sound: Vec<u32>,
    /// The pointer's look a frame asked for and no call has taken
    /// ([`entelechy_stage::Play::pointer_look`]), and the picture
    /// last handed out, for `entelechy_play_pointer_look`.
    pointer_look: Option<entelechy_stage::PointerLook>,
    pointer_rgba: Vec<u8>,
    /// The samples the host's sound device holds, as it last said
    /// (`entelechy_play_sound_queued`), for the next frame's `queued()`.
    queued: u32,
    /// Scratch buffers for `entelechy_save_slot` and `entelechy_save_take`.
    save_slot: CString,
    save_bytes: Vec<u8>,
    /// Last evaluated Multiverse Stage frame while `session.stage_is_active()`.
    #[cfg(feature = "full")]
    stage_frame: Option<entelechy_session::StageFrame>,
    /// Last `(width, height, scale)` seen by `entelechy_play_frame`.
    #[cfg(feature = "full")]
    last_view: (f32, f32, f32),
    /// Last `(x, y)` pointer coordinates for Multiverse Stage tile clicks.
    #[cfg(feature = "full")]
    last_pointer: (f32, f32),
    /// Last `(win_w, win_h, hud_sig)` presented for a blank empty/loading stage
    /// card so idle empty stages settle at 0 Hz.
    #[cfg(feature = "full")]
    blank_stage_sig: Option<(u32, u32, u64)>,
    /// Shared backend pool so a self-hosted Shell mounts on the exact same
    /// GPU/JIT device as `session` with zero-copy `= stage` handoff.
    #[cfg(feature = "full")]
    warm: Option<entelechy_session::Warm>,
    /// Optional mounted self-hosted Shell (`entelechy_shell_attach`).
    #[cfg(feature = "full")]
    shell: Option<shell::ShellHost>,
}

mod play;
pub use play::*;
#[cfg(feature = "full")]
mod shell;
#[cfg(feature = "full")]
pub use shell::*;

/// Where a presented picture landed (`None`: the canvas took no frame)
/// and its size.
type Presented = (Option<entelechy_stage::Placement>, (u32, u32));

/// Tile placements and image sizes returned from presenting a Multiverse Stage.
#[cfg(feature = "full")]
type PresentedStage = (Vec<entelechy_stage::Placement>, Vec<(u32, u32)>);

thread_local! {
    static OPEN_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

const VERSION: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(version) => version,
        Err(_) => panic!("the package version holds no NUL"),
    };
const EMPTY: &CStr = c"";

fn c_string(text: &str) -> CString {
    CString::new(text.replace('\0', " ")).unwrap_or_default()
}

/// A C string argument as `&str`, `None` for NULL.
///
/// # Safety
/// `pointer` is NULL or a NUL-terminated string that outlives the call.
unsafe fn text<'a>(pointer: *const c_char) -> Option<&'a str> {
    if pointer.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(pointer) }.to_str().ok()
    }
}

impl Held {
    /// A graph output's Field, `name` `None` for the first.
    #[cfg(feature = "full")]
    fn output(&self, name: Option<&str>) -> Result<Handle, String> {
        self.session.output(name)
    }

    /// Presents an output on the canvas `canvas`; true when drawn, which
    /// needs a picture the GPU holds as float pixels.
    #[cfg(feature = "full")]
    fn present(&mut self, canvas: &str, name: Option<&str>) -> Result<bool, String> {
        let handle = self.output(name)?;
        Ok(self.present_on(canvas, handle, None)?.is_some())
    }

    /// Resolves a canvas surface target (`HtmlCanvasElement` or worker `OffscreenCanvas`)
    /// and ensures `presenter` targets it on a WebGPU `display`.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    fn ensure_wgpu_presenter(
        display: &entelechy_gpu::present::Display,
        presenter_slot: &mut Option<(String, entelechy_gpu::present::Presenter)>,
        canvas: &str,
    ) -> Result<(u32, u32), String> {
        use wasm_bindgen::JsCast;
        let (target, window_width, window_height) = match web_sys::window()
            .and_then(|window| window.document())
        {
            Some(document) => {
                let element: web_sys::HtmlCanvasElement = document
                    .get_element_by_id(canvas)
                    .ok_or_else(|| format!("no element `{canvas}` on the page"))?
                    .dyn_into()
                    .map_err(|_| format!("`{canvas}` is not a canvas"))?;
                let (width, height) = (element.width(), element.height());
                (wgpu::SurfaceTarget::Canvas(element), width, height)
            }
            None => {
                let held = js_sys::Reflect::get(&js_sys::global(), &"entelechy_canvases".into())
                    .ok()
                    .filter(wasm_bindgen::JsValue::is_object)
                    .ok_or("a worker presents on a canvas the page handed over, kept in `entelechy_canvases`")?;
                let offscreen: web_sys::OffscreenCanvas =
                    js_sys::Reflect::get(&held, &canvas.into())
                        .ok()
                        .and_then(|value| value.dyn_into().ok())
                        .ok_or_else(|| format!("no canvas `{canvas}` in `entelechy_canvases`"))?;
                let (width, height) = (offscreen.width(), offscreen.height());
                (
                    wgpu::SurfaceTarget::OffscreenCanvas(offscreen),
                    width,
                    height,
                )
            }
        };
        if presenter_slot.as_ref().is_none_or(|(id, _)| id != canvas) {
            let presenter = display.presenter(target, window_width, window_height)?;
            *presenter_slot = Some((canvas.to_owned(), presenter));
        }
        Ok((window_width, window_height))
    }

    /// Presents a blank frame carrying only `overlay` (e.g. centered Living
    /// Seed empty/loading stage card) on `canvas`.
    #[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
    pub(crate) fn present_blank_on(
        &mut self,
        canvas: &str,
        overlay: Option<entelechy_gpu::present::Overlay<'_>>,
    ) -> Result<Option<()>, String> {
        let Some(display) = &self.display else {
            return Ok(None);
        };
        if let Some((window_width, window_height)) = display.webgl_canvas_size(canvas)? {
            if self.presenter.as_ref().is_none_or(|(id, _)| id != canvas) {
                let presenter = display
                    .webgl_presenter(canvas)
                    .expect("webgl_canvas_size answered");
                self.presenter = Some((canvas.to_owned(), presenter));
            }
            let (_, presenter) = self.presenter.as_mut().expect("just made");
            let shown = display.present_blank(presenter, window_width, window_height, overlay)?;
            return Ok(shown.then_some(()));
        }
        let (window_width, window_height) =
            Self::ensure_wgpu_presenter(display, &mut self.presenter, canvas)?;
        let (_, presenter) = self.presenter.as_mut().expect("just made");
        let shown = display.present_blank(presenter, window_width, window_height, overlay)?;
        Ok(shown.then_some(()))
    }

    #[cfg(all(
        feature = "full",
        not(all(target_arch = "wasm32", target_os = "unknown"))
    ))]
    pub(crate) fn present_blank_on(
        &mut self,
        _canvas: &str,
        _overlay: Option<entelechy_gpu::present::Overlay<'_>>,
    ) -> Result<Option<()>, String> {
        Err(
            "a picture is presented on a page's canvas; a program reads it with entelechy_output"
                .into(),
        )
    }

    /// Shared WebGL2/WebGPU canvas presentation helper for a device-resident
    /// pixel field, used identically by both the target world and an active
    /// self-hosted Shell.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    #[allow(clippy::too_many_arguments)]
    fn present_device_on(
        display: &entelechy_gpu::present::Display,
        presenter_slot: &mut Option<(String, entelechy_gpu::present::Presenter)>,
        canvas: &str,
        device: &(dyn std::any::Any + Send + Sync),
        width: u32,
        height: u32,
        encoding: entelechy_kernel::Encoding,
        overlay: Option<entelechy_gpu::present::Overlay<'_>>,
    ) -> Result<Presented, String> {
        if let Some((window_width, window_height)) = display.webgl_canvas_size(canvas)? {
            if presenter_slot.as_ref().is_none_or(|(id, _)| id != canvas) {
                let presenter = display
                    .webgl_presenter(canvas)
                    .expect("webgl_canvas_size answered");
                *presenter_slot = Some((canvas.to_owned(), presenter));
            }
            let (_, presenter) = presenter_slot.as_mut().expect("just made");
            let placed = display.present(
                presenter,
                device,
                width,
                height,
                encoding,
                window_width,
                window_height,
                overlay,
            )?;
            return Ok((placed, (width, height)));
        }
        let (window_width, window_height) =
            Self::ensure_wgpu_presenter(display, presenter_slot, canvas)?;
        let (_, presenter) = presenter_slot.as_mut().expect("just made");
        let placed = display.present(
            presenter,
            device,
            width,
            height,
            encoding,
            window_width,
            window_height,
            overlay,
        )?;
        Ok((placed, (width, height)))
    }

    /// Draws `handle` from the GPU on the page's canvas `canvas`, with
    /// `overlay` over its corner. `None` when it is no picture the device
    /// holds; else where it landed (`None` when the canvas took no frame)
    /// and its size.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    fn present_on(
        &mut self,
        canvas: &str,
        handle: Handle,
        overlay: Option<entelechy_gpu::present::Overlay<'_>>,
    ) -> Result<Option<Presented>, String> {
        let Some(display) = &self.display else {
            return Ok(None);
        };
        let Some((device, width, height, encoding)) = self.session.on_device(handle) else {
            return Ok(None);
        };
        Self::present_device_on(
            display,
            &mut self.presenter,
            canvas,
            device,
            width,
            height,
            encoding,
            overlay,
        )
        .map(Some)
    }

    /// Presents all active Multiverse Stage tiles directly from the WebGPU
    /// device with zero GPU-to-CPU readbacks. Returns `Ok(None)` when running
    /// on WebGL2 or without a WebGPU display so callers cleanly fall back to
    /// `entelechy_play_pixels`.
    #[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
    fn present_stage_on(&mut self, canvas: &str) -> Result<Option<PresentedStage>, String> {
        let Some(display) = &self.display else {
            return Ok(None);
        };
        if display.webgl_canvas_size(canvas)?.is_some() {
            return Ok(None);
        }
        let (window_width, window_height) =
            Self::ensure_wgpu_presenter(display, &mut self.presenter, canvas)?;
        let Some(stage_frame) = self.stage_frame.as_ref() else {
            return Ok(None);
        };
        let focused_reticle = self
            .play
            .active_reticle()
            .map(|m| entelechy_gpu::present::Reticle {
                x: m.x,
                y: m.y,
                radius: m.radius,
                alpha: m.alpha,
            });
        let mut presented_sizes = vec![(0u32, 0u32); stage_frame.tiles.len()];
        let mut gpu_tiles = Vec::with_capacity(stage_frame.tiles.len());
        let mut any_resident = false;
        for (idx, tile) in stage_frame.tiles.iter().enumerate() {
            if let Some(handle) = tile.picture
                && let Some((device, w, h, encoding)) = self.session.on_device(handle)
            {
                any_resident = true;
                presented_sizes[idx] = (w, h);
                gpu_tiles.push(entelechy_gpu::present::Tile {
                    device: Some(device),
                    width: w,
                    height: h,
                    encoding,
                    cell: tile.cell,
                    reticle: if tile.focused { focused_reticle } else { None },
                });
            } else {
                gpu_tiles.push(entelechy_gpu::present::Tile {
                    device: None,
                    width: 0,
                    height: 0,
                    encoding: entelechy_kernel::Encoding::Word,
                    cell: tile.cell,
                    reticle: None,
                });
            }
        }
        if !any_resident {
            return Ok(None);
        }
        let scale_px = self.last_view.2.round().max(1.0) as u32;
        let overlay_panel =
            play::stage_overlay_panel(stage_frame, window_width, window_height, scale_px);
        let overlay =
            (!overlay_panel.pixels.is_empty()).then_some(entelechy_gpu::present::Overlay {
                pixels: &overlay_panel.pixels,
                width: overlay_panel.width,
                height: overlay_panel.height,
                centered: false,
                origin: Some((0, 0)),
                keyed: true,
                reticle: None,
            });
        let display = self.display.as_ref().expect("display present");
        let (_, presenter) = self.presenter.as_mut().expect("just made");
        match display.present_tiles(presenter, &gpu_tiles, window_width, window_height, overlay)? {
            Some(placements) => Ok(Some((placements, presented_sizes))),
            None => Ok(Some((
                stage_frame.tiles.iter().map(|t| t.cell).collect(),
                presented_sizes,
            ))),
        }
    }

    /// Presents an active Shell frame directly from the shared GPU device with
    /// zero GPU-to-CPU readback (identical to desktop `player`).
    #[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
    pub(crate) fn present_shell_on(
        &mut self,
        canvas: &str,
        handle: Handle,
    ) -> Result<Option<Presented>, String> {
        let Some(display) = &self.display else {
            return Ok(None);
        };
        let Some(shell) = self.shell.as_ref() else {
            return Ok(None);
        };
        let Some((device, width, height, encoding)) = shell.bridge.session().on_device(handle)
        else {
            return Ok(None);
        };
        Self::present_device_on(
            display,
            &mut self.presenter,
            canvas,
            device,
            width,
            height,
            encoding,
            None,
        )
        .map(Some)
    }

    #[cfg(all(
        feature = "full",
        not(all(target_arch = "wasm32", target_os = "unknown"))
    ))]
    pub(crate) fn present_shell_on(
        &mut self,
        _canvas: &str,
        _handle: Handle,
    ) -> Result<Option<Presented>, String> {
        Err(
            "a picture is presented on a page's canvas; a program reads it with entelechy_output"
                .into(),
        )
    }

    /// Outside a page there is no canvas: an error.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn present_on(
        &mut self,
        _canvas: &str,
        _handle: Handle,
        _overlay: Option<entelechy_gpu::present::Overlay<'_>>,
    ) -> Result<Option<Presented>, String> {
        Err(
            "a picture is presented on a page's canvas; a program reads it with entelechy_output"
                .into(),
        )
    }

    #[cfg(all(
        feature = "full",
        not(all(target_arch = "wasm32", target_os = "unknown"))
    ))]
    fn present_stage_on(&mut self, _canvas: &str) -> Result<Option<PresentedStage>, String> {
        Err(
            "a picture is presented on a page's canvas; a program reads it with entelechy_output"
                .into(),
        )
    }

    fn fail(&mut self, message: impl Into<String>) -> c_int {
        self.error = c_string(&message.into());
        -1
    }

    fn clear(&mut self) {
        if !self.error.as_bytes().is_empty() {
            self.error = CString::default();
        }
    }

    /// The words of a materialized Field and the layout around them.
    #[cfg(feature = "full")]
    fn field(&mut self, handle: Handle, field: &mut EntelechyField) -> Result<(), String> {
        let data = self
            .session
            .field(handle)
            .map_err(|error| error.to_string())?;
        let domain = data.domain();
        let schema = data.schema();
        // Wide words are read in place; a narrower Field is widened into
        // the session's buffer, so the header's contract (32-bit words, a
        // layout of `f`, `i` and `b`) always holds.
        let words = if schema.is_wide() {
            data.storage().as_ptr()
        } else {
            self.widened
                .entry(handle)
                .or_insert_with(|| data.values().into_owned())
                .as_ptr()
        };
        let values = entelechy_abi::Schema::new(schema.scalars().to_vec());
        self.schema = c_string(&values.to_string());
        *field = EntelechyField {
            words,
            width: domain.width(),
            height: domain.height(),
            depth: domain.depth(),
            count: domain.count() as u32,
            stride: schema.value_words() as u32,
            shape: match domain.shape() {
                Shape::Rows => 0,
                Shape::Grid => 1,
                Shape::Volume => 2,
            },
            pixels: schema.is_pixel() as u32,
            schema: self.schema.as_ptr(),
        };
        Ok(())
    }
}

/// Runs an entry point, turning a panic into an error result.
fn guarded(session: &mut Held, body: impl FnOnce(&mut Held) -> c_int) -> c_int {
    match catch_unwind(AssertUnwindSafe(|| body(session))) {
        Ok(code) => code,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic inside Entelechy".to_owned());
            session.fail(format!("panic: {message}"))
        }
    }
}

/// The library's version.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_version() -> *const c_char {
    VERSION.as_ptr()
}

/// Opens a scene on a backend; NULL with `entelechy_open_error` set on failure.
///
/// # Safety
/// `scene`, `backend` and `library` are NULL or NUL-terminated strings.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open(
    scene: *const c_char,
    backend: *const c_char,
    library: *const c_char,
) -> *mut EntelechySession {
    unsafe { open(None, scene, backend, library) }
}

// In a page, Entelechy waits for the device by parking: `entelechy.wait` suspends
// Entelechy (JavaScript Promise Integration) until the device calls `entelechy.wake`.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn wait();
    fn wake();
}

// A page's clock: `performance.now()`, in milliseconds.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn now() -> f64;
}

/// This process's clock, in seconds.
fn clock() -> f64 {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        unsafe { now() / 1000.0 }
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
    }
}

/// How this process waits for a device.
fn waiting() -> entelechy_session::Wait {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        fn park() {
            unsafe { wait() }
        }
        fn woken() {
            unsafe { wake() }
        }
        entelechy_session::Wait::parks(park, woken)
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        entelechy_session::Wait::blocking()
    }
}

fn new_session(
    session: Session,
    #[cfg(feature = "full")] warm: Option<entelechy_session::Warm>,
    display: Option<entelechy_gpu::present::Display>,
    play: entelechy_stage::Play,
) -> *mut EntelechySession {
    let progress = session.progress();
    let backend_name = session.runtime().backend_name();
    let backend = c_string(
        if backend_name == "gpu" && !session.runtime().has_compute_device() {
            "webgl2"
        } else {
            backend_name
        },
    );
    let capsule_trust = session
        .capsule_trust()
        .map(|trust| c_string(&format_capsule_trust_json(trust)));
    Box::into_raw(Box::new(EntelechySession {
        inside: Cell::new(false),
        progress,
        backend,
        capsule_trust,
        loading_detail: RefCell::new(CString::default()),
        held: UnsafeCell::new(Held {
            session,
            error: CString::default(),
            #[cfg(feature = "full")]
            report: RefCell::new(CString::default()),
            #[cfg(feature = "full")]
            last_report: None,
            #[cfg(feature = "full")]
            response: CString::default(),
            schema: CString::default(),
            #[cfg(feature = "full")]
            widened: std::collections::BTreeMap::new(),
            display,
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            presenter: None,
            play,
            shown: None,
            sound_fresh: false,
            said: CString::default(),
            pixels: Vec::new(),
            picture: (Vec::new(), (0, 0)),
            sound: Vec::new(),
            pointer_look: None,
            pointer_rgba: Vec::new(),
            queued: 0,
            save_slot: CString::default(),
            save_bytes: Vec::new(),
            #[cfg(feature = "full")]
            stage_frame: None,
            #[cfg(feature = "full")]
            last_view: (0.0, 0.0, 1.0),
            #[cfg(feature = "full")]
            last_pointer: (0.0, 0.0),
            #[cfg(feature = "full")]
            blank_stage_sig: None,
            #[cfg(feature = "full")]
            warm,
            #[cfg(feature = "full")]
            shell: None,
        }),
    }))
}

/// Returns the `index`-th relative save slot path declared by a bundled scene,
/// or NULL once `index` reaches the slot count.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_slot(
    session: *mut EntelechySession,
    index: usize,
) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return std::ptr::null();
    };
    let slot = s.session.save_slots().get(index).map(|v| (*v).to_owned());
    match slot {
        Some(name) => {
            s.save_slot = c_string(&name);
            s.save_slot.as_ptr()
        }
        None => std::ptr::null(),
    }
}

/// Loads `len` bytes previously saved for `slot` into a bundled session.
///
/// # Safety
/// `session` is a live session; `slot` is a NUL-terminated string; `data`
/// points to `len` bytes (or may be NULL when `len` is 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_load(
    session: *mut EntelechySession,
    slot: *const c_char,
    data: *const u8,
    len: usize,
) -> c_int {
    let (Some(mut s), Some(slot)) = (unsafe { enter(session) }, unsafe { text(slot) }) else {
        return -1;
    };
    if data.is_null() && len > 0 {
        return s.fail("entelechy_save_load needs data bytes");
    }
    let slot = slot.to_owned();
    let bytes = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    guarded(&mut s, |s| {
        s.clear();
        match s.session.load_save(&slot, bytes) {
            Ok(()) => 0,
            Err(why) => s.fail(why),
        }
    })
}

/// Confirms the frame in flight so any pending save output is ready to take.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_flush(session: *mut EntelechySession) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.clear();
        match s.session.confirm() {
            Ok(()) => 0,
            Err(error) => {
                let told = s.session.told(&error);
                s.fail(told)
            }
        }
    })
}

/// Takes the latest confirmed bytes written to the `index`-th declared save
/// slot since the last call, or NULL when unchanged.
///
/// # Safety
/// `session` is NULL or a live session; `out_len` is a valid writable `usize`
/// pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_save_take(
    session: *mut EntelechySession,
    index: usize,
    out_len: *mut usize,
) -> *const u8 {
    if out_len.is_null() {
        return std::ptr::null();
    }
    unsafe { *out_len = 0 };
    let Some(mut s) = (unsafe { enter(session) }) else {
        return std::ptr::null();
    };
    match s.session.take_dirty_save(index) {
        Some(bytes) => {
            s.save_bytes = bytes;
            unsafe { *out_len = s.save_bytes.len() };
            s.save_bytes.as_ptr()
        }
        None => std::ptr::null(),
    }
}

/// Compiles the `index`-th static, position-independent WebAssembly Kernel
/// module of a binary scene bundle (`Bundle::encode`).
///
/// # Safety
/// `data` points to `len` bytes (or may be NULL when `len` is 0); `out_len` is
/// a valid writable pointer to a `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_bundle_wasm(
    data: *const u8,
    len: usize,
    index: usize,
    out_len: *mut usize,
) -> *const u8 {
    if out_len.is_null() {
        return std::ptr::null();
    }
    let fail = |message: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&message));
        unsafe { *out_len = usize::MAX };
        std::ptr::null()
    };
    if data.is_null() && len > 0 {
        return fail("entelechy_bundle_wasm needs bundle bytes".to_owned());
    }
    let bytes = if len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Option<*const u8>, String> {
        #[cfg(target_arch = "wasm32")]
        {
            use std::hash::{Hash, Hasher};
            type CachedBundle = Option<(u64, usize, Vec<entelechy_ir::Validated>)>;
            thread_local! {
                static CACHED: RefCell<CachedBundle> = const { RefCell::new(None) };
                static MODULE_BYTES: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut hasher);
            let digest = hasher.finish();
            CACHED.with(|slot| {
                let reuse = slot
                    .borrow()
                    .as_ref()
                    .is_some_and(|(d, l, _)| *d == digest && *l == len);
                if !reuse {
                    let bundle = decode_bundle_or_capsule(bytes)?;
                    let mut validated = Vec::with_capacity(bundle.modules.len());
                    for module in bundle.modules {
                        validated.push(entelechy_ir::validate(module).map_err(|e| e.to_string())?);
                    }
                    *slot.borrow_mut() = Some((digest, len, validated));
                }
                let borrow = slot.borrow();
                let (_, _, validated) = borrow.as_ref().expect("populated above");
                let Some(module) = validated.get(index).cloned() else {
                    drop(borrow);
                    *slot.borrow_mut() = None;
                    unsafe { *out_len = 0 };
                    return Ok(None);
                };
                drop(borrow);
                let accounted = entelechy_ir::account(&module).map_err(|e| e.to_string())?;
                let wasm = entelechy_jit::wasm_bytes(&accounted)?;
                Ok(Some(MODULE_BYTES.with(|buf| {
                    let mut buf = buf.borrow_mut();
                    *buf = wasm;
                    unsafe { *out_len = buf.len() };
                    buf.as_ptr()
                })))
            })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = index;
            let bundle = decode_bundle_or_capsule(bytes)?;
            for module in bundle.modules {
                let validated = entelechy_ir::validate(module).map_err(|e| e.to_string())?;
                let _ = entelechy_ir::account(&validated).map_err(|e| e.to_string())?;
            }
            unsafe { *out_len = 0 };
            Ok(None)
        }
    }));
    match outcome {
        Ok(Ok(Some(ptr))) => ptr,
        Ok(Ok(None)) => std::ptr::null(),
        Ok(Err(message)) => fail(message),
        Err(_) => fail("a panic inside Entelechy while compiling bundle WebAssembly".to_owned()),
    }
}

/// Opens a compiled binary scene bundle (`Bundle::encode`) or Post-Quantum
/// `.entc` World Capsule on `backend` ("gpu", "jit", or "best"; NULL for
/// "best"); `.entc` capsules are PQ-verified and zero-trust sandboxed
/// automatically. NULL with `entelechy_open_error` set on failure.
///
/// # Safety
/// `data` points to `len` bytes (or may be NULL when `len` is 0); `backend`
/// is NULL or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_bundle(
    data: *const u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data.cast_mut(), len, backend, false, false) }
}

/// Opens a compiled binary scene bundle (`Bundle::encode`) or Post-Quantum
/// `.entc` World Capsule from buffer `data` allocated by [`entelechy_alloc`],
/// freeing `(data, len)` immediately after decoding/verifying so the session
/// and device uploads reuse its memory.
///
/// # Safety
/// `data` is NULL (when `len` is 0) or a pointer returned by
/// `entelechy_alloc(len)`, not freed yet; ownership passes to this call
/// whether opening succeeds or fails. `backend` is NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_bundle_owned(
    data: *mut u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data, len, backend, true, false) }
}

/// Verifies a Post-Quantum `.entc` World Capsule (NIST FIPS 204/205 signature,
/// IR validation, canonical `world_hash`, and IR proof certificates), enforces
/// the zero-trust sandbox (`SandboxPolicy::zero_trust()`), and opens it on
/// `backend`. Refuses unsigned bundles; returns NULL with
/// `entelechy_open_error` set on failure.
///
/// # Safety
/// `data` points to `len` bytes (or may be NULL when `len` is 0); `backend`
/// is NULL or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_capsule(
    data: *const u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data.cast_mut(), len, backend, false, true) }
}

/// As [`entelechy_open_capsule`], taking ownership of `data` (from
/// [`entelechy_alloc`]) and freeing it immediately after verification.
///
/// # Safety
/// `data` is NULL (when `len` is 0) or a pointer returned by
/// `entelechy_alloc(len)`, not freed yet; ownership passes to this call
/// whether opening succeeds or fails. `backend` is NULL or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_capsule_owned(
    data: *mut u8,
    len: usize,
    backend: *const c_char,
) -> *mut EntelechySession {
    unsafe { open_bundle_inner(data, len, backend, true, true) }
}

/// Returns verified Post-Quantum `.entc` capsule provenance as a NUL-terminated
/// JSON object (suite, standard, author fingerprint, `world_hash`, `ent://`
/// URI, parent hash, capabilities, budget, proof certificates, and sandbox
/// status), valid for the lifetime of `session`; returns NULL when `session`
/// is NULL or was not opened from a verified PQ capsule.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_capsule_trust_json(
    session: *const EntelechySession,
) -> *const c_char {
    let Some(session) = (unsafe { session.as_ref() }) else {
        return std::ptr::null();
    };
    if !session.inside.get()
        && unsafe { &*session.held.get() }
            .session
            .capsule_trust()
            .is_none()
    {
        return std::ptr::null();
    }
    match &session.capsule_trust {
        Some(json) => json.as_ptr(),
        None => std::ptr::null(),
    }
}

fn decode_bundle_or_capsule(bytes: &[u8]) -> Result<entelechy_session::bundle::Bundle, String> {
    if entelechy_session::capsule::is_capsule_bytes(bytes) {
        let mut verified = entelechy_session::capsule::Capsule::verify(bytes)?;
        let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
        let _ = entelechy_session::capsule::enforce_limits(
            &policy,
            &mut verified,
            entelechy_session::Limits::default(),
        )?;
        Ok(verified.bundle)
    } else {
        entelechy_session::bundle::Bundle::decode(bytes)
    }
}

fn format_capsule_trust_json(trust: &entelechy_session::capsule::CapsuleTrust) -> String {
    let mut out = String::with_capacity(512);
    out.push('{');
    out.push_str("\"suite\":");
    push_json_str(&mut out, trust.suite.name());
    out.push_str(",\"standard\":");
    push_json_str(&mut out, trust.suite.standard());
    out.push_str(",\"author_pubkey\":");
    push_json_str(&mut out, &trust.author_pubkey.encode_text());
    out.push_str(",\"author_fingerprint\":");
    push_json_str(&mut out, &trust.author_fingerprint);
    let world_hex = trust.world_hash_hex();
    out.push_str(",\"world_hash\":");
    push_json_str(&mut out, &world_hex);
    out.push_str(",\"uri\":");
    push_json_str(&mut out, &format!("ent://{world_hex}"));
    out.push_str(",\"parent_world_hash\":");
    match trust.parent_world_hash_hex() {
        Some(parent) => push_json_str(&mut out, &parent),
        None => out.push_str("null"),
    }
    out.push_str(",\"title\":");
    push_json_str(&mut out, &trust.title);
    out.push_str(",\"capabilities\":[");
    for (i, cap) in trust.capabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, cap);
    }
    out.push_str("],\"max_budget\":");
    out.push_str(&trust.max_budget.to_string());
    out.push_str(",\"ir_modules\":");
    out.push_str(&trust.ir_hashes.len().to_string());
    out.push_str(",\"proof_count\":");
    out.push_str(&trust.proofs.len().to_string());
    out.push_str(",\"proofs\":[");
    for (i, proof) in trust.proofs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"kernel_id\":");
        push_json_str(&mut out, &proof.kernel_id);
        out.push_str(",\"kind\":");
        push_json_str(&mut out, &proof.kind);
        out.push_str(",\"summary\":");
        push_json_str(&mut out, &proof.summary);
        out.push('}');
    }
    out.push_str("],\"packages\":[");
    for (i, pkg) in trust.packages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_str(&mut out, &pkg.name);
        out.push_str(",\"edition\":");
        out.push_str(&pkg.edition.to_string());
        out.push_str(",\"pkg_hash\":");
        push_json_str(&mut out, &pkg.pkg_hash_hex());
        out.push_str(",\"uri\":");
        push_json_str(&mut out, &pkg.uri());
        out.push_str(",\"author_fingerprint\":");
        match pkg.author_fingerprint() {
            Some(fp) => push_json_str(&mut out, &fp),
            None => out.push_str("null"),
        }
        out.push_str(",\"author_pubkey\":");
        match &pkg.author_pubkey {
            Some(pk) => push_json_str(&mut out, &pk.encode_text()),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    out.push_str("],\"forkable\":");
    out.push_str(if trust.forkable { "true" } else { "false" });
    out.push_str(",\"source_count\":");
    out.push_str(&trust.source_count.to_string());
    out.push_str(",\"sandboxed\":");
    out.push_str(if trust.sandboxed { "true" } else { "false" });
    out.push('}');
    out
}

thread_local! {
    static PQ_TEXT: RefCell<CString> = RefCell::new(CString::default());
    static PREPARE_META: RefCell<CString> = RefCell::new(CString::default());
    static CAPSULE_WIRE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn store_pq_text(s: String) -> *const c_char {
    PQ_TEXT.with(|slot| {
        *slot.borrow_mut() = c_string(&s);
        slot.borrow().as_ptr()
    })
}

fn fail_pq_null(msg: String) -> *const c_char {
    OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
    std::ptr::null()
}

fn parse_pq_suite(suite: *const c_char) -> Result<entelechy_session::pq::SuiteId, String> {
    let raw = unsafe { text(suite) }.unwrap_or("ml-dsa-65").trim();
    if raw.is_empty() {
        return Ok(entelechy_session::pq::SuiteId::MlDsa65);
    }
    entelechy_session::pq::SuiteId::parse(raw).ok_or_else(|| format!("unknown PQ suite `{raw}`"))
}

fn parse_pq_seed(
    suite: entelechy_session::pq::SuiteId,
    seed: *const u8,
    seed_len: usize,
) -> Result<[u8; 48], String> {
    if seed.is_null() || seed_len < 32 {
        return Err("PQ seed must be at least 32 bytes".to_owned());
    }
    if suite != entelechy_session::pq::SuiteId::MlDsa65 && seed_len < 48 {
        return Err(format!("{suite} requires a 48-byte deterministic seed"));
    }
    let slice = unsafe { std::slice::from_raw_parts(seed, seed_len) };
    let mut out = [0u8; 48];
    let take = seed_len.min(48);
    out[..take].copy_from_slice(&slice[..take]);
    Ok(out)
}

/// Deterministically derives a Post-Quantum public key and creator fingerprint
/// from a 32-to-48-byte root seed (e.g. derived from a BIP-39 sovereign root).
/// Returns a thread-local JSON string (`suite`, `standard`, `pubkey`,
/// `fingerprint`), or NULL with `entelechy_open_error()` set on failure.
///
/// # Safety
/// `suite` is NULL or a NUL-terminated suite name; `seed` points to `seed_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_derive_pubkey(
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let suite = parse_pq_suite(suite)?;
        let seed48 = parse_pq_seed(suite, seed, seed_len)?;
        let kp = entelechy_session::pq::PqKeyPair::from_seed(suite, &seed48);
        let mut out = String::with_capacity(4096);
        out.push_str("{\"suite\":");
        push_json_str(&mut out, kp.suite.name());
        out.push_str(",\"standard\":");
        push_json_str(&mut out, kp.suite.standard());
        out.push_str(",\"pubkey\":");
        push_json_str(&mut out, &kp.public.encode_text());
        out.push_str(",\"fingerprint\":");
        push_json_str(&mut out, &kp.public.fingerprint());
        out.push('}');
        Ok(out)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic during PQ key derivation".to_owned()),
    }
}

/// Deterministically signs `msg` under domain context `ctx` using a Post-Quantum
/// keypair derived from `seed`. Returns a thread-local JSON string containing
/// `suite`, `standard`, `pubkey`, `fingerprint`, and `signature_hex`, or NULL
/// with `entelechy_open_error()` set on failure.
///
/// # Safety
/// `suite` is NULL or NUL-terminated; `seed`, `msg`, and `ctx` point to their
/// respective lengths (may be NULL when length is 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_sign_message(
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
    msg: *const u8,
    msg_len: usize,
    ctx: *const u8,
    ctx_len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let suite = parse_pq_suite(suite)?;
        let seed48 = parse_pq_seed(suite, seed, seed_len)?;
        let msg_bytes = if msg_len == 0 {
            &[][..]
        } else if msg.is_null() {
            return Err("message pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(msg, msg_len) }
        };
        let ctx_bytes = if ctx_len == 0 {
            &[][..]
        } else if ctx.is_null() {
            return Err("context pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(ctx, ctx_len) }
        };
        let kp = entelechy_session::pq::PqKeyPair::from_seed(suite, &seed48);
        let sig = kp.sign(msg_bytes, ctx_bytes)?;
        let mut out = String::with_capacity(sig.len() * 2 + kp.public.bytes.len() * 2 + 256);
        out.push_str("{\"suite\":");
        push_json_str(&mut out, kp.suite.name());
        out.push_str(",\"standard\":");
        push_json_str(&mut out, kp.suite.standard());
        out.push_str(",\"pubkey\":");
        push_json_str(&mut out, &kp.public.encode_text());
        out.push_str(",\"fingerprint\":");
        push_json_str(&mut out, &kp.public.fingerprint());
        out.push_str(",\"signature_hex\":");
        push_json_str(&mut out, &entelechy_session::pq::encode_hex(&sig));
        out.push('}');
        Ok(out)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic during PQ message signing".to_owned()),
    }
}

/// Verifies a Post-Quantum signature (`sig_hex`) over `msg` under domain context
/// `ctx` against portable public key text `pubkey_text` (`entpk1:<suite>:<hex>`).
/// Returns `1` when valid, `0` when the signature is invalid, or `-1` on
/// malformed inputs (with `entelechy_open_error()` set).
///
/// # Safety
/// `pubkey_text` and `sig_hex` are NUL-terminated strings; `msg` and `ctx` point
/// to their respective lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_verify_message(
    pubkey_text: *const c_char,
    msg: *const u8,
    msg_len: usize,
    ctx: *const u8,
    ctx_len: usize,
    sig_hex: *const c_char,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<bool, String> {
        let pk_str =
            unsafe { text(pubkey_text) }.ok_or_else(|| "pubkey_text is required".to_owned())?;
        let sig_str = unsafe { text(sig_hex) }.ok_or_else(|| "sig_hex is required".to_owned())?;
        let pk = entelechy_session::pq::PqPublicKey::decode_text(pk_str)?;
        let sig = entelechy_session::pq::decode_hex(sig_str)?;
        let msg_bytes = if msg_len == 0 {
            &[][..]
        } else if msg.is_null() {
            return Err("message pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(msg, msg_len) }
        };
        let ctx_bytes = if ctx_len == 0 {
            &[][..]
        } else if ctx.is_null() {
            return Err("context pointer is NULL".to_owned());
        } else {
            unsafe { std::slice::from_raw_parts(ctx, ctx_len) }
        };
        Ok(pk.verify(msg_bytes, ctx_bytes, &sig))
    }));
    match res {
        Ok(Ok(true)) => 1,
        Ok(Ok(false)) => 0,
        Ok(Err(err)) => {
            OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&err));
            -1
        }
        Err(_) => {
            OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string("panic during PQ verification"));
            -1
        }
    }
}

/// Exports the deterministic keypair derived from `seed` as a CLI/Desktop-compatible
/// `.pqkey` keyfile string. Valid until the next PQ text call on this thread;
/// returns NULL with `entelechy_open_error()` set on failure.
///
/// # Safety
/// `suite` is NULL or NUL-terminated; `seed` points to `seed_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pq_export_keyfile(
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let suite = parse_pq_suite(suite)?;
        let seed48 = parse_pq_seed(suite, seed, seed_len)?;
        let kp = entelechy_session::pq::PqKeyPair::from_seed(suite, &seed48);
        Ok(kp.encode_keyfile())
    }));
    match res {
        Ok(Ok(keyfile)) => store_pq_text(keyfile),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic during PQ keyfile export".to_owned()),
    }
}

/// Statically verifies a raw Post-Quantum `.entc` World Capsule without opening
/// a runtime backend: checks the NIST FIPS 204/205 signature, validates every IR
/// module, re-derives every compile-time IR proof certificate, checks the
/// canonical `world_hash`, and enforces the default zero-trust sandbox policy.
/// Returns a thread-local JSON trust report on success, or NULL with
/// `entelechy_open_error()` set on rejection.
///
/// # Safety
/// `data` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_verify_capsule_json(
    data: *const u8,
    len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if data.is_null() || len == 0 {
            return Err("capsule bytes are empty".to_owned());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if !entelechy_session::capsule::is_capsule_bytes(bytes) {
            return Err("bytes are not a signed .entc Post-Quantum World Capsule".to_owned());
        }
        let mut verified = entelechy_session::capsule::Capsule::verify(bytes)?;
        let policy = entelechy_session::capsule::SandboxPolicy::zero_trust();
        let _ = entelechy_session::capsule::enforce_limits(
            &policy,
            &mut verified,
            entelechy_session::Limits::default(),
        )?;
        let mut json = format_capsule_trust_json(&verified.trust);
        if json.ends_with('}') {
            json.pop();
            json.push_str(&format!(
                ",\"size_bytes\":{},\"zero_trust_ok\":true}}",
                bytes.len()
            ));
        }
        Ok(json)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic while verifying .entc capsule".to_owned()),
    }
}

fn format_package_trust_json(
    trust: &entelechy_session::capsule::PackageTrust,
    size_bytes: usize,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\"kind\":\"package\",\"verified\":true,\"format_version\":");
    out.push_str(&trust.format_version.to_string());
    out.push_str(",\"name\":");
    push_json_str(&mut out, &trust.name);
    out.push_str(",\"edition\":");
    out.push_str(&trust.edition.to_string());
    out.push_str(",\"language\":");
    out.push_str(&trust.language.to_string());
    out.push_str(",\"ir\":");
    out.push_str(&trust.ir.to_string());
    out.push_str(",\"pkg_hash\":");
    push_json_str(&mut out, &trust.pkg_hash_hex());
    out.push_str(",\"uri\":");
    push_json_str(&mut out, &trust.uri());
    out.push_str(",\"capabilities\":[");
    for (i, cap) in trust.capabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, cap);
    }
    out.push_str("],\"file_count\":");
    out.push_str(&trust.file_count.to_string());
    out.push_str(",\"compressed\":");
    out.push_str(if trust.compressed { "true" } else { "false" });
    out.push_str(",\"signed\":");
    out.push_str(if trust.is_signed() { "true" } else { "false" });
    out.push_str(",\"suite\":");
    match trust.suite {
        Some(suite) => push_json_str(&mut out, suite.name()),
        None => out.push_str("null"),
    }
    out.push_str(",\"standard\":");
    match trust.suite {
        Some(suite) => push_json_str(&mut out, suite.standard()),
        None => out.push_str("null"),
    }
    out.push_str(",\"author_fingerprint\":");
    match &trust.author_fingerprint {
        Some(fp) => push_json_str(&mut out, fp),
        None => out.push_str("null"),
    }
    out.push_str(",\"author_pubkey\":");
    match &trust.author_pubkey {
        Some(pk) => push_json_str(&mut out, &pk.encode_text()),
        None => out.push_str("null"),
    }
    out.push_str(",\"size_bytes\":");
    out.push_str(&size_bytes.to_string());
    out.push('}');
    out
}

fn is_text_package_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".ent")
        || lower.ends_with(".esn")
        || lower.ends_with(".csv")
        || lower.ends_with(".json")
        || lower.ends_with(".md")
        || lower.ends_with(".txt")
        || lower.ends_with(".replay")
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Statically verifies a raw `.entpkg` Capability Package archive (v1 or v2):
/// validates wire integrity, decompresses v2 payload, re-derives canonical
/// `pkg_hash`, and checks any attached NIST FIPS 204/205 Post-Quantum
/// signature. Returns a thread-local JSON trust report on success, or NULL
/// with `entelechy_open_error()` set on rejection.
///
/// # Safety
/// `data` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_verify_package_json(
    data: *const u8,
    len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if data.is_null() || len == 0 {
            return Err("package archive bytes are empty".to_owned());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if !entelechy_session::capsule::is_package_archive_bytes(bytes) {
            return Err("bytes are not an Entelechy .entpkg capability package archive".to_owned());
        }
        let verified = entelechy_session::capsule::PackageArchive::verify(bytes)?;
        Ok(format_package_trust_json(&verified.trust, bytes.len()))
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic while verifying .entpkg package".to_owned()),
    }
}

/// Verifies and extracts a raw `.entpkg` Capability Package archive (v1 or v2),
/// returning a thread-local JSON object `{"trust": ..., "files": [...]}` where
/// each file carries `{"path", "text"}` for UTF-8 text files or
/// `{"path", "bytes_base64"}` for binary assets, or NULL with
/// `entelechy_open_error()` set on rejection.
///
/// # Safety
/// `data` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_extract_package_json(
    data: *const u8,
    len: usize,
) -> *const c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if data.is_null() || len == 0 {
            return Err("package archive bytes are empty".to_owned());
        }
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        if !entelechy_session::capsule::is_package_archive_bytes(bytes) {
            return Err("bytes are not an Entelechy .entpkg capability package archive".to_owned());
        }
        let verified = entelechy_session::capsule::PackageArchive::verify(bytes)?;
        let trust_json = format_package_trust_json(&verified.trust, bytes.len());
        let mut out = String::with_capacity(trust_json.len() + bytes.len() * 2 + 128);
        out.push_str("{\"trust\":");
        out.push_str(&trust_json);
        out.push_str(",\"files\":[");
        for (i, (rel, raw)) in verified.files.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"path\":");
            push_json_str(&mut out, rel);
            if is_text_package_file(rel)
                && let Ok(text) = std::str::from_utf8(raw)
            {
                out.push_str(",\"text\":");
                push_json_str(&mut out, text);
            } else {
                out.push_str(",\"bytes_base64\":");
                push_json_str(&mut out, &encode_base64(raw));
            }
            out.push('}');
        }
        out.push_str("]}");
        Ok(out)
    }));
    match res {
        Ok(Ok(json)) => store_pq_text(json),
        Ok(Err(err)) => fail_pq_null(err),
        Err(_) => fail_pq_null("panic while extracting .entpkg package".to_owned()),
    }
}

/// Compiles, certifies IR proofs, and signs the live document-backed `session`
/// into a Post-Quantum `.entc` World Capsule using the keypair derived from
/// `seed`. Writes the byte length to `*out_len` and returns a thread-local
/// pointer to the `.entc` bytes (valid until the next `entelechy_pack_capsule`
/// call on this thread), or NULL with `*out_len = 0` and `entelechy_open_error()`
/// set on failure.
///
/// # Safety
/// `session` is a live session; `suite`, `title`, and `parent_hash_hex` are NULL
/// or NUL-terminated; `seed` points to `seed_len` bytes; `out_len` is writable.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_pack_capsule(
    session: *mut EntelechySession,
    suite: *const c_char,
    seed: *const u8,
    seed_len: usize,
    title: *const c_char,
    parent_hash_hex: *const c_char,
    include_sources: c_int,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    let fail = |msg: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
        std::ptr::null()
    };
    if out_len.is_null() {
        return fail("out_len pointer is required".to_owned());
    }
    let Some(mut s) = (unsafe { enter(session) }) else {
        return fail("entelechy_pack_capsule needs a live session".to_owned());
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let suite = parse_pq_suite(suite)?;
        let seed48 = parse_pq_seed(suite, seed, seed_len)?;
        let kp = entelechy_session::pq::PqKeyPair::from_seed(suite, &seed48);
        let title_opt = unsafe { text(title) }
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let parent_opt = match unsafe { text(parent_hash_hex) }
            .map(str::trim)
            .filter(|h| !h.is_empty())
        {
            Some(raw) => {
                let clean = raw.strip_prefix("ent://").unwrap_or(raw);
                let decoded = entelechy_session::pq::decode_hex(clean)?;
                let arr: [u8; 32] = decoded
                    .try_into()
                    .map_err(|_| "parent_hash_hex must be 64 hex chars (32 bytes)".to_owned())?;
                Some(arr)
            }
            None => None,
        };
        let capsule = s.session.pack_capsule(
            title_opt,
            parent_opt,
            include_sources != 0,
            true,
            Vec::new(),
            &kp,
        )?;
        Ok(capsule.encode())
    }));
    match outcome {
        Ok(Ok(bytes)) => CAPSULE_WIRE.with(|slot| {
            let mut buf = slot.borrow_mut();
            *buf = bytes;
            unsafe { *out_len = buf.len() };
            buf.as_ptr()
        }),
        Ok(Err(err)) => {
            s.error = c_string(&err);
            fail(err)
        }
        Err(_) => fail("panic while packing .entc capsule".to_owned()),
    }
}

#[cfg(feature = "full")]
fn format_prepared_capsule_meta_json(
    prepared: &entelechy_session::capsule::PreparedCapsule,
    unsigned_bytes: usize,
) -> String {
    let cap = &prepared.capsule;
    let trust = entelechy_session::capsule::CapsuleTrust {
        suite: cap.suite,
        author_pubkey: cap.author_pubkey.clone(),
        author_fingerprint: cap.author_pubkey.fingerprint(),
        world_hash: cap.world_hash,
        parent_world_hash: cap.parent_world_hash,
        title: cap.title.clone(),
        ir_hashes: cap.ir_hashes.clone(),
        capabilities: cap.capabilities.clone(),
        max_budget: cap.max_budget,
        proofs: cap.proofs.clone(),
        packages: cap.packages.clone(),
        forkable: !cap.sources.is_empty(),
        source_count: cap.sources.len(),
        sandboxed: false,
    };
    let mut json = format_capsule_trust_json(&trust);
    if json.ends_with('}') {
        json.pop();
        json.push_str(",\"signing_digest\":");
        push_json_str(&mut json, &prepared.signing_digest_hex());
        json.push_str(",\"signing_ctx\":");
        push_json_str(
            &mut json,
            std::str::from_utf8(entelechy_session::capsule::CAPSULE_SIGN_CTX)
                .unwrap_or("entelechy.capsule.v1"),
        );
        json.push_str(&format!(",\"unsigned_bytes\":{unsigned_bytes}}}"));
    }
    json
}

/// Compiles, certifies IR proofs, and prepares an unsigned `.entc` World Capsule
/// bound to `author_pubkey_text` (`entpk1:<suite>:<hex>`) without requiring any
/// secret key. Writes the byte length to `*out_len`, populates the companion
/// metadata JSON readable via `entelechy_prepare_capsule_meta()`, and returns a
/// thread-local pointer to the unsigned capsule bytes (valid until the next
/// capsule wire call on this thread), or NULL with `entelechy_open_error()` set.
///
/// # Safety
/// `session` is a live session; `author_pubkey_text` is NUL-terminated; `title`
/// and `parent_hash_hex` are NULL or NUL-terminated; `out_len` is writable.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_prepare_capsule(
    session: *mut EntelechySession,
    author_pubkey_text: *const c_char,
    title: *const c_char,
    parent_hash_hex: *const c_char,
    include_sources: c_int,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    PREPARE_META.with(|slot| *slot.borrow_mut() = CString::default());
    let fail = |msg: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
        std::ptr::null()
    };
    if out_len.is_null() {
        return fail("out_len pointer is required".to_owned());
    }
    let Some(mut s) = (unsafe { enter(session) }) else {
        return fail("entelechy_prepare_capsule needs a live session".to_owned());
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<(Vec<u8>, String), String> {
        let pk_str = unsafe { text(author_pubkey_text) }
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| "author_pubkey_text is required".to_owned())?;
        let author_pubkey = entelechy_session::pq::PqPublicKey::decode_text(pk_str)?;
        let title_opt = unsafe { text(title) }
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let parent_opt = match unsafe { text(parent_hash_hex) }
            .map(str::trim)
            .filter(|h| !h.is_empty())
        {
            Some(raw) => {
                let clean = raw.strip_prefix("ent://").unwrap_or(raw);
                let decoded = entelechy_session::pq::decode_hex(clean)?;
                let arr: [u8; 32] = decoded
                    .try_into()
                    .map_err(|_| "parent_hash_hex must be 64 hex chars (32 bytes)".to_owned())?;
                Some(arr)
            }
            None => None,
        };
        let prepared = s.session.prepare_capsule(
            title_opt,
            parent_opt,
            include_sources != 0,
            true,
            Vec::new(),
            &author_pubkey,
        )?;
        let unsigned = prepared.encode_unsigned();
        let meta = format_prepared_capsule_meta_json(&prepared, unsigned.len());
        Ok((unsigned, meta))
    }));
    match outcome {
        Ok(Ok((bytes, meta))) => {
            PREPARE_META.with(|slot| *slot.borrow_mut() = c_string(&meta));
            CAPSULE_WIRE.with(|slot| {
                let mut buf = slot.borrow_mut();
                *buf = bytes;
                unsafe { *out_len = buf.len() };
                buf.as_ptr()
            })
        }
        Ok(Err(err)) => {
            s.error = c_string(&err);
            fail(err)
        }
        Err(_) => fail("panic while preparing .entc capsule".to_owned()),
    }
}

/// Returns the thread-local JSON metadata from the last successful
/// `entelechy_prepare_capsule` call (`signing_digest`, `signing_ctx`,
/// `world_hash`, `proofs`, `capabilities`, `unsigned_bytes`), or NULL if none.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_prepare_capsule_meta() -> *const c_char {
    PREPARE_META.with(|slot| {
        let s = slot.borrow();
        if s.as_bytes().is_empty() {
            std::ptr::null()
        } else {
            s.as_ptr()
        }
    })
}

/// Attaches a detached Post-Quantum `signature` to an unsigned `.entc` capsule
/// from `entelechy_prepare_capsule`, runs full zero-trust structural and proof
/// verification, writes the sealed byte length to `*out_len`, and returns a
/// thread-local pointer to the signed `.entc` bytes, or NULL on error.
///
/// # Safety
/// `unsigned_data` points to `unsigned_len` bytes; `signature` points to
/// `signature_len` bytes; `out_len` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_seal_capsule(
    unsigned_data: *const u8,
    unsigned_len: usize,
    signature: *const u8,
    signature_len: usize,
    out_len: *mut usize,
) -> *const u8 {
    if !out_len.is_null() {
        unsafe { *out_len = 0 };
    }
    let fail = |msg: String| -> *const u8 {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
        std::ptr::null()
    };
    if out_len.is_null() {
        return fail("out_len pointer is required".to_owned());
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        if unsigned_data.is_null() || unsigned_len == 0 {
            return Err("unsigned capsule bytes are empty".to_owned());
        }
        if signature.is_null() || signature_len == 0 {
            return Err("capsule signature bytes are empty".to_owned());
        }
        let unsigned = unsafe { std::slice::from_raw_parts(unsigned_data, unsigned_len) };
        let sig = unsafe { std::slice::from_raw_parts(signature, signature_len) };
        let sealed = entelechy_session::capsule::Capsule::seal_encoded(unsigned, sig)?;
        let wire = sealed.encode();
        let _ = entelechy_session::capsule::Capsule::verify(&wire)?;
        Ok(wire)
    }));
    match outcome {
        Ok(Ok(bytes)) => CAPSULE_WIRE.with(|slot| {
            let mut buf = slot.borrow_mut();
            *buf = bytes;
            unsafe { *out_len = buf.len() };
            buf.as_ptr()
        }),
        Ok(Err(err)) => fail(err),
        Err(_) => fail("panic while sealing .entc capsule".to_owned()),
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

enum DecodedWorld {
    Bundle(Box<entelechy_session::bundle::Bundle>),
    Capsule(Box<entelechy_session::capsule::VerifiedCapsule>),
}

unsafe fn open_bundle_inner(
    data: *mut u8,
    len: usize,
    backend: *const c_char,
    owned: bool,
    capsule_only: bool,
) -> *mut EntelechySession {
    struct OwnedAllocation {
        ptr: *mut u8,
        len: usize,
    }
    impl Drop for OwnedAllocation {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { entelechy_free(self.ptr, self.len) };
            }
        }
    }

    let mut guard = owned.then(|| OwnedAllocation { ptr: data, len });
    if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        entelechy_kernel::clock::give(clock);
    }
    let set_error = |message: String| {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&message));
        std::ptr::null_mut()
    };
    if data.is_null() && len > 0 {
        return set_error(if capsule_only {
            "entelechy_open_capsule needs capsule bytes".to_owned()
        } else {
            "entelechy_open_bundle needs bundle bytes".to_owned()
        });
    }
    let backend = unsafe { text(backend) }.unwrap_or("best");
    let turns = cfg!(all(target_arch = "wasm32", target_os = "unknown"));
    let made = catch_unwind(AssertUnwindSafe(|| {
        let decoded = {
            let bytes = if len == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(data.cast_const(), len) }
            };
            if capsule_only || entelechy_session::capsule::is_capsule_bytes(bytes) {
                entelechy_session::capsule::Capsule::verify(bytes)
                    .map(|v| DecodedWorld::Capsule(Box::new(v)))
            } else {
                entelechy_session::bundle::Bundle::decode(bytes)
                    .map(|b| DecodedWorld::Bundle(Box::new(b)))
            }
        };
        drop(guard.take());
        let loaded = match decoded? {
            DecodedWorld::Capsule(verified) => Session::open_verified_capsule(
                *verified,
                backend,
                entelechy_session::Limits::default(),
                waiting(),
                turns,
                &entelechy_session::capsule::SandboxPolicy::zero_trust(),
            )?,
            DecodedWorld::Bundle(bundle) => Session::open_bundle(
                *bundle,
                backend,
                entelechy_session::Limits::default(),
                waiting(),
                turns,
            )?,
        };
        let mut play = entelechy_stage::Play::new(clock);
        for passed in loaded.passed_over {
            play.say(format!("backend passed over: {passed}"));
        }
        for line in loaded.said {
            play.say(line);
        }
        #[cfg(feature = "full")]
        let out = (loaded.session, Some(loaded.warm), loaded.display, play);
        #[cfg(not(feature = "full"))]
        let out = (loaded.session, loaded.display, play);
        Ok::<_, String>(out)
    }));
    drop(guard);
    match made {
        #[cfg(feature = "full")]
        Ok(Ok((session, warm, display, play))) => new_session(session, warm, display, play),
        #[cfg(not(feature = "full"))]
        Ok(Ok((session, display, play))) => new_session(session, display, play),
        Ok(Err(message)) => set_error(message),
        Err(_) => set_error("a panic inside Entelechy while opening".to_owned()),
    }
}

/// Opens a scene over `store`, the disk when `None`.
///
/// # Safety
/// As `entelechy_open`.
#[cfg(feature = "full")]
unsafe fn open(
    store: Option<std::sync::Arc<dyn entelechy_session::Store>>,
    scene: *const c_char,
    backend: *const c_char,
    library: *const c_char,
) -> *mut EntelechySession {
    let backend = unsafe { text(backend) }.unwrap_or("best");
    let library = unsafe { text(library) }.map(Path::new);
    match unsafe { text(scene) } {
        Some(scene) => opened(store, Opening::Scene(Path::new(scene), library), backend),
        None => {
            OPEN_ERROR
                .with(|slot| *slot.borrow_mut() = c_string("entelechy_open needs a scene path"));
            std::ptr::null_mut()
        }
    }
}

/// What a session opens on: a scene and a library, or a replay that names
/// both and is played.
#[cfg(feature = "full")]
enum Opening<'a> {
    Scene(&'a Path, Option<&'a Path>),
    Replay(&'a Path),
}

/// Opens a session; NULL with `entelechy_open_error` set on failure.
#[cfg(feature = "full")]
fn opened(
    store: Option<std::sync::Arc<dyn entelechy_session::Store>>,
    opening: Opening<'_>,
    backend: &str,
) -> *mut EntelechySession {
    // A page's Entelechy times by the page's clock.
    if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        entelechy_kernel::clock::give(clock);
    }
    let set_error = |message: String| {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&message));
        std::ptr::null_mut()
    };
    let made = catch_unwind(AssertUnwindSafe(|| {
        // The disk, finding packages where every front finds them
        // (`ENTELECHY_PACKAGES`, then a release's own); a page hands its files in.
        let store =
            store.unwrap_or_else(|| entelechy_session::SessionOptions::from_environment().store());
        let (scene, library, replay) = match opening {
            Opening::Scene(scene, library) => {
                (scene.to_path_buf(), library.map(Path::to_path_buf), None)
            }
            Opening::Replay(path) => {
                let text = store
                    .read_text(path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let base = path.parent().unwrap_or(Path::new(""));
                let replay = entelechy_session::replay::parse(&text, base)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                (replay.scene.clone(), replay.kernels.clone(), Some(replay))
            }
        };
        // A replay that lets its scene write keeps what it writes for the
        // play alone.
        let store = match &replay {
            Some(replay) => entelechy_session::replay::store_for(replay, store),
            None => store,
        };
        // Every session here answers `entelechy_request`, so its reads are held
        // from the start to the directories of the scene as first loaded,
        // plus what `entelechy_allow` allows.
        let limits = entelechy_session::Limits::default();
        let loaded = Session::open_loaded(
            store,
            &scene,
            library.as_deref(),
            backend,
            limits,
            waiting(),
            true,
        )?;
        let (mut session, warm, display, passed_over) = (
            loaded.session,
            loaded.warm,
            loaded.display,
            loaded.passed_over,
        );
        // The first load publishes inline (in a page, it waits for its
        // Kernels, which prepare in turns); later replacements are prepared
        // off the caller's thread so frames go on.
        session.set_background(true);
        let mut play = entelechy_stage::Play::new(clock);
        for passed in passed_over {
            play.say(format!("backend passed over: {passed}"));
        }
        if let Some(replay) = &replay {
            entelechy_session::replay::allow_on(replay, &mut session)?;
            play.replay(replay, &mut session);
        }
        Ok((session, warm, display, play))
    }));
    match made {
        Ok(Ok((session, warm, display, play))) => new_session(session, Some(warm), display, play),
        Ok(Err(message)) => set_error(message),
        Err(_) => set_error("a panic inside Entelechy while opening".to_owned()),
    }
}

/// An in-memory file store a session opened on it reads instead of a disk.
/// Files put after opening are read on the session's next evaluate.
#[cfg(feature = "full")]
pub struct EntelechyFiles {
    pub(crate) files: std::sync::Arc<entelechy_session::Memory>,
}

/// A new, empty set of files. In a page, a file put elsewhere
/// ([`entelechy_files_put_elsewhere`]) is read through `entelechy.fetch`.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_files() -> *mut EntelechyFiles {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let files = entelechy_session::Memory::with_fetch(std::sync::Arc::new(page_fetch))
        .fetching_later(std::sync::Arc::new(page_fetch_later));
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let files = entelechy_session::Memory::default();
    Box::into_raw(Box::new(EntelechyFiles {
        files: std::sync::Arc::new(files),
    }))
}

// In a page, a file kept by the page: `entelechy.fetch` copies up to
// `bytes` of its bytes from byte `from` on to `out` and answers how many,
// or -1.
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn fetch(path: *const u8, path_len: usize, from: usize, out: *mut u8, bytes: usize) -> isize;
}

// In a page, a file kept by the page read off the frames: `fetch_start`
// asks for it and answers a ticket; `fetch_state` answers -2 while it is
// on its way, -1 when it could not be read, else its length;
// `fetch_copy` copies up to `bytes` of it from byte `from` on to `out` and
// answers how many; `fetch_end` lets it go.
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "entelechy")]
unsafe extern "C" {
    fn fetch_start(path: *const u8, path_len: usize) -> u32;
    fn fetch_state(ticket: u32) -> isize;
    fn fetch_copy(ticket: u32, from: usize, out: *mut u8, bytes: usize) -> isize;
    fn fetch_end(ticket: u32);
}

/// A file the page keeps, on its way ([`entelechy_session::Later`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
struct PageLater(Option<u32>);

/// A file the page keeps, in, held by the page until let go
/// ([`entelechy_session::Arrived`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
struct PageArrived {
    ticket: u32,
    len: usize,
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl entelechy_session::Later for PageLater {
    fn poll(&mut self) -> Option<std::io::Result<Box<dyn entelechy_session::Arrived>>> {
        let ticket = self.0?;
        let state = unsafe { fetch_state(ticket) };
        if state == -2 {
            return None;
        }
        self.0 = None;
        if state < 0 {
            unsafe { fetch_end(ticket) };
            return Some(Err(std::io::ErrorKind::NotFound.into()));
        }
        Some(Ok(Box::new(PageArrived {
            ticket,
            len: state as usize,
        })))
    }
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl Drop for PageLater {
    fn drop(&mut self) {
        if let Some(ticket) = self.0 {
            unsafe { fetch_end(ticket) };
        }
    }
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl entelechy_session::Arrived for PageArrived {
    fn len(&self) -> usize {
        self.len
    }

    fn start(&self, bytes: usize) -> Vec<u8> {
        let mut out = vec![0u8; bytes.min(self.len)];
        let got = unsafe { fetch_copy(self.ticket, 0, out.as_mut_ptr(), out.len()) };
        out.truncate(got.max(0) as usize);
        out
    }

    fn words(&self, from: usize) -> (Vec<u32>, usize) {
        // Copied straight into the words: little-endian, as a page is.
        let bytes = self.len.saturating_sub(from);
        let mut words = vec![0u32; bytes.div_ceil(4)];
        let got = unsafe { fetch_copy(self.ticket, from, words.as_mut_ptr().cast::<u8>(), bytes) };
        (words, got.max(0) as usize)
    }
}

#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
impl Drop for PageArrived {
    fn drop(&mut self) {
        unsafe { fetch_end(self.ticket) };
    }
}

/// A file the page keeps, asked for off the frames
/// ([`entelechy_session::FetchLaterFn`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
fn page_fetch_later(path: &Path) -> Box<dyn entelechy_session::Later> {
    let name = path.to_string_lossy();
    Box::new(PageLater(Some(unsafe {
        fetch_start(name.as_ptr(), name.len())
    })))
}

/// A file the page keeps, from byte `from` on into `out`
/// ([`entelechy_session::FetchFn`]).
#[cfg(all(feature = "full", target_arch = "wasm32", target_os = "unknown"))]
fn page_fetch(path: &Path, from: usize, out: &mut [u8]) -> std::io::Result<usize> {
    let name = path.to_string_lossy();
    let got = unsafe { fetch(name.as_ptr(), name.len(), from, out.as_mut_ptr(), out.len()) };
    if got < 0 {
        return Err(std::io::Error::other(format!(
            "the page could not fetch `{name}`"
        )));
    }
    Ok(got as usize)
}

/// Puts a file of `len` bytes at `path` whose bytes the caller keeps: in a
/// page, read through `entelechy.fetch` whenever the file is read, so they
/// are not held twice. Elsewhere such a file cannot be read.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `path` is a
/// NUL-terminated string.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_files_put_elsewhere(
    files: *mut EntelechyFiles,
    path: *const c_char,
    len: usize,
) -> c_int {
    let (Some(files), Some(path)) = (unsafe { files.as_ref() }, unsafe { text(path) }) else {
        return -1;
    };
    files.files.put_elsewhere(Path::new(path), len);
    0
}

/// Puts a file's bytes at `path`, replacing what was there.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `path` is a
/// NUL-terminated string; `data` is NULL when `len` is 0, or points to
/// `len` bytes.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_files_put(
    files: *mut EntelechyFiles,
    path: *const c_char,
    data: *const u8,
    len: usize,
) -> c_int {
    let (Some(files), Some(path)) = (unsafe { files.as_ref() }, unsafe { text(path) }) else {
        return -1;
    };
    let bytes = match (data.is_null(), len) {
        (_, 0) => Vec::new(),
        (true, _) => return -1,
        (false, len) => unsafe { std::slice::from_raw_parts(data, len) }.to_vec(),
    };
    files.files.put(Path::new(path), bytes);
    0
}

/// Releases the caller's hold on a set of files; a session opened on them
/// keeps its own.
///
/// # Safety
/// `files` is NULL or a pointer `entelechy_files` returned, not freed yet.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_files_free(files: *mut EntelechyFiles) {
    if !files.is_null() {
        drop(unsafe { Box::from_raw(files) });
    }
}

/// Opens a scene whose documents are `files`, as `entelechy_open` without the
/// disk.
///
/// # Safety
/// `files` is a pointer `entelechy_files` returned, not freed yet; `scene`
/// and `backend` are NULL or NUL-terminated strings.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_open_files(
    files: *mut EntelechyFiles,
    scene: *const c_char,
    backend: *const c_char,
) -> *mut EntelechySession {
    let Some(files) = (unsafe { files.as_ref() }) else {
        OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string("entelechy_open_files needs files"));
        return std::ptr::null_mut();
    };
    let store: std::sync::Arc<dyn entelechy_session::Store> = files.files.clone();
    unsafe { open(Some(store), scene, backend, std::ptr::null()) }
}

/// Allocates `size` bytes in Entelechy's memory for a caller with no shared
/// allocator (a page, where Entelechy is WebAssembly); NULL on failure.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_alloc(size: usize) -> *mut u8 {
    let Ok(layout) = std::alloc::Layout::from_size_align(size.max(1), 8) else {
        return std::ptr::null_mut();
    };
    unsafe { std::alloc::alloc(layout) }
}

/// Frees what `entelechy_alloc` gave, with the size it was asked for.
///
/// # Safety
/// `pointer` is NULL or what `entelechy_alloc(size)` returned, not freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_free(pointer: *mut u8, size: usize) {
    if let (false, Ok(layout)) = (
        pointer.is_null(),
        std::alloc::Layout::from_size_align(size.max(1), 8),
    ) {
        unsafe { std::alloc::dealloc(pointer, layout) };
    }
}

/// Why the last `entelechy_open` on this thread failed.
#[unsafe(no_mangle)]
pub extern "C" fn entelechy_open_error() -> *const c_char {
    OPEN_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Ends a session, the frame in flight confirmed first, so what it
/// writes to files is written.
///
/// # Safety
/// `session` is NULL or a pointer `entelechy_open` returned, not closed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_close(session: *mut EntelechySession) {
    // A session another call is inside is not freed under it.
    if unsafe { session.as_ref() }.is_some_and(|held| !held.inside.get()) {
        #[cfg_attr(all(target_arch = "wasm32", target_os = "unknown"), allow(unused_mut))]
        let mut closed = unsafe { Box::from_raw(session) };
        // On a page (`wasm32-unknown-unknown`), `entelechy_close` is called
        // synchronously without `WebAssembly.promising`, and bundled saves
        // flush ahead via `entelechy_save_flush`.
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            let _ = closed.held.get_mut().session.confirm();
        }
        drop(closed);
    }
}

/// Why the last call on the session failed, or "".
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_error(session: *const EntelechySession) -> *const c_char {
    match unsafe { enter(session) } {
        Some(session) => session.error.as_ptr(),
        None => EMPTY.as_ptr(),
    }
}

/// Evaluates the scene once under `input`.
///
/// # Safety
/// `session` is a live session; `input` is NULL or points to an `EntelechyInput`.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_evaluate(
    session: *mut EntelechySession,
    input: *const EntelechyInput,
) -> c_int {
    let Some(mut session) = (unsafe { enter(session) }) else {
        return -1;
    };
    let input = unsafe { input.as_ref() }.copied().unwrap_or_default();
    guarded(&mut session, |s| {
        s.clear();
        s.widened.clear();
        s.session.sync();
        // The window: the input's, else the session's, else none.
        let (window, scale) = if input.window[0] > 0.0 && input.window[1] > 0.0 {
            (input.window, input.scale)
        } else {
            s.session.window().unwrap_or(([0.0, 0.0], 1.0))
        };
        let mut state = InputState::default();
        state.pointer = input.pointer;
        state.pointer_down = input.buttons & 1 != 0;
        state.pointer_right = input.buttons & 2 != 0;
        state.pointer_middle = input.buttons & 4 != 0;
        state.wheel = input.wheel;
        for code in 0..256 {
            if (input.keys[code >> 5] >> (code & 31)) & 1 == 1 {
                state.set_key(code as i32, true);
            }
        }
        // A host evaluating on its own keeps no sound device's queue.
        let context = Context {
            time: input.time,
            rate: input.rate,
            queued: 0,
            input: state,
            window,
            scale,
        };
        match s.session.evaluate(&context) {
            Ok(report) => {
                *s.report.borrow_mut() = CString::default();
                s.last_report = Some(report);
                0
            }
            Err(error) => s.fail(error.to_string()),
        }
    })
}

/// The last evaluation's report as JSON.
///
/// # Safety
/// `session` is NULL or a live session.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_report(session: *const EntelechySession) -> *const c_char {
    match unsafe { enter(session) } {
        Some(session) => {
            if session.report.borrow().as_bytes().is_empty()
                && let Some(report) = &session.last_report
            {
                *session.report.borrow_mut() = c_string(
                    &entelechy_protocol::report_json(&session.session, report).to_string(),
                );
            }
            session.report.borrow().as_ptr()
        }
        None => EMPTY.as_ptr(),
    }
}

/// A graph output's Field.
///
/// # Safety
/// `session` is a live session; `name` is NULL or a string; `field` points
/// to an `EntelechyField` to fill.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_output(
    session: *mut EntelechySession,
    name: *const c_char,
    field: *mut EntelechyField,
) -> c_int {
    let (Some(mut session), Some(field)) = (unsafe { enter(session) }, unsafe { field.as_mut() })
    else {
        return -1;
    };
    let name = unsafe { text(name) }.map(str::to_owned);
    guarded(&mut session, |s| {
        s.clear();
        let handle = match s.output(name.as_deref()) {
            Ok(handle) => handle,
            Err(message) => return s.fail(message),
        };
        match s.field(handle, field) {
            Ok(()) => 0,
            Err(message) => s.fail(message),
        }
    })
}

/// Draws a graph output (`output` NULL for the first) on the page's canvas
/// with element id `canvas`, straight from the GPU. Returns 0 when drawn,
/// 1 when there is no display or the output is no picture the device
/// holds, -1 on error.
///
/// # Safety
/// `session` is a live session; `canvas` is a string, `output` NULL or one.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_present(
    session: *mut EntelechySession,
    canvas: *const c_char,
    output: *const c_char,
) -> c_int {
    let Some(mut session) = (unsafe { enter(session) }) else {
        return -1;
    };
    let canvas = unsafe { text(canvas) }.unwrap_or("").to_owned();
    let output = unsafe { text(output) }.map(str::to_owned);
    guarded(&mut session, |s| {
        s.clear();
        match s.present(&canvas, output.as_deref()) {
            Ok(true) => 0,
            Ok(false) => 1,
            Err(message) => s.fail(message),
        }
    })
}

/// A node's port.
///
/// # Safety
/// `session` is a live session; `node` is a string, `port` NULL or one;
/// `field` points to an `EntelechyField` to fill.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_node(
    session: *mut EntelechySession,
    node: *const c_char,
    port: *const c_char,
    field: *mut EntelechyField,
) -> c_int {
    let (Some(mut session), Some(field)) = (unsafe { enter(session) }, unsafe { field.as_mut() })
    else {
        return -1;
    };
    let Some(node) = (unsafe { text(node) }).map(str::to_owned) else {
        return session.fail("entelechy_node needs a node name");
    };
    let port = unsafe { text(port) }.unwrap_or("result").to_owned();
    guarded(&mut session, |s| {
        s.clear();
        let id = entelechy_graph::NodeId(node.clone().into());
        // Outputs let go cold are made again to be read.
        if let Err(error) = s.session.warm(&id, &port) {
            return s.fail(error.to_string());
        }
        let Some(handle) = s.session.cached(&id, &port) else {
            let why = s.session.why_no_value(&id, &port);
            return s.fail(why);
        };
        match s.field(handle, field) {
            Ok(()) => 0,
            Err(message) => s.fail(message),
        }
    })
}

/// Allows the scene a directory beyond its own, as `--allow` does:
/// `file.read=<dir>` or `file.write=<dir>`. Protocol reads and writes are
/// held to the scene's directories and these.
///
/// # Safety
/// `session` is a live session; `allowance` is a NUL-terminated string.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_allow(
    session: *mut EntelechySession,
    allowance: *const c_char,
) -> c_int {
    let Some(mut session) = (unsafe { enter(session) }) else {
        return -1;
    };
    let allowance = unsafe { text(allowance) }.unwrap_or("").to_owned();
    guarded(&mut session, |s| {
        s.clear();
        match entelechy_session::parse_allow(&allowance).and_then(|a| s.session.allow(&a)) {
            Ok(()) => 0,
            Err(error) => s.fail(error),
        }
    })
}

/// One protocol request line; the response line.
///
/// # Safety
/// `session` is a live session; `line` is a NUL-terminated string.
#[cfg(feature = "full")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_request(
    session: *mut EntelechySession,
    line: *const c_char,
) -> *const c_char {
    let Some(mut session) = (unsafe { enter(session) }) else {
        return EMPTY.as_ptr();
    };
    let line = unsafe { text(line) }.unwrap_or("").to_owned();
    let status = guarded(&mut session, |s| {
        s.clear();
        s.widened.clear();
        if s.session.is_bundled() {
            let message = "a bundled session has no source documents";
            s.response = c_string(
                r#"{"error":{"code":"bundled_session","message":"a bundled session has no source documents"}}"#,
            );
            return s.fail(message);
        }
        // Its changes are recorded with origin `entelechy_request`, as `stdin`
        // or `socket 3` are for a served session.
        let before = s.session.act_for(entelechy_session::Origin::Protocol(
            "entelechy_request".into(),
        ));
        let (lw, lh, lscale) = s.last_view;
        let view = entelechy_stage::View {
            window: [lw, lh],
            scale: lscale,
            rate: 0.0,
            queued: s.queued,
        };
        let displayed = s.shown.map(|(picture, _)| picture);
        let t0 = entelechy_kernel::clock::now();
        let (response, _quit) = entelechy_protocol::respond_line_with_play(
            &mut s.session,
            &mut s.play,
            view,
            displayed,
            &line,
        );
        let elapsed_ms = entelechy_kernel::clock::since(t0).as_secs_f32() * 1000.0;
        s.session.act_for(before);
        if let Some(shell) = s.shell.as_mut() {
            let op_name = entelechy_protocol::parse_request(&line)
                .ok()
                .and_then(|(_, req)| req.get("op").and_then(|v| v.as_str()).map(str::to_owned))
                .unwrap_or_else(|| "raw".to_owned());
            shell.bridge.record_protocol_event(
                1,
                "entelechy_request",
                &op_name,
                &line,
                &response,
                elapsed_ms,
            );
            shell.play.wake();
        }
        s.play.wake();
        s.response = c_string(&response);
        0
    });
    if status < 0 && session.response.as_bytes().is_empty() {
        let msg = session.error.to_string_lossy();
        let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
        session.response = c_string(&format!(r#"{{"error":{{"message":"{escaped}"}}}}"#));
    }
    session.response.as_ptr()
}

/// Registers a statically linked ahead-of-time (AOT) kernel table symbol
/// (`entelechy_aot_registry`, emitted by `entelechy-export --aot` / `.o`) so
/// W^X-restricted hosts such as iOS execute precompiled native + SIMD Kernels
/// with zero runtime JIT. Returns the number of registered Kernels (`>= 0`),
/// or `-1` with `entelechy_open_error()` set on invalid table or ABI mismatch.
///
/// # Safety
/// `table` must point to a live `AotTable` whose code pointers remain mapped
/// and executable for the lifetime of the process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_register_aot_table(table: *const core::ffi::c_void) -> c_int {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            entelechy_jit::aot::register_aot_table(table as *const entelechy_jit::aot::AotTable)
        }));
        match result {
            Ok(Ok(count)) => count.min(c_int::MAX as usize) as c_int,
            Ok(Err(msg)) => {
                OPEN_ERROR.with(|slot| *slot.borrow_mut() = c_string(&msg));
                -1
            }
            Err(_) => {
                OPEN_ERROR.with(|slot| {
                    *slot.borrow_mut() = c_string("panic while registering AOT table");
                });
                -1
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = table;
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Corrupt bundle bytes are refused without panic and leave their
    /// reason in `entelechy_open_error`.
    #[test]
    fn corrupt_bundle_is_refused() {
        let bad = b"not a bundle";
        let jit = CString::new("jit").unwrap();
        let session = unsafe { entelechy_open_bundle(bad.as_ptr(), bad.len(), jit.as_ptr()) };
        assert!(session.is_null());
        let why = unsafe { CStr::from_ptr(entelechy_open_error()) }.to_string_lossy();
        assert!(!why.is_empty());

        let owned = entelechy_alloc(bad.len());
        assert!(!owned.is_null());
        unsafe { std::ptr::copy_nonoverlapping(bad.as_ptr(), owned, bad.len()) };
        let session = unsafe { entelechy_open_bundle_owned(owned, bad.len(), jit.as_ptr()) };
        assert!(session.is_null());
    }

    /// A call made while another is inside is refused as a NULL session's
    /// is, and the session serves again once the first leaves.
    #[cfg(feature = "full")]
    #[test]
    fn a_call_while_another_is_inside_is_refused() {
        let dir = std::env::temp_dir().join(format!("entelechy-ffi-inside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("scene.esn"),
            "node fill: kernel { requires { field.write; } output result: Image; domain = vec2(4, 4); compute { return vec4(0.5, 0.5, 0.5, 1.0); } }\noutput result <- fill.result;\n",
        )
        .unwrap();
        let scene = CString::new(dir.join("scene.esn").to_str().unwrap()).unwrap();
        let cpu = CString::new("cpu").unwrap();
        let session = unsafe { entelechy_open(scene.as_ptr(), cpu.as_ptr(), std::ptr::null()) };
        assert!(!session.is_null());
        let status = CString::new(r#"{"op":"status"}"#).unwrap();
        {
            let _inside = unsafe { enter(session) }.expect("the first call enters");
            assert!(unsafe { enter(session) }.is_none());
            assert_eq!(unsafe { entelechy_evaluate(session, std::ptr::null()) }, -1);
            let answer = unsafe { CStr::from_ptr(entelechy_request(session, status.as_ptr())) };
            assert!(answer.to_bytes().is_empty());
            // Read-only loading status and backend stay readable while a turn is suspended.
            let backend = unsafe { CStr::from_ptr(entelechy_play_backend(session)) };
            assert_eq!(backend.to_str().unwrap(), "cpu");
            let mut progress = -1.0f32;
            let detail = unsafe { CStr::from_ptr(entelechy_play_loading(session, &mut progress)) };
            assert!((0.0..=1.0).contains(&progress), "progress={progress}");
            assert!(!detail.to_bytes().is_empty());
            // Not freed under the call inside it.
            unsafe { entelechy_close(session) };
        }
        assert_eq!(unsafe { entelechy_evaluate(session, std::ptr::null()) }, 0);
        let answer = unsafe { CStr::from_ptr(entelechy_request(session, status.as_ptr())) };
        assert!(answer.to_string_lossy().contains("\"ok\""));
        unsafe { entelechy_close(session) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A narrow Field's widened words stay until the next evaluate, as
    /// the header says, however many other Fields are read meanwhile.
    #[cfg(feature = "full")]
    #[test]
    fn widened_words_outlive_other_reads() {
        let dir =
            std::env::temp_dir().join(format!("entelechy-ffi-widened-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let node = |name: &str, value: i32| {
            format!(
                "node {name}: kernel {{ requires {{ field.write; }} output result: Rows<Int as u8>; domain = 4096; compute {{ return {value}; }} }}\n"
            )
        };
        let text = format!(
            "{}{}output a <- a.result;\noutput b <- b.result;\n",
            node("a", 1),
            node("b", 2)
        );
        std::fs::write(dir.join("scene.esn"), text).unwrap();
        let scene = CString::new(dir.join("scene.esn").to_str().unwrap()).unwrap();
        let cpu = CString::new("cpu").unwrap();
        let session = unsafe { entelechy_open(scene.as_ptr(), cpu.as_ptr(), std::ptr::null()) };
        assert!(!session.is_null());
        assert_eq!(unsafe { entelechy_evaluate(session, std::ptr::null()) }, 0);
        let empty = || EntelechyField {
            words: std::ptr::null(),
            width: 0,
            height: 0,
            depth: 0,
            count: 0,
            stride: 0,
            shape: 0,
            pixels: 0,
            schema: std::ptr::null(),
        };
        let (name_a, name_b) = (CString::new("a").unwrap(), CString::new("b").unwrap());
        let mut a = empty();
        assert_eq!(
            unsafe { entelechy_output(session, name_a.as_ptr(), &mut a) },
            0
        );
        for _ in 0..4 {
            let mut b = empty();
            assert_eq!(
                unsafe { entelechy_output(session, name_b.as_ptr(), &mut b) },
                0
            );
        }
        // Read through the pointer the first call gave.
        let words = unsafe { std::slice::from_raw_parts(a.words, a.count as usize) };
        assert!(words.iter().all(|word| *word == 1), "{:?}", &words[..8]);
        unsafe { entelechy_close(session) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "full")]
    #[test]
    fn bundled_saves_round_trip_through_c_abi() {
        let dir = std::env::temp_dir().join(format!("entelechy-ffi-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scene_path = dir.join("scene.esn");
        std::fs::write(
            &scene_path,
            "kernel s.fresh@1 { requires { field.write; } output result: Rows<Int>; compute { return 5; } }\n\
             kernel s.step@1 { requires { field.read; field.write; } input last: Rows<Int>; output result: Rows<Int>; compute { return at(last, 0) + 1; } }\n\
             kernel s.pic@1 { requires { field.read; field.write; } input v: Rows<Int>; output result: Image; compute { return vec4(float(at(v, 0)) / 100.0, 0.0, 0.0, 1.0); } }\n\
             input saved: Rows<Int> = \"save.field\" else fresh.result;\n\
             node fresh: s.fresh@1 { domain = 1; }\n\
             node step: s.step@1 { last <~ step.result from saved; domain = 1; }\n\
             node pic: s.pic@1 { v <- step.result; domain = vec2(2, 2); }\n\
             output picture <- pic.result;\n\
             output kept <- step.result to \"save.field\";\n",
        )
        .unwrap();

        let built = entelechy_session::Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut docs = entelechy_session::Session::open_with(&scene_path, None, built.runtime);
        docs.start_from_nothing_saved();
        docs.sync();
        let bundle_bytes = docs
            .bundle_with_fonts(|_, _, _| unreachable!())
            .unwrap()
            .encode();

        let jit = CString::new("jit").unwrap();
        let s1 = unsafe {
            entelechy_open_bundle(bundle_bytes.as_ptr(), bundle_bytes.len(), jit.as_ptr())
        };
        assert!(!s1.is_null());
        let slot_ptr = unsafe { entelechy_save_slot(s1, 0) };
        assert!(!slot_ptr.is_null());
        let slot_name = unsafe { CStr::from_ptr(slot_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(slot_name, "save.field");
        assert!(unsafe { entelechy_save_slot(s1, 1) }.is_null());

        assert_eq!(unsafe { entelechy_play_frame(s1, 16.0, 16.0, 1.0, 0.0) }, 0);
        assert_eq!(unsafe { entelechy_save_flush(s1) }, 0);
        let mut save_len = 0usize;
        let save_ptr = unsafe { entelechy_save_take(s1, 0, &mut save_len) };
        assert!(!save_ptr.is_null() && save_len > 0);
        let saved = unsafe { std::slice::from_raw_parts(save_ptr, save_len) }.to_vec();
        unsafe { entelechy_close(s1) };

        let s2 = unsafe {
            entelechy_open_bundle(bundle_bytes.as_ptr(), bundle_bytes.len(), jit.as_ptr())
        };
        assert!(!s2.is_null());
        let slot_c = CString::new("save.field").unwrap();
        assert_eq!(
            unsafe { entelechy_save_load(s2, slot_c.as_ptr(), saved.as_ptr(), saved.len()) },
            0
        );
        assert_eq!(unsafe { entelechy_play_frame(s2, 16.0, 16.0, 1.0, 0.0) }, 0);
        let mut out = EntelechyField {
            words: std::ptr::null(),
            width: 0,
            height: 0,
            depth: 0,
            count: 0,
            stride: 0,
            shape: 0,
            pixels: 0,
            schema: std::ptr::null(),
        };
        let kept_c = CString::new("kept").unwrap();
        assert_eq!(
            unsafe { entelechy_output(s2, kept_c.as_ptr(), &mut out) },
            0
        );
        assert_eq!(unsafe { *out.words } as i32, 7);
        unsafe { entelechy_close(s2) };

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "full")]
    #[test]
    fn pq_capsule_verifies_sandboxes_and_reports_trust_through_c_abi() {
        let mem = std::sync::Arc::new(entelechy_session::Memory::default());
        let root = std::path::PathBuf::from("/virtual/ffi_pq/scene.esn");
        let kernel = std::path::PathBuf::from("/virtual/ffi_pq/kernels/k.ent");
        entelechy_session::Store::write(
            mem.as_ref(),
            &kernel,
            br#"kernel ffipq.k@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.2, 0.4, 0.8, 1.0); }
}
"#,
        )
        .unwrap();
        entelechy_session::Store::write(
            mem.as_ref(),
            &root,
            b"use \"kernels/k.ent\";\nnode n: ffipq.k@1 { domain = vec2(4, 4); }\noutput picture <- n.result;\n",
        )
        .unwrap();

        let built = entelechy_session::Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut docs = entelechy_session::Session::open_in(mem, &root, None, built.runtime);
        let _ = docs.sync();
        let kp = entelechy_session::pq::PqKeyPair::from_seed(
            entelechy_session::pq::SuiteId::MlDsa65,
            &[0x5a; 48],
        );
        let wire = docs
            .pack_capsule(Some("FFI PQ World"), None, true, true, Vec::new(), &kp)
            .unwrap()
            .encode();
        let raw_bundle = docs.bundle_default_fonts().unwrap().encode();

        let jit = CString::new("jit").unwrap();

        // 1. Valid `.entc` opens via `entelechy_open_capsule`, reports JSON trust + IR proof,
        //    and evaluates a frame cleanly.
        let s = unsafe { entelechy_open_capsule(wire.as_ptr(), wire.len(), jit.as_ptr()) };
        assert!(!s.is_null(), "{}", unsafe {
            CStr::from_ptr(entelechy_open_error()).to_string_lossy()
        });
        let trust_ptr = unsafe { entelechy_capsule_trust_json(s) };
        assert!(!trust_ptr.is_null());
        let trust_json = unsafe { CStr::from_ptr(trust_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        assert!(
            trust_json.contains("\"suite\":\"ml-dsa-65\""),
            "{trust_json}"
        );
        assert!(
            trust_json.contains("\"standard\":\"NIST FIPS 204\""),
            "{trust_json}"
        );
        assert!(
            trust_json.contains("\"title\":\"FFI PQ World\""),
            "{trust_json}"
        );
        assert!(trust_json.contains("\"sandboxed\":true"), "{trust_json}");
        assert!(trust_json.contains("\"proof_count\":1"), "{trust_json}");
        assert!(trust_json.contains("\"packages\":[]"), "{trust_json}");
        assert!(
            trust_json.contains("ir-interval-certificate"),
            "{trust_json}"
        );
        assert_eq!(unsafe { entelechy_play_frame(s, 16.0, 16.0, 1.0, 0.0) }, 0);
        unsafe { entelechy_close(s) };

        // 2. Owned allocation path (`entelechy_open_capsule_owned`) works and frees buffer.
        let owned_buf = entelechy_alloc(wire.len());
        assert!(!owned_buf.is_null());
        unsafe { std::ptr::copy_nonoverlapping(wire.as_ptr(), owned_buf, wire.len()) };
        let s_owned = unsafe { entelechy_open_capsule_owned(owned_buf, wire.len(), jit.as_ptr()) };
        assert!(!s_owned.is_null());
        assert!(!unsafe { entelechy_capsule_trust_json(s_owned) }.is_null());
        unsafe { entelechy_close(s_owned) };

        // 3. `entelechy_open_bundle` transparently verifies `.entc` and returns NULL trust on raw bundle.
        let s_via_bundle =
            unsafe { entelechy_open_bundle(wire.as_ptr(), wire.len(), jit.as_ptr()) };
        assert!(!s_via_bundle.is_null());
        assert!(!unsafe { entelechy_capsule_trust_json(s_via_bundle) }.is_null());
        unsafe { entelechy_close(s_via_bundle) };

        let s_raw =
            unsafe { entelechy_open_bundle(raw_bundle.as_ptr(), raw_bundle.len(), jit.as_ptr()) };
        assert!(!s_raw.is_null());
        assert!(unsafe { entelechy_capsule_trust_json(s_raw) }.is_null());
        unsafe { entelechy_close(s_raw) };

        // 4. `entelechy_open_capsule` refuses raw unsigned bundle bytes.
        let bad_raw =
            unsafe { entelechy_open_capsule(raw_bundle.as_ptr(), raw_bundle.len(), jit.as_ptr()) };
        assert!(bad_raw.is_null());

        // 5. A 1-bit tamper in the `.entc` capsule is rejected by PQ verification.
        let mut tampered = wire.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x01;
        let bad_tamper =
            unsafe { entelechy_open_capsule(tampered.as_ptr(), tampered.len(), jit.as_ptr()) };
        assert!(bad_tamper.is_null());

        // 6. A signed capsule requesting `clipboard.read` is rejected by zero-trust sandbox.
        let mut clip_bundle = docs.bundle_default_fonts().unwrap();
        clip_bundle
            .feeds
            .push(("clip_in".into(), "clipboard".into()));
        let clip_wire = entelechy_session::capsule::Capsule::pack_and_sign(
            clip_bundle,
            "Clipboard Probe".into(),
            None,
            Vec::new(),
            Vec::new(),
            &kp,
        )
        .unwrap()
        .encode();
        let bad_clip =
            unsafe { entelechy_open_capsule(clip_wire.as_ptr(), clip_wire.len(), jit.as_ptr()) };
        assert!(bad_clip.is_null());
        let err_msg = unsafe { CStr::from_ptr(entelechy_open_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(err_msg.contains("clipboard.read"), "{err_msg}");
    }

    #[test]
    fn pq_identity_signing_keyfile_and_pack_verify_roundtrip_through_c_abi() {
        let suite = CString::new("ml-dsa-65").unwrap();
        let seed = [0x3Cu8; 48];

        // 1. Deterministic public key derivation matches PqKeyPair::from_seed.
        let expected_kp = entelechy_session::pq::PqKeyPair::from_seed(
            entelechy_session::pq::SuiteId::MlDsa65,
            &seed,
        );
        let pub_ptr =
            unsafe { entelechy_pq_derive_pubkey(suite.as_ptr(), seed.as_ptr(), seed.len()) };
        assert!(!pub_ptr.is_null());
        let pub_json = unsafe { CStr::from_ptr(pub_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        assert!(
            pub_json.contains(&expected_kp.public.fingerprint()),
            "{pub_json}"
        );
        assert!(
            pub_json.contains(&expected_kp.public.encode_text()),
            "{pub_json}"
        );

        // 2. Keyfile export round-trips cleanly through CLI PqKeyPair::decode_keyfile.
        let kf_ptr =
            unsafe { entelechy_pq_export_keyfile(suite.as_ptr(), seed.as_ptr(), seed.len()) };
        assert!(!kf_ptr.is_null());
        let kf_text = unsafe { CStr::from_ptr(kf_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        let decoded_kp = entelechy_session::pq::PqKeyPair::decode_keyfile(&kf_text).unwrap();
        assert_eq!(decoded_kp.public, expected_kp.public);
        assert_eq!(decoded_kp.secret, expected_kp.secret);

        // 3. Challenge signing and verification (plus tamper rejection).
        let msg = b"entelechy:pq-auth:v1|zkc_test123|login|fynn";
        let ctx = b"entelechy.auth.v1";
        let sig_ptr = unsafe {
            entelechy_pq_sign_message(
                suite.as_ptr(),
                seed.as_ptr(),
                seed.len(),
                msg.as_ptr(),
                msg.len(),
                ctx.as_ptr(),
                ctx.len(),
            )
        };
        assert!(!sig_ptr.is_null());
        let sig_json = unsafe { CStr::from_ptr(sig_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        let sig_marker = "\"signature_hex\":\"";
        let start = sig_json.find(sig_marker).unwrap() + sig_marker.len();
        let end = sig_json[start..].find('"').unwrap() + start;
        let sig_hex = CString::new(&sig_json[start..end]).unwrap();
        let pk_c = CString::new(expected_kp.public.encode_text()).unwrap();
        assert_eq!(
            unsafe {
                entelechy_pq_verify_message(
                    pk_c.as_ptr(),
                    msg.as_ptr(),
                    msg.len(),
                    ctx.as_ptr(),
                    ctx.len(),
                    sig_hex.as_ptr(),
                )
            },
            1
        );
        let tampered_msg = b"entelechy:pq-auth:v1|zkc_test123|login|evil";
        assert_eq!(
            unsafe {
                entelechy_pq_verify_message(
                    pk_c.as_ptr(),
                    tampered_msg.as_ptr(),
                    tampered_msg.len(),
                    ctx.as_ptr(),
                    ctx.len(),
                    sig_hex.as_ptr(),
                )
            },
            0
        );

        // 4. Pack a live session into a signed `.entc` capsule and statically verify it.
        let files = entelechy_files();
        let k_path = CString::new("work/kernels/k.ent").unwrap();
        let k_src = br#"kernel ffipack.k@1 {
    requires { field.write; }
    output result: Image;
    compute { return vec4(0.25, 0.5, 0.75, 1.0); }
}
"#;
        let s_path = CString::new("work/scene.esn").unwrap();
        let s_src = b"use \"kernels/k.ent\";\nnode n: ffipack.k@1 { domain = vec2(8, 8); }\noutput picture <- n.result;\n";
        assert_eq!(
            unsafe { entelechy_files_put(files, k_path.as_ptr(), k_src.as_ptr(), k_src.len()) },
            0
        );
        assert_eq!(
            unsafe { entelechy_files_put(files, s_path.as_ptr(), s_src.as_ptr(), s_src.len()) },
            0
        );
        let jit = CString::new("jit").unwrap();
        let sess = unsafe { entelechy_open_files(files, s_path.as_ptr(), jit.as_ptr()) };
        assert!(!sess.is_null());
        unsafe { entelechy_files_free(files) };

        let title = CString::new("Live Packed World").unwrap();
        let mut cap_len: usize = 0;
        let cap_ptr = unsafe {
            entelechy_pack_capsule(
                sess,
                suite.as_ptr(),
                seed.as_ptr(),
                seed.len(),
                title.as_ptr(),
                std::ptr::null(),
                1,
                &mut cap_len,
            )
        };
        assert!(!cap_ptr.is_null());
        assert!(cap_len > 128);
        let cap_bytes = unsafe { std::slice::from_raw_parts(cap_ptr, cap_len) }.to_vec();

        // 5. Two-phase prepare -> client-side digest sign -> seal must be bit-identical
        //    to one-shot `entelechy_pack_capsule`.
        let pubkey_c = CString::new(expected_kp.public.encode_text()).unwrap();
        let mut unsigned_len: usize = 0;
        let unsigned_ptr = unsafe {
            entelechy_prepare_capsule(
                sess,
                pubkey_c.as_ptr(),
                title.as_ptr(),
                std::ptr::null(),
                1,
                &mut unsigned_len,
            )
        };
        assert!(!unsigned_ptr.is_null());
        assert!(unsigned_len > 128);
        let unsigned_bytes =
            unsafe { std::slice::from_raw_parts(unsigned_ptr, unsigned_len) }.to_vec();
        let meta_ptr = entelechy_prepare_capsule_meta();
        assert!(!meta_ptr.is_null());
        let meta_json = unsafe { CStr::from_ptr(meta_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        let digest_marker = "\"signing_digest\":\"";
        let d_start = meta_json.find(digest_marker).unwrap() + digest_marker.len();
        let digest_hex = &meta_json[d_start..d_start + 64];
        let digest_bytes = entelechy_session::pq::decode_hex(digest_hex).unwrap();
        assert_eq!(digest_bytes.len(), 32);

        let cap_ctx = entelechy_session::capsule::CAPSULE_SIGN_CTX;
        let sig_ptr = unsafe {
            entelechy_pq_sign_message(
                suite.as_ptr(),
                seed.as_ptr(),
                seed.len(),
                digest_bytes.as_ptr(),
                digest_bytes.len(),
                cap_ctx.as_ptr(),
                cap_ctx.len(),
            )
        };
        assert!(!sig_ptr.is_null());
        let sig_json = unsafe { CStr::from_ptr(sig_ptr) }.to_str().unwrap();
        let s_marker = "\"signature_hex\":\"";
        let s_start = sig_json.find(s_marker).unwrap() + s_marker.len();
        let s_end = sig_json[s_start..].find('"').unwrap() + s_start;
        let sig_bytes = entelechy_session::pq::decode_hex(&sig_json[s_start..s_end]).unwrap();

        let mut sealed_len: usize = 0;
        let sealed_ptr = unsafe {
            entelechy_seal_capsule(
                unsigned_bytes.as_ptr(),
                unsigned_bytes.len(),
                sig_bytes.as_ptr(),
                sig_bytes.len(),
                &mut sealed_len,
            )
        };
        assert!(!sealed_ptr.is_null());
        let sealed_bytes = unsafe { std::slice::from_raw_parts(sealed_ptr, sealed_len) }.to_vec();
        assert_eq!(sealed_bytes, cap_bytes);

        // Tampered signature or double-sealing is rejected.
        let mut bad_sig = sig_bytes.clone();
        bad_sig[0] ^= 0xff;
        let mut bad_len: usize = 0;
        assert!(
            unsafe {
                entelechy_seal_capsule(
                    unsigned_bytes.as_ptr(),
                    unsigned_bytes.len(),
                    bad_sig.as_ptr(),
                    bad_sig.len(),
                    &mut bad_len,
                )
            }
            .is_null()
        );
        assert!(
            unsafe {
                entelechy_seal_capsule(
                    sealed_bytes.as_ptr(),
                    sealed_bytes.len(),
                    sig_bytes.as_ptr(),
                    sig_bytes.len(),
                    &mut bad_len,
                )
            }
            .is_null()
        );
        unsafe { entelechy_close(sess) };

        let v_ptr = unsafe { entelechy_verify_capsule_json(cap_bytes.as_ptr(), cap_bytes.len()) };
        assert!(!v_ptr.is_null());
        let v_json = unsafe { CStr::from_ptr(v_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        assert!(v_json.contains("\"zero_trust_ok\":true"), "{v_json}");
        assert!(v_json.contains("\"forkable\":true"), "{v_json}");
        assert!(
            v_json.contains(&expected_kp.public.fingerprint()),
            "{v_json}"
        );
        assert!(
            v_json.contains(&expected_kp.public.encode_text()),
            "{v_json}"
        );

        let mut bad_cap = cap_bytes;
        let mid = bad_cap.len() / 2;
        bad_cap[mid] ^= 0x01;
        assert!(
            unsafe { entelechy_verify_capsule_json(bad_cap.as_ptr(), bad_cap.len()) }.is_null()
        );
    }

    /// Multiverse Stage renders distinct parallel universe tiles through the
    /// standard `entelechy_play_frame` + `entelechy_play_pixels` path, switches
    /// focus on tile click, and serves live window `attention` over `entelechy_request`.
    #[cfg(feature = "full")]
    #[test]
    fn multiverse_stage_renders_tiles_and_focuses_on_click() {
        let files = entelechy_files();
        let s_path = CString::new("work/scene.esn").unwrap();
        let s_src = br#"param hue: Float = 0.0;
kernel stage_paint@1 {
    requires { field.write; }
    param hue: Float = 0.0;
    output result: Image;
    compute {
        if hue > 0.5 {
            return vec4(0.1, 0.2, 0.95, 1.0);
        }
        return vec4(0.95, 0.2, 0.1, 1.0);
    }
}
node paint: stage_paint@1 {
    domain = vec2(32, 32);
    hue = hue;
}
output picture <- paint.result;
"#;
        assert_eq!(
            unsafe { entelechy_files_put(files, s_path.as_ptr(), s_src.as_ptr(), s_src.len()) },
            0
        );
        let cpu = CString::new("cpu").unwrap();
        let sess = unsafe { entelechy_open_files(files, s_path.as_ptr(), cpu.as_ptr()) };
        assert!(!sess.is_null());
        unsafe { entelechy_files_free(files) };

        let req = |line: &str| -> String {
            let c = CString::new(line).unwrap();
            let ptr = unsafe { entelechy_request(sess, c.as_ptr()) };
            unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned()
        };

        // Fork a blue universe alongside red `main` and mount both on the split-screen stage.
        let forked = req(
            r#"{"op":"universe","action":"fork","name":"blue","params":{"hue":1.0},"stage":true}"#,
        );
        assert!(forked.contains("\"ok\""), "{forked}");
        let staged = req(r#"{"op":"universe","action":"stage","enabled":true}"#);
        assert!(staged.contains("\"active\":true"), "{staged}");

        // Render a 2x1 split-screen stage frame and read pixels.
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 160.0, 80.0, 1.0, 0.0) },
            0
        );
        let ptr = unsafe { entelechy_play_pixels(sess, 160, 80) };
        assert!(!ptr.is_null());
        let buf = unsafe { std::slice::from_raw_parts(ptr, 160 * 80) };
        let left_px = buf[40 * 160 + 40];
        let right_px = buf[40 * 160 + 120];
        let (lr, lb) = ((left_px >> 16) & 255, left_px & 255);
        let (rr, rb) = ((right_px >> 16) & 255, right_px & 255);
        assert!(
            lr > 200 && lb < 60,
            "left tile should be red: 0x{left_px:06x}"
        );
        assert!(
            rb > 200 && rr < 60,
            "right tile should be blue: 0x{right_px:06x}"
        );

        // Clicking inside the right tile focuses `blue`.
        unsafe {
            entelechy_play_pointer(sess, 120.0, 40.0);
            entelechy_play_button(sess, 0, 1);
            entelechy_play_button(sess, 0, 0);
        }
        let status = req(r#"{"op":"universe","action":"status"}"#);
        assert!(
            status.contains("\"focused_branch\":\"blue\""),
            "clicking right tile should focus blue: {status}"
        );

        // Negative or non-finite coordinates outside the window must never saturate to (0, 0) and steal focus.
        unsafe {
            entelechy_play_pointer(sess, -10.0, -10.0);
            entelechy_play_button(sess, 0, 1);
            entelechy_play_button(sess, 0, 0);
        }
        let status_neg = req(r#"{"op":"universe","action":"status"}"#);
        assert!(
            status_neg.contains("\"focused_branch\":\"blue\""),
            "negative pointer coordinates must not focus tile 0: {status_neg}"
        );

        // Live window attention reports the live browser/FFI pointer & universe context.
        let att = req(r#"{"op":"attention","probe":true}"#);
        assert!(att.contains("\"window\":true"), "{att}");
        assert!(att.contains("\"universe\":\"blue\""), "{att}");

        unsafe { entelechy_close(sess) };
    }

    #[cfg(feature = "full")]
    #[test]
    fn shell_attaches_renders_routes_protocol_and_detaches_over_ffi() {
        let target_files = entelechy_files();
        let target_path = CString::new("/world/scene.esn").unwrap();
        let target_scene = r#"
param gain: Float = 0.25;
node main: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = window();
    compute { return vec4(gain, 0.0, 0.0, 1.0); }
}
output result <- main.result;
"#;
        unsafe {
            assert_eq!(
                entelechy_files_put(
                    target_files,
                    target_path.as_ptr(),
                    target_scene.as_ptr(),
                    target_scene.len(),
                ),
                0
            );
        }
        let backend = CString::new("cpu").unwrap();
        let sess =
            unsafe { entelechy_open_files(target_files, target_path.as_ptr(), backend.as_ptr()) };
        assert!(!sess.is_null(), "open target scene over FFI failed");

        // Before attaching a Shell, target renders pure red at gain=0.25 (~64).
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            0
        );
        let px_before = unsafe { entelechy_play_pixels(sess, 16, 16) };
        assert!(!px_before.is_null());
        let p0 = unsafe { std::slice::from_raw_parts(px_before, 16 * 16) }[0];
        let (r0, g0, b0) = ((p0 >> 16) & 255, (p0 >> 8) & 255, p0 & 255);
        assert!(
            r0 > 40 && r0 < 100 && g0 == 0 && b0 == 0,
            "before shell: 0x{p0:06x}"
        );
        assert_eq!(unsafe { entelechy_shell_active(sess) }, 0);

        // Attach a self-hosted Shell over the live session's shared Warm backend:
        // it tints `= stage` green (+0.5), emits cursor hint 4 (`ew-resize`),
        // and sends `{"id":1,"op":"param","name":"gain","value":0.85}` over `to protocol`.
        let shell_files = entelechy_files();
        let shell_path = CString::new("/shell/scene.esn").unwrap();
        let shell_scene = r#"
input world: Image = stage;
input cmd_text: Rows<Int> = text "{\"id\":1,\"op\":\"param\",\"name\":\"gain\",\"value\":0.85}";

node view: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    output result: Image;
    domain = window();
    compute {
        let c = sample(world);
        return vec4(c.r, 0.5, 0.25, 1.0);
    }
}

node route: kernel {
    requires { field.write; }
    output result: Rows<Float>;
    domain = 7;
    compute {
        let i = element();
        if i == 0 { return 1.0; }
        if i == 6 { return 4.0; }
        return 0.0;
    }
}

node cmd: kernel {
    requires { field.read; field.write; }
    input src: Rows<Int> <- cmd_text;
    output result: Rows<Int>;
    domain = count(src);
    compute { return at(src, element()); }
}

output result <- view.result;
output stage_route <- route.result to stage;
output proto_cmd <- cmd.result to protocol;
"#;
        unsafe {
            assert_eq!(
                entelechy_files_put(
                    shell_files,
                    shell_path.as_ptr(),
                    shell_scene.as_ptr(),
                    shell_scene.len(),
                ),
                0
            );
            // Invalid NULL or empty scene path must fail cleanly and populate `entelechy_error()`.
            assert_eq!(
                entelechy_shell_attach(sess, shell_files, std::ptr::null()),
                -1
            );
            assert!(
                !CStr::from_ptr(entelechy_error(sess)).to_bytes().is_empty(),
                "NULL scene path must populate entelechy_error()"
            );
            let empty_scene = CString::new("").unwrap();
            assert_eq!(
                entelechy_shell_attach(sess, shell_files, empty_scene.as_ptr()),
                -1
            );
            assert!(
                !CStr::from_ptr(entelechy_error(sess)).to_bytes().is_empty(),
                "empty scene path must populate entelechy_error()"
            );
            assert_eq!(
                entelechy_shell_attach(sess, shell_files, shell_path.as_ptr()),
                0,
                "attach shell failed: {:?}",
                CStr::from_ptr(entelechy_error(sess))
            );
        }
        assert_eq!(unsafe { entelechy_shell_active(sess) }, 1);
        assert_eq!(
            unsafe { entelechy_play_resting(sess) },
            0,
            "newly attached shell has not rendered its initial frame yet"
        );

        // Frame 1: Shell composites green=0.5 & blue=0.25 over stage, sets cursor=4,
        // and executes `to protocol` mutating `gain` -> 0.85.
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            0
        );
        let said = unsafe { CStr::from_ptr(entelechy_play_said(sess)) }
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            unsafe { entelechy_shell_cursor(sess) },
            4,
            "shell cursor mismatch (said: {said})"
        );
        let px_shell1 = unsafe { entelechy_play_pixels(sess, 16, 16) };
        assert!(!px_shell1.is_null());
        let p1 = unsafe { std::slice::from_raw_parts(px_shell1, 16 * 16) }[0];
        let (r1, g1, b1) = ((p1 >> 16) & 255, (p1 >> 8) & 255, p1 & 255);
        assert!(
            g1 > 100 && b1 > 40 && r1 > 40,
            "frame 1 shell composite: 0x{p1:06x}"
        );

        // Frame 2: Target re-evaluates with `gain = 0.85`, flowing zero-copy into `= stage`.
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            0
        );
        let px_shell2 = unsafe { entelechy_play_pixels(sess, 16, 16) };
        assert!(!px_shell2.is_null());
        let p2 = unsafe { std::slice::from_raw_parts(px_shell2, 16 * 16) }[0];
        let r2 = (p2 >> 16) & 255;
        assert!(
            r2 > 200,
            "target gain=0.85 should flow into shell stage: 0x{p2:06x}"
        );

        // Frame 3 settles the pure target & Shell to true 0 Hz idle rest.
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            0
        );
        assert_eq!(
            unsafe { entelechy_play_resting(sess) },
            1,
            "pure target and settled shell must reach 0 Hz idle rest"
        );
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            1,
            "idle frame with active resting shell must return Wait (1), not busy-loop"
        );

        // Moving pointer wakes ONLY the capturing Shell, renders one frame, and settles back to 0 Hz.
        unsafe { entelechy_play_pointer(sess, 8.0, 8.0) };
        assert_eq!(
            unsafe { entelechy_play_resting(sess) },
            0,
            "pointer motion must wake the active shell from rest"
        );
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            0
        );
        assert_eq!(unsafe { entelechy_play_resting(sess) }, 1);
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 16.0, 16.0, 1.0, 0.0) },
            1
        );

        // Window resize wakes the Shell cleanly from rest.
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 24.0, 24.0, 1.0, 0.0) },
            0
        );

        // External `entelechy_request` supports unified window `pause` & `preview`,
        // and feeds the mounted Shell's `proto_log`.
        let preview_req = CString::new(r#"{"id":7,"op":"preview","node":"main"}"#).unwrap();
        let preview_ans = unsafe {
            CStr::from_ptr(entelechy_request(sess, preview_req.as_ptr()))
                .to_string_lossy()
                .into_owned()
        };
        assert!(preview_ans.contains(r#""preview":"main""#), "{preview_ans}");

        // Pressing and releasing F12 toggles Shell off and resets cursor hint to 0.
        let f12 = CString::new("F12").unwrap();
        assert_eq!(unsafe { entelechy_play_key(sess, f12.as_ptr(), 1) }, 0);
        assert_eq!(unsafe { entelechy_play_key(sess, f12.as_ptr(), 0) }, 0);
        assert_eq!(unsafe { entelechy_shell_active(sess) }, 0);
        assert_eq!(unsafe { entelechy_shell_cursor(sess) }, 0);

        // Re-enabling via `entelechy_shell_set_active` and detaching works cleanly.
        assert_eq!(unsafe { entelechy_shell_set_active(sess, 1) }, 1);
        assert_eq!(unsafe { entelechy_shell_active(sess) }, 1);
        assert_eq!(unsafe { entelechy_shell_detach(sess) }, 0);
        assert_eq!(unsafe { entelechy_shell_active(sess) }, 0);

        unsafe {
            entelechy_close(sess);
            entelechy_files_free(shell_files);
            entelechy_files_free(target_files);
        }
    }

    #[cfg(feature = "full")]
    #[test]
    fn shell_mounts_cleanly_over_sandboxed_capsule_with_unclamped_warm() {
        let world_files = entelechy_files();
        let world_path = CString::new("/world/scene.esn").unwrap();
        let world_scene = r#"
node main: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.9, 0.1, 0.1, 1.0); }
}
output result <- main.result;
"#;
        unsafe {
            assert_eq!(
                entelechy_files_put(
                    world_files,
                    world_path.as_ptr(),
                    world_scene.as_ptr(),
                    world_scene.len(),
                ),
                0
            );
        }
        let cpu = CString::new("cpu").unwrap();
        let authoring =
            unsafe { entelechy_open_files(world_files, world_path.as_ptr(), cpu.as_ptr()) };
        assert!(!authoring.is_null());

        // Pack and PQ-sign a real `.entc` capsule.
        let suite = CString::new("ml-dsa-65").unwrap();
        let title = CString::new("sandbox-shell-test").unwrap();
        let seed = [0x5Au8; 32];
        let mut cap_len = 0usize;
        let cap_ptr = unsafe {
            entelechy_pack_capsule(
                authoring,
                suite.as_ptr(),
                seed.as_ptr(),
                seed.len(),
                title.as_ptr(),
                std::ptr::null(),
                0,
                &mut cap_len,
            )
        };
        assert!(
            !cap_ptr.is_null() && cap_len > 0,
            "pack capsule failed: {:?}",
            unsafe { CStr::from_ptr(entelechy_open_error()) }
        );
        let capsule_bytes = unsafe { std::slice::from_raw_parts(cap_ptr, cap_len) }.to_vec();
        unsafe {
            entelechy_close(authoring);
            entelechy_files_free(world_files);
        }

        // Open under zero-trust sandbox and verify trust certificate exists.
        let cap_sess = unsafe {
            entelechy_open_capsule(capsule_bytes.as_ptr(), capsule_bytes.len(), cpu.as_ptr())
        };
        assert!(!cap_sess.is_null(), "open capsule failed: {:?}", unsafe {
            CStr::from_ptr(entelechy_open_error())
        });
        assert!(!unsafe { entelechy_capsule_trust_json(cap_sess) }.is_null());

        // Attach a trusted self-hosted Shell over the live sandboxed capsule.
        let shell_files = entelechy_files();
        let shell_path = CString::new("/shell/scene.esn").unwrap();
        let shell_scene = r#"
input world: Image = stage;
node view: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let c = sample(world);
        return vec4(c.r, 0.75, c.b, 1.0);
    }
}
output result <- view.result;
"#;
        unsafe {
            assert_eq!(
                entelechy_files_put(
                    shell_files,
                    shell_path.as_ptr(),
                    shell_scene.as_ptr(),
                    shell_scene.len(),
                ),
                0
            );
            assert_eq!(
                entelechy_shell_attach(cap_sess, shell_files, shell_path.as_ptr()),
                0,
                "attach shell over capsule failed: {:?}",
                CStr::from_ptr(entelechy_error(cap_sess))
            );
        }

        // Verify the security boundary: the capsule's own runtime stays strictly clamped
        // by zero-trust bounds, while the trusted Shell gets full host limits.
        {
            let held = unsafe { enter(cap_sess) }.expect("capsule session live");
            let host_defaults = entelechy_session::Limits::default();
            let cap_host = held.session.runtime().host();
            let shell_host = held
                .shell
                .as_ref()
                .expect("shell mounted")
                .bridge
                .session()
                .runtime()
                .host();
            assert_eq!(shell_host.budget_words(), host_defaults.words);
            assert_eq!(shell_host.work(), host_defaults.work);
            assert!(
                cap_host.budget_words() < shell_host.budget_words()
                    || cap_host.work() < shell_host.work(),
                "capsule runtime must stay sandbox-clamped (cap: {}w/{}, shell: {}w/{})",
                cap_host.budget_words(),
                cap_host.work(),
                shell_host.budget_words(),
                shell_host.work(),
            );
        }

        // Rendering composites the capsule's red pixels zero-copy into the Shell's green tint.
        assert_eq!(
            unsafe { entelechy_play_frame(cap_sess, 8.0, 8.0, 1.0, 0.0) },
            0
        );
        let px = unsafe { entelechy_play_pixels(cap_sess, 8, 8) };
        assert!(!px.is_null());
        let p = unsafe { std::slice::from_raw_parts(px, 64) }[0];
        let (r, g) = ((p >> 16) & 255, (p >> 8) & 255);
        assert!(
            r > 200 && g > 160,
            "capsule red should composite into shell green: 0x{p:06x}"
        );

        unsafe {
            entelechy_close(cap_sess);
            entelechy_files_free(shell_files);
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn register_aot_table_validates_pointer_and_abi_version() {
        // Null table pointer must fail cleanly with error string set.
        assert_eq!(
            unsafe { entelechy_register_aot_table(std::ptr::null()) },
            -1
        );
        let err = unsafe { CStr::from_ptr(entelechy_open_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(err.contains("null"), "unexpected error: {err}");

        // Bad ABI version must fail cleanly.
        let bad = entelechy_jit::aot::AotTable {
            abi_version: 999,
            count: 0,
            records: std::ptr::null(),
        };
        assert_eq!(
            unsafe {
                entelechy_register_aot_table(
                    (&bad as *const entelechy_jit::aot::AotTable).cast::<core::ffi::c_void>(),
                )
            },
            -1
        );

        // Valid empty table succeeds with 0 registered kernels.
        let ok = entelechy_jit::aot::AotTable {
            abi_version: entelechy_jit::aot::AOT_ABI_VERSION,
            count: 0,
            records: std::ptr::null(),
        };
        assert_eq!(
            unsafe {
                entelechy_register_aot_table(
                    (&ok as *const entelechy_jit::aot::AotTable).cast::<core::ffi::c_void>(),
                )
            },
            0
        );
    }

    #[test]
    #[cfg(feature = "full")]
    fn shell_attach_capsule_mounts_entc_cartridge_over_entc_world() {
        let cpu = CString::new("cpu").unwrap();
        let suite = CString::new("ml-dsa-65").unwrap();
        let seed = [0x42u8; 32];

        // 1. Pack a target `.entc` world capsule (red background, 1 scene param).
        let world_files = entelechy_files();
        let world_path = CString::new("/w/scene.esn").unwrap();
        let world_scene = r#"
kernel target.fill@1 {
    requires { field.write; }
    param gain: Float = 0.6;
    output result: Image;
    compute { return vec4(gain, 0.0, 0.0, 1.0); }
}
param gain: Float = 0.6;
node fill: target.fill@1 { gain = gain; domain = vec2(8, 8); }
output result <- fill.result;
"#;
        unsafe {
            assert_eq!(
                entelechy_files_put(
                    world_files,
                    world_path.as_ptr(),
                    world_scene.as_ptr(),
                    world_scene.len(),
                ),
                0
            );
        }
        let w_auth =
            unsafe { entelechy_open_files(world_files, world_path.as_ptr(), cpu.as_ptr()) };
        assert!(!w_auth.is_null());
        let w_title = CString::new("red-world").unwrap();
        let mut w_len: usize = 0;
        let w_ptr = unsafe {
            entelechy_pack_capsule(
                w_auth,
                suite.as_ptr(),
                seed.as_ptr(),
                seed.len(),
                w_title.as_ptr(),
                std::ptr::null(),
                0,
                &mut w_len,
            )
        };
        assert!(!w_ptr.is_null() && w_len > 0);
        let world_bytes = unsafe { std::slice::from_raw_parts(w_ptr, w_len) }.to_vec();
        unsafe {
            entelechy_close(w_auth);
            entelechy_files_free(world_files);
        }

        // 2. Pack a Shell `.entc` cartridge (reads `= stage` + `__world__/status.json`).
        let shell_files = entelechy_files();
        let shell_path = CString::new("/sh/scene.esn").unwrap();
        let status_path = CString::new("/sh/__world__/status.json").unwrap();
        let status_seed = br#"[{"loaded":false,"param_count":0}]"#;
        let shell_scene = r#"
struct StatusRow { loaded: Bool; param_count: Int; }
input world: Image = stage;
input status: Rows<StatusRow> = "__world__/status.json";
node view: kernel {
    requires { field.read; field.write; }
    input world: Image <- world;
    input status: Rows<StatusRow> <- status;
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let c = sample(world);
        let st = at(status, 0);
        return vec4(c.r, if st.loaded && st.param_count == 1 { 0.8 } else { 0.0 }, 0.2, 1.0);
    }
}
output result <- view.result;
"#;
        unsafe {
            assert_eq!(
                entelechy_files_put(
                    shell_files,
                    status_path.as_ptr(),
                    status_seed.as_ptr(),
                    status_seed.len(),
                ),
                0
            );
            assert_eq!(
                entelechy_files_put(
                    shell_files,
                    shell_path.as_ptr(),
                    shell_scene.as_ptr(),
                    shell_scene.len(),
                ),
                0
            );
        }
        let s_auth =
            unsafe { entelechy_open_files(shell_files, shell_path.as_ptr(), cpu.as_ptr()) };
        assert!(!s_auth.is_null());
        let s_title = CString::new("shell-cartridge").unwrap();
        let mut s_len: usize = 0;
        let s_ptr = unsafe {
            entelechy_pack_capsule(
                s_auth,
                suite.as_ptr(),
                seed.as_ptr(),
                seed.len(),
                s_title.as_ptr(),
                std::ptr::null(),
                0,
                &mut s_len,
            )
        };
        assert!(!s_ptr.is_null() && s_len > 0);
        let shell_bytes = unsafe { std::slice::from_raw_parts(s_ptr, s_len) }.to_vec();
        unsafe {
            entelechy_close(s_auth);
            entelechy_files_free(shell_files);
        }

        // 3. Open the `.entc` world, reject bad capsule bytes, then mount the `.entc` Shell cartridge!
        let sess = unsafe {
            entelechy_open_capsule(world_bytes.as_ptr(), world_bytes.len(), cpu.as_ptr())
        };
        assert!(!sess.is_null());
        unsafe {
            assert_eq!(
                entelechy_shell_attach_capsule(sess, std::ptr::null(), 0),
                -1
            );
            assert_eq!(
                entelechy_shell_attach_capsule(sess, b"not a capsule".as_ptr(), 13),
                -1
            );
            assert_eq!(
                entelechy_shell_attach_capsule(sess, shell_bytes.as_ptr(), shell_bytes.len()),
                0,
                "attach shell capsule failed: {:?}",
                CStr::from_ptr(entelechy_error(sess))
            );
            assert_eq!(entelechy_shell_active(sess), 1);
            assert_eq!(entelechy_play_frame(sess, 8.0, 8.0, 1.0, 0.0), 0);
            let px = entelechy_play_pixels(sess, 8, 8);
            assert!(!px.is_null());
            let p = std::slice::from_raw_parts(px, 64)[0];
            let (r, g, b) = ((p >> 16) & 255, (p >> 8) & 255, p & 255);
            assert!((r as i32 - 153).abs() <= 4, "expected red ~153, got {r}");
            assert!(
                (g as i32 - 204).abs() <= 4,
                "expected green ~204 from live __world__/status.json, got {g}"
            );
            assert!((b as i32 - 51).abs() <= 4, "expected blue ~51, got {b}");
            entelechy_close(sess);
        }
    }
}
