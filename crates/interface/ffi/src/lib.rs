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
pub(crate) struct Held {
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
}

mod files;
mod open;
mod play;
mod pq;
#[cfg(test)]
mod tests;

#[cfg(feature = "full")]
pub use files::*;
pub use open::*;
pub use play::*;
pub use pq::*;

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
    /// pixel field.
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
        let (response, _quit) = entelechy_protocol::respond_line_with_play(
            &mut s.session,
            &mut s.play,
            view,
            displayed,
            &line,
        );
        s.session.act_for(before);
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
