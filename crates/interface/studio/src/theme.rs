//! Studio Inspector & Node Graph visual theme skins (`soul`, `dark`, `anime`, `blender`).
//!
//! All colors are stored as compile-time constant `0xAARRGGBB` ARGB words and
//! RGB tuples so theme switching has zero heap allocation and feeds both the
//! Inspector chrome and the 4-mode Node Graph canvas from one single source of
//! truth.

/// Built-in Studio Inspector & Node Graph skin presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InspectorTheme {
    /// Default Abyssal Soul-Black + Royal Ultraviolet Amethyst + Moonlit Lavender.
    #[default]
    Soul,
    /// Obsidian Dark Glass + Solar-Gold.
    Dark,
    /// Jet-Black Ink + Dark-Anime Neon Crimson/Sakura + Cyber-Cyan.
    Anime,
    /// Classic Blender 2.7x Neutral Gray + Selection Orange + Steel Blue.
    Blender,
}

impl InspectorTheme {
    /// All skins in header cycle order.
    pub const ALL: [Self; 4] = [Self::Soul, Self::Dark, Self::Anime, Self::Blender];

    /// Parses a skin name or alias (`soul`, `dark`, `anime`, `blender`, ...).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "soul" | "void" | "purple" | "violet" | "amethyst" | "zihun" | "default" => {
                Some(Self::Soul)
            }
            "dark" | "gold" | "solar" | "obsidian" => Some(Self::Dark),
            "anime" | "cyber" | "crimson" | "noir" | "sakura" => Some(Self::Anime),
            "blender" | "blender2.7" | "blender27" | "2.7" | "2.7x" | "slate" | "orange"
            | "b3d" => Some(Self::Blender),
            _ => None,
        }
    }

    /// Short lowercase display label shown in commands and tooltips.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Soul => "soul",
            Self::Dark => "dark",
            Self::Anime => "anime",
            Self::Blender => "blender",
        }
    }

    /// Cycles to the next theme skin in [`Self::ALL`].
    pub const fn next(self) -> Self {
        match self {
            Self::Soul => Self::Dark,
            Self::Dark => Self::Anime,
            Self::Anime => Self::Blender,
            Self::Blender => Self::Soul,
        }
    }

    /// Returns the static color palette for this theme.
    pub const fn palette(self) -> &'static ThemePalette {
        match self {
            Self::Soul => &SOUL_PALETTE,
            Self::Dark => &DARK_PALETTE,
            Self::Anime => &ANIME_PALETTE,
            Self::Blender => &BLENDER_PALETTE,
        }
    }
}

/// Scales the 8-bit alpha channel of an `0xAARRGGBB` word by `num / den`
/// (preserving RGB verbatim) for translucent overlay-docked Studio glass.
#[inline]
pub(crate) const fn scale_alpha(argb: u32, num: u32, den: u32) -> u32 {
    let a = (argb >> 24) & 0xFF;
    let scaled = (a * num + den / 2) / den;
    let clamped = if scaled > 255 { 255 } else { scaled };
    (clamped << 24) | (argb & 0x00FF_FFFF)
}

/// Scales the 8-bit alpha channel of an `0xAARRGGBB` word by `factor` in `0.0..=1.0`.
#[inline]
pub(crate) fn scale_alpha_f32(argb: u32, factor: f32) -> u32 {
    let a = ((argb >> 24) & 0xFF) as f32;
    let scaled = (a * factor.clamp(0.0, 1.0)).round().clamp(0.0, 255.0) as u32;
    (scaled << 24) | (argb & 0x00FF_FFFF)
}

/// Complete color specification shared by the Studio Inspector and Node Graph.
#[derive(Clone, Copy, Debug)]
pub struct ThemePalette {
    // ---- Inspector Chrome & Surfaces (`0xAARRGGBB`) ----
    pub(crate) glass_bg: u32,
    pub(crate) pill_bg: u32,
    pub(crate) header_bg: u32,
    pub(crate) card_bg: u32,
    pub(crate) row_hover_bg: u32,
    pub(crate) row_sel_bg: u32,
    pub(crate) input_bg: u32,
    pub(crate) track_bg: u32,
    pub(crate) track_fill: u32,
    pub(crate) track_fill_ai: u32,
    pub(crate) border_accent: u32,
    pub(crate) border_subtle: u32,
    pub(crate) accent: u32,
    pub(crate) ivory: u32,
    pub(crate) text: u32,
    pub(crate) muted: u32,
    pub(crate) ok: u32,
    pub(crate) ok_bg: u32,
    pub(crate) err: u32,
    pub(crate) err_bg: u32,
    pub(crate) secondary: u32,
    pub(crate) btn_bg: u32,
    pub(crate) btn_hover_bg: u32,
    pub(crate) btn_accent_bg: u32,
    pub(crate) heat_bar: u32,
    pub(crate) heat_bar_active: u32,

    // ---- Node Graph Cosmos / Schematic Palette ----
    pub(crate) cosmos_bg: u32,
    pub(crate) flow_bg: u32,
    pub(crate) graph_card_fill: u32,
    pub(crate) graph_card_hover: u32,
    pub(crate) graph_card_sel: u32,
    pub(crate) node_input: u32,
    pub(crate) node_normal: u32,
    pub(crate) node_output: u32,
    pub(crate) wire_normal: u32,
    pub(crate) wire_dim: u32,
    pub(crate) wire_state: u32,
    pub(crate) wire_state_dim: u32,
    pub(crate) wire_in: u32,
    pub(crate) wire_out: u32,
    pub(crate) wire_ai: u32,
    pub(crate) grid_dot: u32,
    pub(crate) star_bg_rgb: u32,
    pub(crate) star_halo_col: u32,
    pub(crate) tooltip_bg: u32,
    pub(crate) core_rgb1: (u8, u8, u8),
    pub(crate) core_rgb2: (u8, u8, u8),
    pub(crate) core_pulse_rgb: (u8, u8, u8),
    pub(crate) pulse_normal: (u8, u8, u8),
    pub(crate) pulse_state: (u8, u8, u8),
    pub(crate) pulse_in: (u8, u8, u8),
    pub(crate) pulse_out: (u8, u8, u8),
    pub(crate) pulse_ai: (u8, u8, u8),
    pub(crate) wisp_input: (u8, u8, u8),
    pub(crate) wisp_output: (u8, u8, u8),
    pub(crate) wisp_image: (u8, u8, u8),
    pub(crate) wisp_normal: (u8, u8, u8),
    pub(crate) wisp_accent: (u8, u8, u8),
}

const DARK_PALETTE: ThemePalette = ThemePalette {
    glass_bg: 0xE60A_0B0F,
    pill_bg: 0xDC0C_0E14,
    header_bg: 0xF010_1218,
    card_bg: 0xE813_161E,
    row_hover_bg: 0xEC1B_1E28,
    row_sel_bg: 0xF01C_1810,
    input_bg: 0xF413_1620,
    track_bg: 0xFF1C_202B,
    track_fill: 0xFFA4_7F3C,
    track_fill_ai: 0xFF52_C990,
    border_accent: 0xAA8E_6E34,
    border_subtle: 0xCC27_2B38,
    accent: 0xFFB8_924A,
    ivory: 0xFFE8_E0D2,
    text: 0xFFD0_D4DE,
    muted: 0xFF7B_8294,
    ok: 0xFF52_C990,
    ok_bg: 0xEC0E_241A,
    err: 0xFFE4_726A,
    err_bg: 0xEC28_1012,
    secondary: 0xFF68_B4D4,
    btn_bg: 0xFF19_1C26,
    btn_hover_bg: 0xFF24_2936,
    btn_accent_bg: 0xFF1F_1A10,
    heat_bar: 0x26A4_7F3C,
    heat_bar_active: 0x40B8_924A,
    cosmos_bg: 0xF603_0409,
    flow_bg: 0xF607_080D,
    graph_card_fill: 0xEE0D_101A,
    graph_card_hover: 0xF515_1A28,
    graph_card_sel: 0xFA1A_1610,
    node_input: 0xFF5A_B0D8,
    node_normal: 0xFF88_9AD6,
    node_output: 0xFFC2_86DC,
    wire_normal: 0x6C56_6AA4,
    wire_dim: 0x2244_527A,
    wire_state: 0xB8B8_924A,
    wire_state_dim: 0x3282_6632,
    wire_in: 0xD25A_B0D8,
    wire_out: 0xCCB8_924A,
    wire_ai: 0xD852_C990,
    grid_dot: 0x22BA_C4EA,
    star_bg_rgb: 0x00C4_CEF0,
    star_halo_col: 0x2092_AAE4,
    tooltip_bg: 0xEE0A_0D16,
    core_rgb1: (84, 110, 214),
    core_rgb2: (126, 62, 158),
    core_pulse_rgb: (98, 120, 224),
    pulse_normal: (134, 166, 236),
    pulse_state: (196, 158, 86),
    pulse_in: (94, 188, 230),
    pulse_out: (190, 152, 82),
    pulse_ai: (84, 210, 150),
    wisp_input: (64, 156, 212),
    wisp_output: (158, 78, 194),
    wisp_image: (62, 176, 132),
    wisp_normal: (82, 108, 210),
    wisp_accent: (168, 130, 62),
};

const SOUL_PALETTE: ThemePalette = ThemePalette {
    glass_bg: 0xE807_050E,
    pill_bg: 0xDC0B_0815,
    header_bg: 0xF00F_0A1A,
    card_bg: 0xE814_0E22,
    row_hover_bg: 0xEC1F_1634,
    row_sel_bg: 0xF228_1540,
    input_bg: 0xF412_0D20,
    track_bg: 0xFF1F_1733,
    track_fill: 0xFFB8_6CFF,
    track_fill_ai: 0xFF5E_EAD4,
    border_accent: 0xCCB8_6CFF,
    border_subtle: 0xCC2E_2148,
    accent: 0xFFC0_7BFF,
    ivory: 0xFFF6_ECFF,
    text: 0xFFD9_CFF2,
    muted: 0xFF8B_7DAD,
    ok: 0xFF5E_EAD4,
    ok_bg: 0xEC0E_2726,
    err: 0xFFFF_6B9D,
    err_bg: 0xEC2E_0F1E,
    secondary: 0xFF7D_D3FC,
    btn_bg: 0xFF1B_132D,
    btn_hover_bg: 0xFF29_1D44,
    btn_accent_bg: 0xFF30_164D,
    heat_bar: 0x3CB8_6CFF,
    heat_bar_active: 0x58C0_7BFF,
    cosmos_bg: 0xF604_020B,
    flow_bg: 0xF608_0511,
    graph_card_fill: 0xF010_0B1D,
    graph_card_hover: 0xF61C_1432,
    graph_card_sel: 0xFA29_1542,
    node_input: 0xFF67_E8F9,
    node_normal: 0xFFA7_8BFA,
    node_output: 0xFFE8_79F9,
    wire_normal: 0x8C82_5DC4,
    wire_dim: 0x2A51_3A7A,
    wire_state: 0xDCE8_79F9,
    wire_state_dim: 0x42A8_55B8,
    wire_in: 0xE867_E8F9,
    wire_out: 0xE8C0_7BFF,
    wire_ai: 0xE85E_EAD4,
    grid_dot: 0x2EC4_9BFF,
    star_bg_rgb: 0x00DE_CEFF,
    star_halo_col: 0x34B8_8CFF,
    tooltip_bg: 0xF20D_0819,
    core_rgb1: (162, 82, 255),
    core_rgb2: (92, 52, 208),
    core_pulse_rgb: (194, 128, 255),
    pulse_normal: (196, 148, 255),
    pulse_state: (242, 132, 255),
    pulse_in: (108, 232, 252),
    pulse_out: (206, 134, 255),
    pulse_ai: (94, 234, 212),
    wisp_input: (103, 232, 249),
    wisp_output: (232, 121, 249),
    wisp_image: (94, 234, 212),
    wisp_normal: (146, 98, 248),
    wisp_accent: (198, 120, 255),
};

const ANIME_PALETTE: ThemePalette = ThemePalette {
    glass_bg: 0xEC06_060A,
    pill_bg: 0xE20A_090F,
    header_bg: 0xF40C_0A12,
    card_bg: 0xEC13_0F19,
    row_hover_bg: 0xF022_1420,
    row_sel_bg: 0xF431_0E1E,
    input_bg: 0xF610_0E17,
    track_bg: 0xFF21_1624,
    track_fill: 0xFFFF_2E6E,
    track_fill_ai: 0xFF00_E5FF,
    border_accent: 0xDDFF_2E6E,
    border_subtle: 0xCC35_1E2E,
    accent: 0xFFFF_3B7D,
    ivory: 0xFFFF_F6FA,
    text: 0xFFE5_DAE4,
    muted: 0xFF94_7B8E,
    ok: 0xFF39_FF9E,
    ok_bg: 0xEC0A_281D,
    err: 0xFFFF_385C,
    err_bg: 0xEC33_0B16,
    secondary: 0xFF00_E5FF,
    btn_bg: 0xFF1B_131F,
    btn_hover_bg: 0xFF2D_1929,
    btn_accent_bg: 0xFF3D_0F24,
    heat_bar: 0x3EFF_2E6E,
    heat_bar_active: 0x5AFF_3B7D,
    cosmos_bg: 0xF604_0308,
    flow_bg: 0xF607_060C,
    graph_card_fill: 0xF211_0D17,
    graph_card_hover: 0xF820_1424,
    graph_card_sel: 0xFC33_0F1F,
    node_input: 0xFF00_E5FF,
    node_normal: 0xFFFF_5E96,
    node_output: 0xFFC0_4CFD,
    wire_normal: 0x8CB8_3B6E,
    wire_dim: 0x2C5E_263E,
    wire_state: 0xE4FF_2E6E,
    wire_state_dim: 0x44A8_224E,
    wire_in: 0xEC00_E5FF,
    wire_out: 0xECFF_3B7D,
    wire_ai: 0xEC39_FF9E,
    grid_dot: 0x2CFF_4D88,
    star_bg_rgb: 0x00FF_D6E8,
    star_halo_col: 0x34FF_6BA4,
    tooltip_bg: 0xF40C_0912,
    core_rgb1: (255, 38, 108),
    core_rgb2: (0, 196, 232),
    core_pulse_rgb: (255, 72, 134),
    pulse_normal: (0, 232, 255),
    pulse_state: (255, 68, 132),
    pulse_in: (0, 235, 255),
    pulse_out: (255, 76, 142),
    pulse_ai: (57, 255, 158),
    wisp_input: (0, 229, 255),
    wisp_output: (192, 76, 253),
    wisp_image: (57, 255, 158),
    wisp_normal: (240, 62, 126),
    wisp_accent: (255, 46, 110),
};

const BLENDER_PALETTE: ThemePalette = ThemePalette {
    // Classic Blender 2.7x neutral cool-gray panels + iconic Selection Orange & Steel Blue.
    glass_bg: 0xF24A_4A4A,
    pill_bg: 0xEC54_5454,
    header_bg: 0xF65C_5C5C,
    card_bg: 0xF240_4040,
    row_hover_bg: 0xF458_5858,
    row_sel_bg: 0xF63F_5B82,
    input_bg: 0xF838_3838,
    track_bg: 0xFF4C_4C4C,
    track_fill: 0xFF56_80C2,
    track_fill_ai: 0xFF58_D678,
    border_accent: 0xDDF1_8A1E,
    border_subtle: 0xCC68_6868,
    accent: 0xFFFF_A028,
    ivory: 0xFFFF_FFFF,
    text: 0xFFE6_E6E6,
    muted: 0xFFB4_B4B4,
    ok: 0xFF58_D678,
    ok_bg: 0xEC24_422A,
    err: 0xFFEF_5858,
    err_bg: 0xEC4E_2222,
    secondary: 0xFF70_A8F0,
    btn_bg: 0xFF56_5656,
    btn_hover_bg: 0xFF68_6868,
    btn_accent_bg: 0xFF47_6E9E,
    heat_bar: 0x3CF1_8A1E,
    heat_bar_active: 0x58FF_A028,
    cosmos_bg: 0xF836_3636,
    flow_bg: 0xF839_3939,
    graph_card_fill: 0xF44C_4C4C,
    graph_card_hover: 0xF85B_5B5B,
    graph_card_sel: 0xFC58_472E,
    node_input: 0xFF63_C763,
    node_normal: 0xFF70_A8F0,
    node_output: 0xFFE0_6858,
    wire_normal: 0xAAB4_B4B4,
    wire_dim: 0x3878_7878,
    wire_state: 0xE4FF_A028,
    wire_state_dim: 0x48B8_741E,
    wire_in: 0xE870_A8F0,
    wire_out: 0xE8FF_A028,
    wire_ai: 0xE858_D678,
    grid_dot: 0x407C_7C7C,
    star_bg_rgb: 0x00D2_D8E0,
    star_halo_col: 0x2C80_A8E0,
    tooltip_bg: 0xF638_3838,
    core_rgb1: (86, 128, 194),
    core_rgb2: (241, 138, 30),
    core_pulse_rgb: (116, 158, 224),
    pulse_normal: (168, 204, 255),
    pulse_state: (255, 176, 64),
    pulse_in: (112, 168, 240),
    pulse_out: (255, 160, 40),
    pulse_ai: (88, 214, 120),
    wisp_input: (99, 199, 99),
    wisp_output: (224, 104, 88),
    wisp_image: (88, 214, 120),
    wisp_normal: (86, 128, 194),
    wisp_accent: (241, 138, 30),
};
