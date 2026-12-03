//! Compresses image files (`.png`, `.ppm`, `.pgm`, `.field`, `.ktx2`, `.dds`)
//! into hardware block-compressed textures (`.ktx2` or `.dds` with BC1, BC4,
//! BC5, or BC7) or frequency-domain `dct+zlib` `.field` textures that promote
//! to hardware BC blocks on GPU load.

use std::path::{Path, PathBuf};

use entelechy_host::{BlockFormat, CompressedBlocks};

/// Options controlling texture import and compression.
#[derive(Clone, Debug)]
pub struct Options {
    /// Target block format (`None` picks BC4/BC5/BC7 by channel count).
    pub format: Option<BlockFormat>,
    /// Output container: `ktx2`, `dds`, or `field` (`dct+zlib`).
    pub container: String,
    /// Generate a full mipmap chain for `.ktx2`/`.dds` outputs.
    pub generate_mips: bool,
    /// Treat a 2-channel texture as a tangent-space normal map (renormalize mips/downscales).
    pub normal_map: bool,
    /// Frequency-domain DCT quality (`1..=100`) when `container == "field"`.
    pub quality: u8,
    /// Optional maximum edge length in texels for box downsampling.
    pub max_size: Option<u32>,
    /// Optional single source channel index (`0..=3` for R/G/B/A) to extract.
    pub channel: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            format: None,
            container: "ktx2".to_owned(),
            generate_mips: true,
            normal_map: false,
            quality: 88,
            max_size: None,
            channel: None,
        }
    }
}

/// Summary of an imported compressed texture.
pub struct Imported {
    /// Path written.
    pub file: PathBuf,
    /// Texture width in texels.
    pub width: u32,
    /// Texture height in texels.
    pub height: u32,
    /// Array layer count (`1` for a 2D texture).
    pub layers: u32,
    /// Number of mip levels written (`1` or full mip chain).
    pub mips: u32,
    /// Target hardware block format.
    pub format: BlockFormat,
    /// Compressed file size in bytes.
    pub bytes: usize,
}

/// Reads `source` (`.png`, `.ppm`, `.pgm`, `.field`, `.ktx2`, `.dds`) and writes
/// `<stem>.<container>` (`ktx2`, `dds`, or `field`) into `out`.
pub fn import(source: &Path, out: &Path, options: &Options) -> Result<Imported, String> {
    let ext = options.container.to_ascii_lowercase();
    if !matches!(ext.as_str(), "ktx2" | "dds" | "field") {
        return Err(format!(
            "--container takes `ktx2`, `dds`, or `field`, found `{}`",
            options.container
        ));
    }
    let (data, _) = entelechy_formats::read(source, None)?;
    let chosen = match options.format {
        Some(fmt) => fmt,
        None if options.channel.is_some() => BlockFormat::Bc4RUnorm,
        None => BlockFormat::for_channels(data.schema().value_words()).ok_or_else(|| {
            format!(
                "cannot pick a block format for {} channel(s); pass --format bc7|bc5|bc4|bc1",
                data.schema().value_words()
            )
        })?,
    };
    let target_ch = chosen.channels();
    let (domain, pixels) = entelechy_formats::dct::prepare_unorm8(
        &data,
        target_ch,
        options.channel,
        options.max_size,
        options.normal_map,
    )?;

    let (encoded, mips) = if ext == "field" {
        let bytes = entelechy_formats::file::encode_dct_unorm8(
            domain,
            target_ch,
            &pixels,
            options.quality,
            options.normal_map,
            true,
        )
        .map_err(|e| e.to_string())?;
        (bytes, entelechy_host::block::max_mip_count(domain))
    } else {
        let mip_count = if options.generate_mips {
            entelechy_host::block::max_mip_count(domain)
        } else {
            1
        };
        let blocks = CompressedBlocks::encode_unorm8_mips(
            chosen,
            domain,
            &pixels,
            mip_count,
            options.normal_map,
        )
        .map_err(|e| e.to_string())?;
        let bytes = if ext == "ktx2" {
            entelechy_formats::texture::encode_ktx2(domain, &blocks)?
        } else {
            entelechy_formats::texture::encode_dds(domain, &blocks)?
        };
        (bytes, blocks.mip_count())
    };

    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("texture");
    let file = out.join(format!("{stem}.{ext}"));
    std::fs::write(&file, &encoded).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(Imported {
        file,
        width: domain.width(),
        height: domain.height(),
        layers: domain.depth(),
        mips,
        format: chosen,
        bytes: encoded.len(),
    })
}
