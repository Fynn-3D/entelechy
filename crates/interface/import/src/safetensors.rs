//! `.safetensors` neural network weight importer (zero ML runtime deps).
//!
//! Reads standard HuggingFace / PyTorch / JAX `.safetensors` archives
//! (`F32`, `F16`, `BF16`, `F64`, `I32`, `I16`, `U16`, `I8`, `U8`) and emits:
//! - `<stem>.weights.field`: one contiguous GPU-ready `Rows<Float>` (or
//!   `Rows<Float as f16>` when `f16_storage` is enabled) packing every tensor
//!   in deterministic sorted order;
//! - `<stem>.tensors.json`: tensor offset/shape manifest so `.ent` Kernels
//!   index weights directly out of the single Typed Field with zero per-layer
//!   buffer proliferation;
//! - optional `<stem>.<tensor>.field` per-tensor files when `split` is enabled.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use entelechy_host::{Domain, Encoding, FieldData, Scalar, Schema};
use serde_json::{Map, Value as Json, json};

/// Maximum accepted JSON header size (64 MiB) to guard against malformed files.
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Metadata for one tensor packed into `<stem>.weights.field`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    /// Original tensor key inside the `.safetensors` header.
    pub name: String,
    /// Original storage dtype string (`"F32"`, `"F16"`, `"BF16"`, ...).
    pub dtype: String,
    /// Tensor dimensions in row-major order.
    pub shape: Vec<usize>,
    /// Starting element index inside `<stem>.weights.field`.
    pub offset: usize,
    /// Number of scalar elements (`shape.iter().product()`).
    pub len: usize,
}

/// One decoded tensor with `f32` values in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedTensor {
    /// Tensor metadata (offset is set when packed).
    pub entry: TensorEntry,
    /// Decoded row-major scalar elements.
    pub values: Vec<f32>,
}

/// Parsed `.safetensors` archive.
#[derive(Clone, Debug)]
pub struct SafeTensorsArchive {
    /// Optional `__metadata__` string key-value pairs from the header.
    pub metadata: BTreeMap<String, String>,
    /// Tensors sorted deterministically by name.
    pub tensors: Vec<DecodedTensor>,
}

/// Options controlling `.safetensors` import.
#[derive(Clone, Copy, Debug, Default)]
pub struct SafeTensorsOptions {
    /// Store weights in narrow `Float as f16` encoding (2x smaller and faster
    /// on `SHADER_F16` GPUs) instead of full `Float`.
    pub f16_storage: bool,
    /// Also write one individual `<stem>.<tensor>.field` per tensor.
    pub split: bool,
}

/// Files and tensor manifest produced by [`import`].
#[derive(Clone, Debug)]
pub struct ImportedSafeTensors {
    /// Packed `Rows<Float>` (or `Rows<Float as f16>`) weights Field.
    pub weights_file: PathBuf,
    /// JSON tensor table (`<stem>.tensors.json`).
    pub manifest_file: PathBuf,
    /// Optional per-tensor `.field` files (when `split` is true).
    pub split_files: Vec<PathBuf>,
    /// Ordered tensor table with offsets into `weights_file`.
    pub tensors: Vec<TensorEntry>,
    /// Total scalar elements across all tensors.
    pub total_elements: usize,
    /// Whether `weights_file` uses `f16` narrow encoding.
    pub f16_storage: bool,
}

/// Parses raw `.safetensors` bytes into deterministic sorted `f32` tensors.
pub fn read(bytes: &[u8]) -> Result<SafeTensorsArchive, String> {
    if bytes.len() < 8 {
        return Err("safetensors file is shorter than its 8-byte header length".into());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(format!(
            "safetensors header length {header_len} is outside 1..={MAX_HEADER_BYTES}"
        ));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header length overflows".to_owned())?;
    if data_start > bytes.len() {
        return Err(format!(
            "safetensors header declares {header_len} bytes, but file only has {} bytes",
            bytes.len()
        ));
    }
    let header_str = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|e| format!("safetensors header is not valid UTF-8: {e}"))?;
    let header_json: Json = serde_json::from_str(header_str)
        .map_err(|e| format!("safetensors header is not valid JSON: {e}"))?;
    let Some(obj) = header_json.as_object() else {
        return Err("safetensors header root must be a JSON object".into());
    };

    let mut metadata = BTreeMap::new();
    let mut keys: Vec<&String> = obj.keys().collect();
    keys.sort();

    let payload = &bytes[data_start..];
    let mut tensors = Vec::new();
    let mut running_offset = 0usize;

    for key in keys {
        let val = &obj[key];
        if key == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(ms) = mv.as_str() {
                        metadata.insert(mk.clone(), ms.to_owned());
                    }
                }
            }
            continue;
        }
        let Some(t_obj) = val.as_object() else {
            return Err(format!("tensor `{key}` metadata must be a JSON object"));
        };
        let dtype = t_obj
            .get("dtype")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("tensor `{key}` missing `dtype`"))?;
        let shape_arr = t_obj
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| format!("tensor `{key}` missing `shape`"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elem_count = 1usize;
        for dim in shape_arr {
            let d = dim.as_u64().ok_or_else(|| {
                format!("tensor `{key}` shape entry must be a non-negative integer")
            })? as usize;
            shape.push(d);
            elem_count = elem_count
                .checked_mul(d)
                .ok_or_else(|| format!("tensor `{key}` element count overflows"))?;
        }

        let offsets = t_obj
            .get("data_offsets")
            .and_then(Json::as_array)
            .ok_or_else(|| format!("tensor `{key}` missing `data_offsets`"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor `{key}` `data_offsets` must have 2 entries"));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| format!("tensor `{key}` invalid start offset"))?
            as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format!("tensor `{key}` invalid end offset"))?
            as usize;
        if start > end || end > payload.len() {
            return Err(format!(
                "tensor `{key}` byte slice [{start}..{end}] is outside payload ({} bytes)",
                payload.len()
            ));
        }

        let slice = &payload[start..end];
        let values = decode_tensor_bytes(key, dtype, elem_count, slice)?;
        let entry = TensorEntry {
            name: key.clone(),
            dtype: dtype.to_owned(),
            shape,
            offset: running_offset,
            len: values.len(),
        };
        running_offset = running_offset
            .checked_add(values.len())
            .ok_or_else(|| "total safetensors element count overflows".to_owned())?;
        tensors.push(DecodedTensor { entry, values });
    }

    Ok(SafeTensorsArchive { metadata, tensors })
}

/// Reads a `.safetensors` file and writes `<stem>.weights.field`,
/// `<stem>.tensors.json`, and optional per-tensor `.field` files into `out_dir`.
pub fn import(
    path: &Path,
    out_dir: &Path,
    options: SafeTensorsOptions,
) -> Result<ImportedSafeTensors, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let archive = read(&bytes)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_owned();
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;

    let total_elements: usize = archive.tensors.iter().map(|t| t.values.len()).sum();
    let mut all_words: Vec<u32> = Vec::with_capacity(total_elements.max(1));
    for t in &archive.tensors {
        all_words.extend(t.values.iter().map(|&v| v.to_bits()));
    }
    if all_words.is_empty() {
        all_words.push(0.0f32.to_bits());
    }

    let weights_file = out_dir.join(format!("{stem}.weights.field"));
    write_float_field(&weights_file, &all_words, options.f16_storage)?;

    let mut split_files = Vec::new();
    if options.split {
        for t in &archive.tensors {
            let safe_name = sanitize_tensor_name(&t.entry.name);
            let split_path = out_dir.join(format!("{stem}.{safe_name}.field"));
            let words: Vec<u32> = if t.values.is_empty() {
                vec![0.0f32.to_bits()]
            } else {
                t.values.iter().map(|&v| v.to_bits()).collect()
            };
            write_float_field(&split_path, &words, options.f16_storage)?;
            split_files.push(split_path);
        }
    }

    let entries: Vec<TensorEntry> = archive.tensors.iter().map(|t| t.entry.clone()).collect();
    let manifest_file = out_dir.join(format!("{stem}.tensors.json"));
    let mut meta_map = Map::new();
    for (k, v) in &archive.metadata {
        meta_map.insert(k.clone(), Json::String(v.clone()));
    }
    let manifest_json = json!({
        "format": "entelechy.weights.v1",
        "weights_field": weights_file.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "storage": if options.f16_storage { "f16" } else { "f32" },
        "total_elements": total_elements,
        "metadata": Json::Object(meta_map),
        "tensors": entries.iter().map(|e| json!({
            "name": e.name,
            "dtype": e.dtype,
            "shape": e.shape,
            "offset": e.offset,
            "len": e.len,
        })).collect::<Vec<_>>(),
    });
    let pretty = serde_json::to_string_pretty(&manifest_json)
        .map_err(|e| format!("failed to serialize tensor manifest: {e}"))?;
    std::fs::write(&manifest_file, pretty)
        .map_err(|e| format!("{}: {e}", manifest_file.display()))?;

    Ok(ImportedSafeTensors {
        weights_file,
        manifest_file,
        split_files,
        tensors: entries,
        total_elements,
        f16_storage: options.f16_storage,
    })
}

/// Encodes `f32` tensors into a spec-compliant `.safetensors` byte buffer.
pub fn encode_f32(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header = Map::new();
    let mut payload = Vec::new();
    for &(name, shape, data) in tensors {
        let start = payload.len();
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_owned(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Json::Object(header)).expect("valid json header");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

fn write_float_field(path: &Path, words: &[u32], f16_storage: bool) -> Result<(), String> {
    let schema = if f16_storage {
        Schema::encoded(vec![Scalar::Float], vec![Encoding::F16])
            .map_err(|e| format!("f16 schema error: {e}"))?
    } else {
        Schema::new(vec![Scalar::Float])
    };
    let domain = Domain::Rows(
        u32::try_from(words.len())
            .map_err(|_| format!("tensor has {} elements, exceeding u32 domain", words.len()))?,
    );
    let data = FieldData::from_values(schema, domain, words)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::write(path, entelechy_formats::file::encode_data_compressed(&data))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn sanitize_tensor_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "tensor".to_owned()
    } else {
        out
    }
}

fn decode_tensor_bytes(
    name: &str,
    dtype: &str,
    elem_count: usize,
    slice: &[u8],
) -> Result<Vec<f32>, String> {
    let elem_bytes = match dtype {
        "F32" | "I32" | "U32" => 4usize,
        "F16" | "BF16" | "I16" | "U16" => 2usize,
        "F64" | "I64" | "U64" => 8usize,
        "I8" | "U8" | "BOOL" => 1usize,
        other => return Err(format!("tensor `{name}` uses unsupported dtype `{other}`")),
    };
    let expected = elem_count
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("tensor `{name}` byte size overflows"))?;
    if slice.len() != expected {
        return Err(format!(
            "tensor `{name}` ({dtype}, {elem_count} elements) expected {expected} bytes, found {}",
            slice.len()
        ));
    }

    let mut out = Vec::with_capacity(elem_count);
    match dtype {
        "F32" => {
            for chunk in slice.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        "F16" => {
            for chunk in slice.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                out.push(f16_to_f32(bits));
            }
        }
        "BF16" => {
            for chunk in slice.chunks_exact(2) {
                let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                out.push(f32::from_bits(u32::from(bits) << 16));
            }
        }
        "F64" => {
            for chunk in slice.chunks_exact(8) {
                out.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        }
        "I32" => {
            for chunk in slice.chunks_exact(4) {
                out.push(i32::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        }
        "U32" => {
            for chunk in slice.chunks_exact(4) {
                out.push(u32::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        }
        "I16" => {
            for chunk in slice.chunks_exact(2) {
                out.push(f32::from(i16::from_le_bytes(chunk.try_into().unwrap())));
            }
        }
        "U16" => {
            for chunk in slice.chunks_exact(2) {
                out.push(f32::from(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
        }
        "I64" => {
            for chunk in slice.chunks_exact(8) {
                out.push(i64::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        }
        "U64" => {
            for chunk in slice.chunks_exact(8) {
                out.push(u64::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        }
        "I8" => {
            for &b in slice {
                out.push(f32::from(b as i8));
            }
        }
        "U8" | "BOOL" => {
            for &b in slice {
                out.push(f32::from(b));
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Exact IEEE-754 binary16 (`f16`) to `f32` conversion (zero external deps).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normalize into f32.
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN.
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_f32_f16_bf16_i32_and_exports_f16_packed_field() {
        // Build a synthetic multi-dtype `.safetensors` archive containing F32, F16, BF16, and I32.
        let mut payload = Vec::new();

        // 1. layer0.weight: F32 [2, 2] = [1.0, -2.5, 0.25, 4.0]
        let s0 = payload.len();
        for v in [1.0f32, -2.5, 0.25, 4.0] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let e0 = payload.len();

        // 2. layer1.bias: F16 [2] = [1.5 (0x3E00), -0.5 (0xB800)]
        let s1 = payload.len();
        payload.extend_from_slice(&0x3E00u16.to_le_bytes());
        payload.extend_from_slice(&0xB800u16.to_le_bytes());
        let e1 = payload.len();

        // 3. layer2.scale: BF16 [2] = [2.0 (0x4000), -3.0 (0xC040)]
        let s2 = payload.len();
        payload.extend_from_slice(&0x4000u16.to_le_bytes());
        payload.extend_from_slice(&0xC040u16.to_le_bytes());
        let e2 = payload.len();

        // 4. meta.ids: I32 [2] = [7, -3]
        let s3 = payload.len();
        payload.extend_from_slice(&7i32.to_le_bytes());
        payload.extend_from_slice(&(-3i32).to_le_bytes());
        let e3 = payload.len();

        let header = json!({
            "__metadata__": { "framework": "pt", "arch": "siren-mlp" },
            "layer0.weight": { "dtype": "F32", "shape": [2, 2], "data_offsets": [s0, e0] },
            "layer1.bias":   { "dtype": "F16", "shape": [2],    "data_offsets": [s1, e1] },
            "layer2.scale":  { "dtype": "BF16", "shape": [2],   "data_offsets": [s2, e2] },
            "meta.ids":      { "dtype": "I32", "shape": [2],    "data_offsets": [s3, e3] }
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hbytes);
        raw.extend_from_slice(&payload);

        let dir = std::env::temp_dir().join(format!(
            "entelechy-import-safetensors-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st_path = dir.join("tiny_mlp.safetensors");
        std::fs::write(&st_path, &raw).unwrap();

        let imported = import(
            &st_path,
            &dir,
            SafeTensorsOptions {
                f16_storage: true,
                split: true,
            },
        )
        .expect("import safetensors");

        assert_eq!(imported.total_elements, 10);
        assert_eq!(imported.tensors.len(), 4);
        assert_eq!(imported.split_files.len(), 4);
        assert!(imported.f16_storage);

        // Read back the compressed f16 `.field` through the Host's exact reader!
        let field_bytes = std::fs::read(&imported.weights_file).unwrap();
        let field = entelechy_formats::file::decode(&field_bytes).unwrap();
        assert_eq!(field.domain(), Domain::Rows(10));
        assert_eq!(field.schema().encodings(), &[Encoding::F16]);
        let vals: Vec<f32> = field.values().iter().map(|&w| f32::from_bits(w)).collect();
        let expected: [f32; 10] = [1.0, -2.5, 0.25, 4.0, 1.5, -0.5, 2.0, -3.0, 7.0, -3.0];
        for (a, b) in vals.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-3, "got {a}, expected {b}");
        }

        // Verify JSON tensor table offsets & metadata.
        let manifest: Json =
            serde_json::from_str(&std::fs::read_to_string(&imported.manifest_file).unwrap())
                .unwrap();
        assert_eq!(manifest["storage"], "f16");
        assert_eq!(manifest["metadata"]["arch"], "siren-mlp");
        assert_eq!(manifest["tensors"][0]["name"], "layer0.weight");
        assert_eq!(manifest["tensors"][0]["offset"], 0);
        assert_eq!(manifest["tensors"][1]["name"], "layer1.bias");
        assert_eq!(manifest["tensors"][1]["offset"], 4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
