//! The `.field` file is a contract other programs keep: the bridges, the
//! importer and exporter, `run --save` and scene inputs. Its bytes are
//! pinned both ways for every scalar and a spread of narrow encodings.
//! Breaking them takes a new `ENTELECHYFIELD` version.

use entelechy_formats::file::{decode, encode_data, encode_data_compressed};
use entelechy_host::{Domain, Encoding, FieldData, Schema};

/// A Field from its layout as a file spells it and its values as words.
fn field(layout: &str, domain: Domain, values: &[u32]) -> FieldData {
    let schema: Schema = layout.parse().unwrap();
    FieldData::from_values(schema, domain, values).unwrap()
}

/// The file's bytes: its header, then the element bytes given.
fn file(header: &str, elements: &[u8]) -> Vec<u8> {
    let mut bytes = format!("ENTELECHYFIELD 1\n{header}\n").into_bytes();
    bytes.extend_from_slice(elements);
    bytes
}

/// Holds `data` to `bytes` both ways: each encodes and decodes to exactly
/// the other.
fn pinned(data: FieldData, bytes: Vec<u8>) {
    assert_eq!(
        encode_data(&data),
        bytes,
        "{} encodes differently",
        data.schema()
    );
    assert_eq!(
        decode(&bytes).unwrap(),
        data,
        "{} decodes differently",
        data.schema()
    );
}

#[test]
fn words_are_little_endian_one_scalar_after_another() {
    pinned(
        field(
            "f,i,b",
            Domain::Rows(2),
            &[1.5f32.to_bits(), (-2i32) as u32, 1, 0.0f32.to_bits(), 7, 0],
        ),
        file(
            "Rows 2 1 1 f,i,b",
            &[
                0x00, 0x00, 0xC0, 0x3F, 0xFE, 0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00, 0x00, //
                0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ],
        ),
    );
    pinned(
        field("i", Domain::Volume(1, 1, 2), &[5, (-1i32) as u32]),
        file(
            "Volume 1 1 2 i",
            &[0x05, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF],
        ),
    );
}

#[test]
fn a_wide_scalar_is_eight_bytes_low_word_first() {
    let double = 0.1f64.to_bits();
    let long = (-3i64) as u64;
    pinned(
        field(
            "d,l",
            Domain::Rows(1),
            &[
                double as u32,
                (double >> 32) as u32,
                long as u32,
                (long >> 32) as u32,
            ],
        ),
        file(
            "Rows 1 1 1 d,l",
            &[
                0x9A, 0x99, 0x99, 0x99, 0x99, 0x99, 0xB9, 0x3F, //
                0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            ],
        ),
    );
}

#[test]
fn a_narrow_scalar_keeps_only_its_bytes() {
    let floats = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    pinned(
        field(
            "f:unorm8,f:unorm8,f:unorm8,f:unorm8",
            Domain::Grid(2, 1),
            &floats(&[1.0, 0.0, 0.5, 1.0, 0.0, 0.25, 1.0, 0.0]),
        ),
        file(
            "Grid 2 1 1 f:unorm8,f:unorm8,f:unorm8,f:unorm8",
            &[0xFF, 0x00, 0x80, 0xFF, 0x00, 0x40, 0xFF, 0x00],
        ),
    );
    pinned(
        field(
            "f:f16,i:i16",
            Domain::Rows(2),
            &[1.0f32.to_bits(), (-2i32) as u32, (-0.5f32).to_bits(), 300],
        ),
        file(
            "Rows 2 1 1 f:f16,i:i16",
            &[0x00, 0x3C, 0xFE, 0xFF, 0x00, 0xB8, 0x2C, 0x01],
        ),
    );
}

#[test]
fn every_encoding_a_file_may_name_is_spelled_as_it_was() {
    // A scalar with no named encoding is a whole word; a file never
    // spells `word`.
    for name in [
        "f16", "unorm8", "snorm8", "unorm16", "u8", "i8", "u16", "i16",
    ] {
        let encoding = Encoding::parse(name).unwrap_or_else(|| panic!("`{name}` no longer reads"));
        assert_eq!(encoding.name(), name);
    }
    for letter in ["f", "i", "b", "d", "l"] {
        let schema: Schema = letter
            .parse()
            .unwrap_or_else(|e| panic!("`{letter}` no longer reads: {e}"));
        assert_eq!(schema.to_string(), letter);
    }
}

#[test]
fn version_two_compresses_multi_and_single_byte_fields_losslessly() {
    let mut wide_vals = Vec::new();
    for i in 0..256u32 {
        wide_vals.push((i as f32 * 0.25).to_bits());
        wide_vals.push((i as i32 * 3) as u32);
    }
    let wide = field("f:f16,i:i16", Domain::Rows(256), &wide_vals);
    let packed_wide = encode_data_compressed(&wide);
    assert!(packed_wide.starts_with(b"ENTELECHYFIELD 2\nRows 256 1 1 f:f16,i:i16 shuffle+zlib\n"));
    assert!(packed_wide.len() < encode_data(&wide).len());
    assert_eq!(decode(&packed_wide).unwrap(), wide);

    let byte_vals: Vec<u32> = (0..512).map(|i| (i / 32) as u32).collect();
    let narrow = field("i:u8", Domain::Rows(512), &byte_vals);
    let packed_narrow = encode_data_compressed(&narrow);
    assert!(packed_narrow.starts_with(b"ENTELECHYFIELD 2\nRows 512 1 1 i:u8 zlib\n"));
    assert!(packed_narrow.len() < encode_data(&narrow).len());
    assert_eq!(decode(&packed_narrow).unwrap(), narrow);
}
