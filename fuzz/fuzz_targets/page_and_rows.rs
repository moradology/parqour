//! Page decode and row assembly for scalar and repeated projections.
//!
//! A structured generator builds a schema (a shared ancestor group whose name length varies
//! independently of leaf count), well-formed `DataPage` v1 pages, and row-group metadata,
//! then optionally perturbs the declared row count, value count, or a single byte.
//!
//! Invariants:
//! - consistent inputs decode exactly to the generated levels and values;
//! - any successful decode has exact scalar cardinality, consistent rep/def levels, one value
//!   per non-null slot, and exactly `num_rows` grouped rows;
//! - row grouping with an untrusted row count errors instead of padding or over-allocating;
//! - budgeted decode never grows the heap far beyond the configured budget;
//! - aggregate schema-path storage stays within `MAX_SCHEMA_PATH_BYTES` or parsing fails.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use mini_parquet::limits::MAX_SCHEMA_PATH_BYTES;
use mini_parquet::{
    BoundedPool, CompressionCodec, DecodeOptions, DecodedColumn, Encoding, ParquetFile,
    PhysicalType, Repetition, TypedValues, Unbounded,
};
use mini_parquet_fuzz::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
use mini_parquet_fuzz::pages::{wrap_data_page_v1, wrap_footer};
use mini_parquet_fuzz::thrift::{CompactType, CompactWriter};
use mini_parquet_fuzz::{CountingAlloc, assert_decoded_invariants, measure_peak_growth};

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// Fixed heap allowance for bookkeeping that is not charged to the memory pool
/// (chunk slices of these small inputs, result vectors, error strings).
const BUDGET_SLACK: usize = 1 << 20;

#[derive(Arbitrary, Debug, Clone, Copy)]
enum Shape {
    Required,
    Optional,
    List,
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum Ty {
    Int32,
    Int64,
    Double,
    Utf8,
}

#[derive(Arbitrary, Debug)]
struct LeafSpec {
    shape: Shape,
    ty: Ty,
}

#[derive(Arbitrary, Debug)]
struct RowSpec {
    present: bool,
    list_len: u8,
    nulls: u8,
    seed: u32,
}

#[derive(Arbitrary, Debug)]
enum RowCount {
    Exact,
    Delta(i8),
    Huge,
}

#[derive(Arbitrary, Debug)]
struct Corruption {
    at: u16,
    xor: u8,
}

#[derive(Arbitrary, Debug)]
struct Input {
    shared_name_len: u16,
    amp_leaves: u16,
    budget_kib: u16,
    row_count: RowCount,
    num_values_delta: i8,
    pages_per_leaf: u8,
    corruption: Option<Corruption>,
    leaves: Vec<LeafSpec>,
    rows: Vec<RowSpec>,
}

#[derive(Debug, Clone, PartialEq)]
enum Val {
    I32(i32),
    I64(i64),
    F64(u64),
    Str(String),
}

fn value(ty: Ty, seed: u32, j: usize) -> Val {
    match ty {
        Ty::Int32 => Val::I32((seed as i32).wrapping_add(j as i32)),
        Ty::Int64 => Val::I64(((seed as i64) << 7).wrapping_add(j as i64)),
        Ty::Double => Val::F64((seed as f64 + j as f64 * 0.5).to_bits()),
        Ty::Utf8 => Val::Str(format!("{seed:x}-{j}")),
    }
}

fn physical(ty: Ty) -> PhysicalType {
    match ty {
        Ty::Int32 => PhysicalType::Int32,
        Ty::Int64 => PhysicalType::Int64,
        Ty::Double => PhysicalType::Double,
        Ty::Utf8 => PhysicalType::ByteArray,
    }
}

fn max_levels(shape: Shape) -> (u16, u16) {
    match shape {
        Shape::Required => (0, 0),
        Shape::Optional => (1, 0),
        Shape::List => (3, 1),
    }
}

/// Expected `(rep, def, value)` entries for one row.
fn row_entries(shape: Shape, ty: Ty, row: &RowSpec) -> Vec<(u16, u16, Option<Val>)> {
    match shape {
        Shape::Required => vec![(0, 0, Some(value(ty, row.seed, 0)))],
        Shape::Optional if row.present => vec![(0, 1, Some(value(ty, row.seed, 0)))],
        Shape::Optional => vec![(0, 0, None)],
        Shape::List if !row.present => vec![(0, 0, None)],
        Shape::List => {
            let len = (row.list_len % 5) as usize;
            if len == 0 {
                return vec![(0, 1, None)];
            }
            (0..len)
                .map(|j| {
                    let rep = u16::from(j > 0);
                    if (row.nulls >> j) & 1 == 1 {
                        (rep, 2, None)
                    } else {
                        (rep, 3, Some(value(ty, row.seed, j)))
                    }
                })
                .collect()
        }
    }
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// `u32_le` length-prefixed RLE runs for levels in `0..=max`.
fn encode_levels(levels: &[u16], max: u16, out: &mut Vec<u8>) {
    let width_bytes = (16 - max.leading_zeros()).div_ceil(8) as usize;
    let mut rle = Vec::new();
    let mut i = 0;
    while i < levels.len() {
        let v = levels[i];
        let run = levels[i..].iter().take_while(|&&x| x == v).count();
        encode_varint((run as u64) << 1, &mut rle);
        rle.extend_from_slice(&v.to_le_bytes()[..width_bytes]);
        i += run;
    }
    out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
    out.extend_from_slice(&rle);
}

fn encode_plain(v: &Val, out: &mut Vec<u8>) {
    match v {
        Val::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Val::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Val::F64(bits) => out.extend_from_slice(&bits.to_le_bytes()),
        Val::Str(s) => {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
    }
}

fn decoded_values(dc: &DecodedColumn) -> Vec<Val> {
    match dc.values() {
        TypedValues::Int32(v) => v.iter().map(|&x| Val::I32(x)).collect(),
        TypedValues::Int64(v) => v.iter().map(|&x| Val::I64(x)).collect(),
        TypedValues::Double(v) => v.iter().map(|x| Val::F64(x.to_bits())).collect(),
        TypedValues::ByteArray(v) => v
            .iter()
            .map(|b| Val::Str(String::from_utf8_lossy(b).into_owned()))
            .collect(),
        other => panic!("unexpected decoded type {other:?}"),
    }
}

struct Expected {
    rep: Vec<u16>,
    def: Vec<u16>,
    max_def: u16,
    values: Vec<Val>,
    grouped: Option<Vec<Vec<Option<String>>>>,
}

impl Expected {
    /// Definition levels as decoded: required columns carry none.
    fn def_if_nullable(&self) -> &[u16] {
        if self.max_def == 0 { &[] } else { &self.def }
    }
}

/// Root -> shared required group (name length varies) -> leaves; each `List` leaf is the
/// standard 3-level `optional group cN (LIST) { repeated group list { optional element } }`.
fn schema(shared: &str, leaves: &[LeafSpec]) -> (Vec<FixtureSchema>, Vec<Vec<String>>) {
    let mut s = vec![
        FixtureSchema::group("schema", Repetition::Required, 1),
        FixtureSchema::group(shared, Repetition::Required, leaves.len() as i32),
    ];
    let mut paths = Vec::new();
    for (i, l) in leaves.iter().enumerate() {
        let name = format!("c{i}");
        let pt = physical(l.ty);
        match l.shape {
            Shape::Required | Shape::Optional => {
                let rep = if matches!(l.shape, Shape::Required) {
                    Repetition::Required
                } else {
                    Repetition::Optional
                };
                s.push(FixtureSchema::leaf(&name, pt, rep));
                paths.push(vec![shared.to_string(), name]);
            }
            Shape::List => {
                s.push(FixtureSchema::group(&name, Repetition::Optional, 1));
                s.push(FixtureSchema::group("list", Repetition::Repeated, 1));
                s.push(FixtureSchema::leaf("element", pt, Repetition::Optional));
                paths.push(vec![
                    shared.to_string(),
                    name,
                    "list".into(),
                    "element".into(),
                ]);
            }
        }
    }
    (s, paths)
}

/// Footer whose single shared ancestor of `name_len` bytes has `leaves` INT32 children.
fn amplification_footer(name_len: usize, leaves: usize) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut fl = 0i16;
    w.write_i32_field(&mut fl, 1, 2);
    w.write_field_hdr(&mut fl, 2, CompactType::List);
    w.write_list_header(CompactType::Struct, leaves + 2);
    let mut sl = 0i16;
    w.write_str_field(&mut sl, 4, "schema");
    w.write_i32_field(&mut sl, 5, 1);
    w.write_stop();
    let mut sl = 0i16;
    w.write_str_field(&mut sl, 4, &"n".repeat(name_len));
    w.write_i32_field(&mut sl, 5, leaves as i32);
    w.write_stop();
    for i in 0..leaves {
        let mut sl = 0i16;
        w.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int32));
        w.write_str_field(&mut sl, 4, &format!("c{i}"));
        w.write_stop();
    }
    w.write_i64_field(&mut fl, 3, 0);
    w.write_stop();
    w.buf
}

fn check_schema_amplification(name_len: usize, leaves: usize) {
    if leaves == 0 {
        return;
    }
    let footer = wrap_footer(&amplification_footer(name_len, leaves));
    let (parsed, peak) = measure_peak_growth(|| ParquetFile::from_slice(&footer));
    // Peak growth must be bounded even when the footer is rejected: a regression that
    // materializes all leaf paths before checking the cap would otherwise go unnoticed.
    let linear = 512 * footer.len() + BUDGET_SLACK;
    assert!(
        peak <= MAX_SCHEMA_PATH_BYTES + linear,
        "footer parse grew heap by {peak} bytes"
    );
    let Ok(file) = parsed else { return };
    let meta = file.metadata();
    assert_eq!(meta.leaves().len(), leaves);
    let path_bytes: usize = meta
        .leaves()
        .iter()
        .flat_map(|l| l.path())
        .map(|c| c.len() + size_of::<String>())
        .sum();
    assert!(
        path_bytes <= MAX_SCHEMA_PATH_BYTES,
        "{path_bytes} path bytes"
    );
}

fuzz_target!(|input: Input| {
    // Name length and leaf count vary independently; their product spans past
    // MAX_SCHEMA_PATH_BYTES (32 KiB * 2048 = 64 MiB) while each iteration stays cheap.
    // Only every 8th `amp_leaves` value runs it, so page decoding keeps a high exec rate.
    if input.amp_leaves.is_multiple_of(8) {
        check_schema_amplification(
            input.shared_name_len as usize % (32 * 1024 + 1),
            (input.amp_leaves / 8) as usize % 2049,
        );
    }

    let leaves = &input.leaves[..input.leaves.len().min(6)];
    let rows = &input.rows[..input.rows.len().min(512)];
    if leaves.is_empty() || rows.is_empty() {
        return;
    }
    let shared = "s".repeat(1 + input.shared_name_len as usize % 4096);
    let (schema, paths) = schema(&shared, leaves);
    let n_rows = rows.len();
    let pages = 1 + (input.pages_per_leaf % 4) as usize;
    let rows_per_page = n_rows.div_ceil(pages);

    let mut b = ParquetFixtureBuilder::new();
    b.set_schema(schema);
    let rg_start = b.len();
    let mut chunks = Vec::new();
    let mut expected = Vec::new();
    for (leaf, path) in leaves.iter().zip(&paths) {
        let (max_def, max_rep) = max_levels(leaf.shape);
        let mut exp = Expected {
            rep: Vec::new(),
            def: Vec::new(),
            max_def,
            values: Vec::new(),
            grouped: matches!((leaf.shape, leaf.ty), (Shape::List, Ty::Utf8)).then(Vec::new),
        };
        let offset = b.len() as i64;
        let mut uncomp = 0;
        for page_rows in rows.chunks(rows_per_page) {
            let (mut rep, mut def, mut vals) = (Vec::new(), Vec::new(), Vec::new());
            for row in page_rows {
                let mut group = Vec::new();
                for (r, d, v) in row_entries(leaf.shape, leaf.ty, row) {
                    rep.push(r);
                    def.push(d);
                    if d >= 2 {
                        group.push(match &v {
                            Some(Val::Str(s)) => Some(s.clone()),
                            _ => None,
                        });
                    }
                    vals.extend(v);
                }
                if let Some(g) = exp.grouped.as_mut() {
                    g.push(group);
                }
            }
            let mut payload = Vec::new();
            if max_rep > 0 {
                encode_levels(&rep, max_rep, &mut payload);
            }
            if max_def > 0 {
                encode_levels(&def, max_def, &mut payload);
            }
            for v in &vals {
                encode_plain(v, &mut payload);
            }
            let (page, _, _) =
                wrap_data_page_v1(payload.len(), &payload, def.len(), Encoding::Plain);
            b.write_page_bytes(&page);
            uncomp += payload.len();
            exp.rep.extend(if max_rep > 0 { rep } else { Vec::new() });
            exp.def.extend(def);
            exp.values.extend(vals);
        }
        let num_values = (exp.def.len() as i64 + i64::from(input.num_values_delta)).max(0);
        chunks.push(FixtureChunk {
            pt: physical(leaf.ty),
            path: path.clone(),
            codec: CompressionCodec::Uncompressed,
            encoding: Encoding::Plain,
            offset,
            uncomp,
            comp: b.len() - offset as usize,
            num_values: num_values as usize,
            min_value: None,
            max_value: None,
            null_count: None,
        });
        expected.push(exp);
    }
    let declared_rows = match input.row_count {
        RowCount::Exact => n_rows as i64,
        RowCount::Delta(d) => n_rows as i64 + i64::from(d),
        RowCount::Huge => i64::MAX / 2,
    };
    let total = (b.len() - rg_start) as i64;
    b.push_row_group(rg_start, declared_rows, total, chunks);
    let (mut file, _) = b.finish();
    let mut corrupted = false;
    if let Some(c) = &input.corruption
        && c.xor != 0
    {
        let at = c.at as usize % file.len();
        file[at] ^= c.xor;
        corrupted = true;
    }
    let consistent = !corrupted && declared_rows == n_rows as i64 && input.num_values_delta == 0;

    // --- Unbounded plan -> admit -> decode path ----------------------------------------
    let opened = ParquetFile::from_slice(&file);
    if consistent {
        assert!(
            opened.is_ok(),
            "well-formed file failed to open: {opened:?}"
        );
    }
    let Ok(pf) = opened else { return };
    let meta = pf.metadata();
    // A corrupted byte may rename a schema element, so lookups only must succeed when
    // the file is consistent.
    let leaf_indices: Result<Vec<usize>, _> = paths
        .iter()
        .map(|p| {
            let path: Vec<&str> = p.iter().map(String::as_str).collect();
            pf.leaf_index(&path)
        })
        .collect();
    if consistent {
        assert!(
            leaf_indices.is_ok(),
            "generated leaf missing: {leaf_indices:?}"
        );
    }
    let leaf_indices = leaf_indices.unwrap_or_default();
    let plan = pf.plan(0, &leaf_indices);
    if consistent {
        assert!(plan.is_ok(), "well-formed plan failed: {plan:?}");
    }
    let unbounded = plan.and_then(|plan| plan.admit(&Unbounded));
    if let Ok(admitted) = unbounded {
        let num_rows = admitted_rows(&pf);
        let chunks: Vec<&[u8]> = admitted
            .ranges()
            .map(|r| r.slice(&file).expect("planned range within file"))
            .collect();
        let decoded = admitted.decode(&chunks, &DecodeOptions::default());
        if consistent {
            assert!(decoded.is_ok(), "well-formed decode failed: {decoded:?}");
        }
        if let Ok(mut rg) = decoded {
            assert_eq!(rg.num_rows(), num_rows);
            for (i, &leaf_index) in leaf_indices.iter().enumerate() {
                let leaf = &meta.leaves()[leaf_index];
                let dc = rg.take(leaf_index).expect("decoded planned leaf");
                assert_decoded_invariants(leaf, &dc, num_rows);
                if consistent {
                    let exp = &expected[i];
                    assert_eq!(
                        dc.levels().def_levels().unwrap_or_default(),
                        exp.def_if_nullable(),
                        "def levels, column {i}"
                    );
                    assert_eq!(
                        dc.levels().rep_levels().unwrap_or_default(),
                        exp.rep,
                        "rep levels, column {i}"
                    );
                    assert_eq!(decoded_values(&dc), exp.values, "values, column {i}");
                }
                if leaf.is_repeated() && matches!(dc.values(), TypedValues::ByteArray(_)) {
                    // Decoded rows equal the declared count (checked above); any other
                    // untrusted row count must be rejected, never padded or pre-allocated.
                    let rows = usize::try_from(num_rows).expect("validated row count");
                    assert!(
                        dc.clone()
                            .into_row_grouped_strings_at(usize::MAX, 2)
                            .is_err()
                    );
                    assert!(dc.clone().into_row_grouped_strings_at(rows + 1, 2).is_err());
                    if rows > 0 {
                        assert!(dc.clone().into_row_grouped_strings_at(rows - 1, 2).is_err());
                    }
                    let grouped = dc.into_row_grouped_strings_at(rows, 2);
                    if let Ok(g) = &grouped {
                        assert_eq!(g.len(), rows, "grouped row count");
                    }
                    if consistent && let Some(exp_g) = &expected[i].grouped {
                        assert_eq!(
                            grouped.as_ref().ok(),
                            Some(exp_g),
                            "grouped rows, column {i}"
                        );
                    }
                }
            }
        }
    }

    // --- Bounded-pool decode path ----------------------------------------------------------
    let limit = u64::from(input.budget_kib) * 1024;
    let pool = BoundedPool::new(limit);
    let all_leaves: Vec<usize> = (0..meta.leaves().len()).collect();
    let (result, peak) = measure_peak_growth(|| {
        let admitted = pf.plan(0, &all_leaves)?.admit(&pool)?;
        admitted.decode_file_bytes(&file, &DecodeOptions::default())
    });
    assert!(pool.peak_bytes() <= limit);
    assert!(
        peak <= limit as usize + 4 * file.len() + BUDGET_SLACK,
        "bounded decode grew heap by {peak} bytes with a {limit}-byte pool"
    );
    match result {
        Ok(rg) => {
            assert!(rg.reserved_bytes() <= limit);
            assert_eq!(pool.live_bytes(), rg.reserved_bytes());
            let num_rows = rg.num_rows();
            let (cols, reservation) = rg.into_parts();
            for (li, dc) in &cols {
                assert_decoded_invariants(&meta.leaves()[*li], dc, num_rows);
                if consistent {
                    assert_eq!(
                        dc.levels().def_levels().unwrap_or_default(),
                        expected[*li].def_if_nullable()
                    );
                    assert_eq!(decoded_values(dc), expected[*li].values);
                }
            }
            drop(cols);
            drop(reservation);
        }
        Err(e) => {
            if consistent {
                assert_eq!(
                    e.kind(),
                    mini_parquet::ErrorKind::LimitExceeded,
                    "well-formed bounded decode failed for a non-memory reason: {e}"
                );
            }
        }
    }
    assert_eq!(pool.live_bytes(), 0, "reservation leaked");
});

/// Row count of row group 0, as validated by the footer parser.
fn admitted_rows(pf: &ParquetFile) -> u64 {
    pf.metadata().row_groups()[0].num_rows()
}
