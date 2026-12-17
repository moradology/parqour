#![forbid(unsafe_code)]

#[path = "../tests/oracle/wkb_corpus.rs"]
mod corpus;

#[path = "../src/test_support/encode.rs"]
mod encode;
use encode::*;
use parqour::wkb::*;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

#[derive(Default)]
struct Counts {
    vertices: usize,
    srid: Option<u32>,
    root_seen: bool,
}

impl WkbVisitor for Counts {
    fn on_geometry_header(&mut self, _: WkbKind, _: WkbDims, _: u32) -> Result<(), WkbDecodeError> {
        self.root_seen = true;
        Ok(())
    }
    fn on_srid(&mut self, srid: u32) -> Result<(), WkbDecodeError> {
        if !self.root_seen {
            self.srid = Some(srid);
        }
        Ok(())
    }
    fn on_point(&mut self, _: [f64; 2]) -> Result<(), WkbDecodeError> {
        self.vertices += 1;
        Ok(())
    }
    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.vertices += coords.len();
        Ok(())
    }
    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.on_linestring(coords)
    }
}

fn decode(hex: &str) -> Result<Value, WkbDecodeError> {
    let bytes = hex.trim().as_bytes();
    let invalid = || WkbDecodeError::Malformed("expected pairs of ASCII hex digits".into());
    let (pairs, tail) = bytes.as_chunks::<2>();
    if !tail.is_empty() {
        return Err(invalid());
    }
    let data = pairs
        .iter()
        .map(|&[a, b]| {
            let digit = |v: u8| char::from(v).to_digit(16).ok_or_else(invalid);
            Ok(((digit(a)? << 4) | digit(b)?) as u8)
        })
        .collect::<Result<Vec<_>, WkbDecodeError>>()?;
    let summary = wkb_summary(&data)?;
    let mut counts = Counts::default();
    let consumed = walk_wkb(&data, parqour::wkb::WkbValidation::Strict, &mut counts)?;
    let b = summary.bounds;
    Ok(json!({
        "ok": true,
        "consumed": consumed,
        "vertices": counts.vertices,
        "srid": counts.srid,
        "bounds": b.map(|v| [v.xmin,v.ymin,v.xmax,v.ymax]),
        "z": b.and_then(|v| v.zmin.zip(v.zmax)),
        "m": b.and_then(|v| v.mmin.zip(v.mmax)),
        "geospatial_types": summary.geospatial_types
    }))
}

fn record(hex: &str) -> Value {
    decode(hex).unwrap_or_else(|e| {
        let kind = match e {
            WkbDecodeError::Malformed(_) => "Malformed",
            WkbDecodeError::NonFinite(_) => "NonFinite",
            WkbDecodeError::UnsupportedType(_) => "UnsupportedType",
            _ => "Other",
        };
        json!({"ok": false, "error_kind": kind, "error": e.to_string()})
    })
}

fn range(values: impl Iterator<Item = f64>) -> Option<[f64; 2]> {
    values
        .map(|v| [v, v])
        .reduce(|[lo, hi], [a, b]| [lo.min(a), hi.max(b)])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut out = io::BufWriter::new(io::stdout().lock());
    match args.as_slice() {
        [mode, hex] if mode == "--decode-hex" => writeln!(out, "{}", record(hex))?,
        [mode] if mode == "--decode-stdin" => {
            for line in io::stdin().lock().lines() {
                writeln!(out, "{}", record(&line?))?;
            }
        }
        [mode] if mode == "--emit-corpus" => {
            for c in corpus::cases() {
                let bytes = encode_wkb(&c.geometry, c.dims, c.srid)?;
                let hex: String = bytes.iter().map(|v| format!("{v:02x}")).collect();
                let pts = &c.vertices;
                let x = range(pts.iter().map(|p| p.x));
                let y = range(pts.iter().map(|p| p.y));
                let row = json!({
                    "name": c.name,
                    "hex": hex,
                    "srid": c.srid,
                    "expected_types": [c.code],
                    "expected_coordinates": pts.iter().map(corpus::ordinates).collect::<Vec<_>>(),
                    "expected_bounds": x.zip(y).map(|([a,b],[c,d])| [a,c,b,d]),
                    "expected_z": range(pts.iter().filter_map(|p| p.z)),
                    "expected_m": range(pts.iter().filter_map(|p| p.m))
                });
                writeln!(out, "{row}")?;
            }
        }
        _ => return Err("expected --decode-hex HEX, --decode-stdin or --emit-corpus".into()),
    }
    out.flush()?;
    Ok(())
}
