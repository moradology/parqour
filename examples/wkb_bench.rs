//! Deterministic WKB baseline. Run with cargo run --release --example wkb_bench --all-features.
#[path = "../src/test_support/encode.rs"]
mod encode;
use encode::*;
use parqour::wkb::*;
use std::{error::Error, hint::black_box, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// Sample a square perimeter in integer steps. The requested count includes closure.
fn ring(seed: usize, n: usize, hole: bool) -> Vec<[f64; 2]> {
    let steps = n - 1;
    (0..n)
        .map(|i| {
            let pos = if hole { steps - i } else { i };
            let t = 4 * pos % steps;
            let (x, y) = match (4 * pos / steps) % 4 {
                0 => (t, 0),
                1 => (steps, t),
                2 => (steps - t, steps),
                _ => (0, steps - t),
            };
            let offset = seed as f64 + if hole { 32. } else { 0. };
            [offset + x as f64, offset + y as f64]
        })
        .collect()
}

fn polygon(seed: usize, n: usize) -> Vec<Vec<[f64; 2]>> {
    vec![ring(seed, n, false)]
}

fn polygon_be(seed: usize) -> Vec<u8> {
    let mut b = vec![0];
    for v in [3u32, 1, 500] {
        b.extend(v.to_be_bytes());
    }
    for p in ring(seed, 500, false) {
        for v in p {
            b.extend(v.to_be_bytes());
        }
    }
    b
}

#[derive(Default)]
struct Counts {
    headers: u64,
    rings: u64,
    vertices: u64,
    empty_points: u64,
}
impl WkbVisitor for Counts {
    fn on_geometry_header(
        &mut self,
        _: WkbKind,
        _: WkbDims,
        _: u32,
    ) -> std::result::Result<(), WkbDecodeError> {
        self.headers += 1;
        Ok(())
    }
    fn on_point(&mut self, _: [f64; 2]) -> std::result::Result<(), WkbDecodeError> {
        self.vertices += 1;
        Ok(())
    }
    fn on_empty_point(&mut self, _: WkbDims) -> std::result::Result<(), WkbDecodeError> {
        self.empty_points += 1;
        Ok(())
    }
    fn on_linestring(&mut self, c: WkbCoordIter<'_>) -> std::result::Result<(), WkbDecodeError> {
        self.vertices += c.len() as u64;
        Ok(())
    }
    fn on_ring(&mut self, c: WkbCoordIter<'_>) -> std::result::Result<(), WkbDecodeError> {
        self.rings += 1;
        self.on_linestring(c)
    }
}

fn mix(hash: &mut u64, v: u64) {
    *hash = (*hash ^ v).wrapping_mul(0x100000001b3);
}

fn timed(
    name: &str,
    op: &str,
    count: usize,
    bytes: usize,
    mut run: impl FnMut() -> Result<()>,
) -> Result<()> {
    run()?;
    const ITER: usize = 8;
    let start = Instant::now();
    for _ in 0..ITER {
        run()?;
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{name:24} {op:8} {:9.1} MiB/s {:10.1} ns/geom",
        (ITER * bytes) as f64 / 1048576. / seconds,
        seconds * 1e9 / (ITER * count) as f64
    );
    Ok(())
}

fn measure(name: &str, corpus: Vec<Vec<u8>>) -> Result<()> {
    let size = corpus.iter().map(Vec::len).sum();
    timed(name, "summary", corpus.len(), size, || {
        for b in &corpus {
            black_box(wkb_summary(black_box(b))?);
        }
        Ok(())
    })?;
    timed(name, "walk", corpus.len(), size, || {
        let mut counts = Counts::default();
        for b in &corpus {
            black_box(walk_wkb(
                black_box(b),
                parqour::wkb::WkbValidation::Strict,
                &mut counts,
            )?);
        }
        black_box(counts);
        Ok(())
    })?;
    let mut hash = 0xcbf29ce484222325;
    mix(&mut hash, corpus.len() as u64);
    for b in &corpus {
        let s = wkb_summary(b)?;
        let mut c = Counts::default();
        let used = walk_wkb(b, parqour::wkb::WkbValidation::Strict, &mut c)?;
        assert_eq!(used, b.len());
        for n in [
            used as u64,
            c.headers,
            c.rings,
            c.vertices,
            c.empty_points,
            s.geospatial_types.len() as u64,
        ] {
            mix(&mut hash, n);
        }
        for code in s.geospatial_types {
            mix(&mut hash, code as u64);
        }
        mix(&mut hash, u64::from(s.bounds.is_some()));
        if let Some(b) = s.bounds {
            for v in [
                Some(b.xmin),
                Some(b.xmax),
                Some(b.ymin),
                Some(b.ymax),
                b.zmin,
                b.zmax,
                b.mmin,
                b.mmax,
            ] {
                mix(&mut hash, u64::from(v.is_some()));
                if let Some(v) = v {
                    mix(&mut hash, v.to_bits());
                }
            }
        }
    }
    println!("{name:24} checksum {hash:016x}");
    Ok(())
}

fn main() -> Result<()> {
    measure(
        "points_2d_le",
        (0..100_000)
            .map(|i| encode_wkb_point(i as f64 / 8., -(i as f64)))
            .collect(),
    )?;
    measure(
        "polygons_2d_le_large",
        (0..200)
            .map(|i| encode_wkb_polygon(&[ring(i, 800, false), ring(i, 200, true)]))
            .collect(),
    )?;
    measure(
        "multipolygons_2d_le",
        (0..1000)
            .map(|i| {
                let polys = (0..4).map(|j| polygon(i + j * 64, 50)).collect::<Vec<_>>();
                encode_wkb_multipolygon(&polys)
            })
            .collect(),
    )?;
    let mut lines = Vec::new();
    for i in 0..500 {
        let line = (0..400)
            .map(|j| WkbCoord {
                x: i as f64,
                y: j as f64,
                z: Some((i - j) as f64),
                m: None,
            })
            .collect();
        lines.push(encode_wkb(
            &WkbGeometry::LineString(line),
            WkbDims::Xyz,
            None,
        )?);
    }
    measure("linestrings_xyz_le", lines)?;
    let mut polys = Vec::new();
    for i in 0..200 {
        let ring = ring(i, 500, false)
            .into_iter()
            .map(|[x, y]| WkbCoord {
                x,
                y,
                z: Some(x - y),
                m: Some(x + y),
            })
            .collect();
        polys.push(encode_wkb(
            &WkbGeometry::Polygon(vec![ring]),
            WkbDims::Xyzm,
            None,
        )?);
    }
    measure("polygons_xyzm_le", polys)?;
    measure("polygons_2d_be", (0..200).map(polygon_be).collect())?;
    let inputs = (0..500).map(|i| polygon(i, 200)).collect::<Vec<_>>();
    let corpus = inputs
        .iter()
        .map(|p| encode_wkb_polygon(p))
        .collect::<Vec<_>>();
    timed(
        "encode_polygons_2d",
        "encode",
        inputs.len(),
        corpus.iter().map(Vec::len).sum(),
        || {
            for p in &inputs {
                black_box(encode_wkb_polygon(black_box(p)));
            }
            Ok(())
        },
    )?;
    measure("encode_polygons_2d", corpus)
}
