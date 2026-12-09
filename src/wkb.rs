//! Minimal ISO little-endian WKB encoders used by the GeoParquet writer helpers.

/// Encode an ISO little-endian WKB `Point` (`wkbType = 1`).
pub fn encode_wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(21);
    out.push(1u8);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out
}

/// Encode an ISO little-endian WKB `Polygon` (`wkbType = 3`) from `[exterior, hole1, ...]`.
/// Rings with at least 2 points are automatically closed if `first != last`.
pub fn encode_wkb_polygon(rings: &[Vec<[f64; 2]>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        let needs_close = ring.len() >= 2 && ring.first() != ring.last();
        let n_pts = ring.len() + usize::from(needs_close);
        out.extend_from_slice(&(n_pts as u32).to_le_bytes());
        for pt in ring {
            out.extend_from_slice(&pt[0].to_le_bytes());
            out.extend_from_slice(&pt[1].to_le_bytes());
        }
        if needs_close {
            let first = ring[0];
            out.extend_from_slice(&first[0].to_le_bytes());
            out.extend_from_slice(&first[1].to_le_bytes());
        }
    }
    out
}

/// Encode an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`).
pub fn encode_wkb_multipolygon(polygons: &[Vec<Vec<[f64; 2]>>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
    for poly in polygons {
        out.extend_from_slice(&encode_wkb_polygon(poly));
    }
    out
}

/// Encode an axis-aligned `[xmin, ymin, xmax, ymax]` bounding box as a CCW WKB `Polygon`.
pub fn encode_wkb_bbox_polygon(bbox: [f64; 4]) -> Vec<u8> {
    let [xmin, ymin, xmax, ymax] = bbox;
    encode_wkb_polygon(&[vec![
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ]])
}
