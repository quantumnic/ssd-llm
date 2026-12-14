//! Dequantization of the "i-quants" (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
//! IQ3_XXS, IQ3_S), the ternary formats (TQ1_0, TQ2_0) and MXFP4.
//!
//! Each routine mirrors the matching `dequantize_row_*` function in ggml's
//! `ggml-quants.c`; the lookup tables live in [`iq_tables`].

#[path = "iq_tables.rs"]
mod iq_tables;
use iq_tables::*;

#[inline]
fn f16_at(data: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([data[off], data[off + 1]])).to_f32()
}

#[inline]
fn u16_at(data: &[u8], off: usize) -> u32 {
    u16::from_le_bytes([data[off], data[off + 1]]) as u32
}

#[inline]
fn u32_at(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

/// Write 8 values `db * grid[j] * (+-1)`; sign bit `j` of `signs` flips value `j`.
#[inline]
fn put8(y: &mut [f32], db: f32, grid: u64, signs: u8) {
    let g = grid.to_le_bytes();
    for (j, (o, &v)) in y.iter_mut().zip(g.iter()).enumerate() {
        let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
        *o = db * v as f32 * s;
    }
}

/// Same for four-byte grid entries (IQ3): two entries make 8 values.
#[inline]
fn put8_iq3(y: &mut [f32], db: f32, g1: u32, g2: u32, signs: u8) {
    let a = g1.to_le_bytes();
    let b = g2.to_le_bytes();
    let sign = |bit: usize| if signs & (1 << bit) != 0 { -1.0 } else { 1.0 };
    for (j, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        y[j] = db * va as f32 * sign(j);
        y[j + 4] = db * vb as f32 * sign(j + 4);
    }
}

// block: f16 d | u8 qs[64]  (8 x { u32 grid indices, u32 signs+scale })
pub(crate) fn dq_iq2_xxs(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(66).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        for ib in 0..8 {
            let aux0 = u32_at(b, 2 + 8 * ib);
            let aux1 = u32_at(b, 6 + 8 * ib);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xFF) as usize];
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                put8(&mut y[ib * 32 + l * 8..], db, grid, signs);
            }
        }
    }
}

// block: f16 d | u16 qs[32] | u8 scales[8]
pub(crate) fn dq_iq2_xs(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(74).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let scales = &b[66..74];
        for ib in 0..8 {
            let db = [
                d * (0.5 + (scales[ib] & 0x0F) as f32) * 0.25,
                d * (0.5 + (scales[ib] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let q = u16_at(b, 2 + 2 * (4 * ib + l));
                let grid = IQ2XS_GRID[(q & 511) as usize];
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                put8(&mut y[ib * 32 + l * 8..], db[l / 2], grid, signs);
            }
        }
    }
}

// block: f16 d | u8 qs[32] | u8 signs[32] | u8 qh[8] | u8 scales[8]
pub(crate) fn dq_iq2_s(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(82).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let qs = &b[2..34];
        let signs = &b[34..66];
        let qh = &b[66..74];
        let scales = &b[74..82];
        for ib in 0..8 {
            let db = [
                d * (0.5 + (scales[ib] & 0x0F) as f32) * 0.25,
                d * (0.5 + (scales[ib] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) >> (2 * l)) & 3) << 8;
                put8(
                    &mut y[ib * 32 + l * 8..],
                    db[l / 2],
                    IQ2S_GRID[idx],
                    signs[4 * ib + l],
                );
            }
        }
    }
}

// block: f16 d | u8 qs[64] | u32 scales_and_signs[8]
pub(crate) fn dq_iq3_xxs(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(98).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let qs = &b[2..66];
        for ib in 0..8 {
            let aux = u32_at(b, 66 + 4 * ib);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize];
                put8_iq3(&mut y[ib * 32 + l * 8..], db, g1, g2, signs);
            }
        }
    }
}

// block: f16 d | u8 qs[64] | u8 qh[8] | u8 signs[32] | u8 scales[4]
pub(crate) fn dq_iq3_s(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let qs = &b[2..66];
        let qh = &b[66..74];
        let signs = &b[74..106];
        let scales = &b[106..110];
        for ib in 0..8 {
            let ls = (scales[ib / 2] >> (4 * (ib % 2))) & 0x0F;
            let db = d * (1 + 2 * ls as u32) as f32;
            for l in 0..4 {
                let k1 = 8 * ib + 2 * l;
                let i1 = qs[k1] as usize | (((qh[ib] as usize) >> (2 * l)) & 1) << 8;
                let i2 = qs[k1 + 1] as usize | (((qh[ib] as usize) >> (2 * l + 1)) & 1) << 8;
                put8_iq3(
                    &mut y[ib * 32 + l * 8..],
                    db,
                    IQ3S_GRID[i1],
                    IQ3S_GRID[i2],
                    signs[4 * ib + l],
                );
            }
        }
    }
}

const IQ1S_DELTA: f32 = 0.125;

#[inline]
fn put8_iq1(y: &mut [f32], dl: f32, grid: u64, delta: f32) {
    let g = grid.to_le_bytes();
    for (o, &v) in y.iter_mut().zip(g.iter()) {
        *o = dl * (v as i8 as f32 + delta);
    }
}

// block: f16 d | u8 qs[32] | u16 qh[8]
pub(crate) fn dq_iq1_s(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(50).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        for ib in 0..8 {
            let qh = u16_at(b, 34 + 2 * ib);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let idx = b[2 + 4 * ib + l] as usize | (((qh as usize) >> (3 * l)) & 7) << 8;
                put8_iq1(&mut y[ib * 32 + l * 8..], dl, IQ1S_GRID[idx], delta);
            }
        }
    }
}

// block: u8 qs[32] | u8 qh[16] | u16 scales[4] (the f16 scale is spread over
// the top nibbles of the four scale words)
pub(crate) fn dq_iq1_m(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(56).zip(out.chunks_exact_mut(256)) {
        let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
        let d_bits =
            (sc[0] >> 12) | ((sc[1] >> 12) << 4) | ((sc[2] >> 12) << 8) | ((sc[3] >> 12) << 12);
        let d = half::f16::from_bits(d_bits as u16).to_f32();
        for ib in 0..8 {
            for h in 0..2 {
                let k = 2 * ib + h;
                let dl = d * (2 * ((sc[k / 4] >> (3 * (k % 4))) & 7) + 1) as f32;
                for l in 0..2 {
                    let g = 4 * ib + 2 * h + l; // group of 8 values
                    let nib = ((b[32 + g / 2] >> (4 * (g % 2))) & 0x0F) as usize;
                    let idx = b[g] as usize | (nib & 7) << 8;
                    let delta = if nib & 8 != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    };
                    put8_iq1(&mut y[g * 8..], dl, IQ1S_GRID[idx], delta);
                }
            }
        }
    }
}

// block: u8 qs[48] | u8 qh[4] | f16 d.  Base-3 digits, 5 per byte (4 per
// byte for qh).
pub(crate) fn dq_tq1_0(data: &[u8], out: &mut [f32]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    #[inline]
    fn digit(byte: u8, pow: u8) -> f32 {
        let q = byte.wrapping_mul(pow) as u16;
        (((q * 3) >> 8) as i32 - 1) as f32
    }
    for (b, y) in data.chunks_exact(54).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 52);
        let qs = &b[..48];
        let qh = &b[48..52];
        for (n, &pow) in POW3.iter().enumerate() {
            for (o, &q) in y[32 * n..32 * n + 32].iter_mut().zip(&qs[..32]) {
                *o = d * digit(q, pow);
            }
            for (o, &q) in y[160 + 16 * n..176 + 16 * n].iter_mut().zip(&qs[32..]) {
                *o = d * digit(q, pow);
            }
        }
        for (n, &pow) in POW3[..4].iter().enumerate() {
            for (o, &q) in y[240 + 4 * n..244 + 4 * n].iter_mut().zip(qh) {
                *o = d * digit(q, pow);
            }
        }
    }
}

// block: u8 qs[64] | f16 d.  2 bits per value, values stored +1.
pub(crate) fn dq_tq2_0(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(66).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 64);
        for chunk in 0..2 {
            for s in 0..4 {
                for j in 0..32 {
                    let q = (b[32 * chunk + j] >> (2 * s)) & 3;
                    y[128 * chunk + 32 * s + j] = d * (q as i32 - 1) as f32;
                }
            }
        }
    }
}

const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// E8M0 exponent byte to the f32 `2^(e-128)` (ggml's `GGML_E8M0_TO_FP32_HALF`).
fn e8m0_to_f32_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000u32 << e)
    } else {
        f32::from_bits((e as u32 - 1) << 23)
    }
}

// block: u8 e | u8 qs[16]
pub(crate) fn dq_mxfp4(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
        let d = e8m0_to_f32_half(b[0]);
        for (j, &q) in b[1..17].iter().enumerate() {
            y[j] = d * KVALUES_MXFP4[(q & 0x0F) as usize] as f32;
            y[j + 16] = d * KVALUES_MXFP4[(q >> 4) as usize] as f32;
        }
    }
}
