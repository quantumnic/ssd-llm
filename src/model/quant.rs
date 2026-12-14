//! Dequantization of GGML tensor data.
//!
//! Every routine here mirrors the reference `dequantize_row_*` functions in
//! ggml's `ggml-quants.c` and is tested against blocks produced by the
//! reference implementation (see `tests/fixtures/quant`).
//!
//! Unsupported types are a hard error: silently substituting zeros (as older
//! versions of this crate did) makes a model produce garbage with no signal.

use crate::model::gguf::GgmlType;
use crate::model::iq_quant as iq;
use anyhow::{bail, Result};

/// Non-linear 4-bit codebook used by IQ4_NL and IQ4_XS.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn f16_at(data: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([data[off], data[off + 1]])).to_f32()
}

/// Whether [`dequantize`] can decode this type.
pub fn is_supported(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::F64
            | GgmlType::I8
            | GgmlType::I16
            | GgmlType::I32
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ4NL
            | GgmlType::IQ4XS
            | GgmlType::IQ1S
            | GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::TQ1_0
            | GgmlType::TQ2_0
            | GgmlType::MXFP4
    )
}

/// Number of bytes that `n_elements` values of `dtype` occupy.
///
/// Fails for unknown types and for element counts that are not a whole number
/// of blocks (ggml never writes partial blocks).
pub fn byte_len(dtype: GgmlType, n_elements: usize) -> Result<usize> {
    let (block, bytes) = match dtype.block_layout() {
        Some(l) => l,
        None => bail!("unknown tensor type {:?}: cannot size tensor", dtype),
    };
    if !n_elements.is_multiple_of(block) {
        bail!(
            "{} elements is not a multiple of the {:?} block size {}",
            n_elements,
            dtype,
            block
        );
    }
    (n_elements / block)
        .checked_mul(bytes)
        .ok_or_else(|| anyhow::anyhow!("tensor byte size overflows usize"))
}

/// Dequantize `out.len()` elements of `dtype` from `data` into `out`.
///
/// `out.len()` must be a multiple of the type's block size and `data` must
/// hold at least the corresponding number of bytes.
pub fn dequantize(dtype: GgmlType, data: &[u8], out: &mut [f32]) -> Result<()> {
    let need = byte_len(dtype, out.len())?;
    if data.len() < need {
        bail!(
            "tensor data too short for {:?}: need {} bytes, have {}",
            dtype,
            need,
            data.len()
        );
    }
    let data = &data[..need];
    match dtype {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        GgmlType::F64 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(8)) {
                let mut b = [0u8; 8];
                b.copy_from_slice(c);
                *o = f64::from_le_bytes(b) as f32;
            }
        }
        GgmlType::I8 => {
            for (o, &b) in out.iter_mut().zip(data.iter()) {
                *o = b as i8 as f32;
            }
        }
        GgmlType::I16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = i16::from_le_bytes([c[0], c[1]]) as f32;
            }
        }
        GgmlType::I32 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                *o = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32;
            }
        }
        GgmlType::Q4_0 => dq_q4_0(data, out),
        GgmlType::Q4_1 => dq_q4_1(data, out),
        GgmlType::Q5_0 => dq_q5_0(data, out),
        GgmlType::Q5_1 => dq_q5_1(data, out),
        GgmlType::Q8_0 => dq_q8_0(data, out),
        GgmlType::Q8_1 => dq_q8_1(data, out),
        GgmlType::Q2K => dq_q2_k(data, out),
        GgmlType::Q3K => dq_q3_k(data, out),
        GgmlType::Q4K => dq_q4_k(data, out),
        GgmlType::Q5K => dq_q5_k(data, out),
        GgmlType::Q6K => dq_q6_k(data, out),
        GgmlType::IQ4NL => dq_iq4_nl(data, out),
        GgmlType::IQ4XS => dq_iq4_xs(data, out),
        GgmlType::IQ2XXS => iq::dq_iq2_xxs(data, out),
        GgmlType::IQ2XS => iq::dq_iq2_xs(data, out),
        GgmlType::IQ2S => iq::dq_iq2_s(data, out),
        GgmlType::IQ3XXS => iq::dq_iq3_xxs(data, out),
        GgmlType::IQ3S => iq::dq_iq3_s(data, out),
        GgmlType::IQ1S => iq::dq_iq1_s(data, out),
        GgmlType::IQ1M => iq::dq_iq1_m(data, out),
        GgmlType::TQ1_0 => iq::dq_tq1_0(data, out),
        GgmlType::TQ2_0 => iq::dq_tq2_0(data, out),
        GgmlType::MXFP4 => iq::dq_mxfp4(data, out),
        other => bail!(
            "quantization type {:?} is not supported yet (supported: F32, F16, BF16, \
             Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, \
             IQ3_XXS, IQ3_S, TQ1_0, TQ2_0, MXFP4)",
            other
        ),
    }
    Ok(())
}

/// Dequantize a whole tensor into a new vector.
pub fn dequantize_vec(dtype: GgmlType, data: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_elements];
    dequantize(dtype, data, &mut out)?;
    Ok(out)
}

// block: f16 d | u8 qs[16]
fn dq_q4_0(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        let qs = &b[2..18];
        for j in 0..16 {
            y[j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
            y[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
        }
    }
}

// block: f16 d | f16 m | u8 qs[16]
fn dq_q4_1(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(20).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        let m = f16_at(b, 2);
        let qs = &b[4..20];
        for j in 0..16 {
            y[j] = (qs[j] & 0x0F) as f32 * d + m;
            y[j + 16] = (qs[j] >> 4) as f32 * d + m;
        }
    }
}

// block: f16 d | u8 qh[4] | u8 qs[16]
fn dq_q5_0(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..22];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            y[j] = (((qs[j] & 0x0F) | xh0) as i32 - 16) as f32 * d;
            y[j + 16] = (((qs[j] >> 4) | xh1) as i32 - 16) as f32 * d;
        }
    }
}

// block: f16 d | f16 m | u8 qh[4] | u8 qs[16]
fn dq_q5_1(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(24).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        let m = f16_at(b, 2);
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let qs = &b[8..24];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            y[j] = ((qs[j] & 0x0F) | xh0) as f32 * d + m;
            y[j + 16] = ((qs[j] >> 4) | xh1) as f32 * d + m;
        }
    }
}

// block: f16 d | i8 qs[32]
fn dq_q8_0(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        for j in 0..32 {
            y[j] = b[2 + j] as i8 as f32 * d;
        }
    }
}

// block: f16 d | f16 s | i8 qs[32]
fn dq_q8_1(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(36).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        for j in 0..32 {
            y[j] = b[4 + j] as i8 as f32 * d;
        }
    }
}

// block: u8 scales[16] | u8 qs[64] | f16 d | f16 dmin
fn dq_q2_k(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(84).zip(out.chunks_exact_mut(256)) {
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16_at(b, 80);
        let min = f16_at(b, 82);
        let mut is = 0;
        let mut yi = 0;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                for half in 0..2 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0x0F) as f32;
                    let ml = min * (sc >> 4) as f32;
                    for l in 0..16 {
                        y[yi] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                        yi += 1;
                    }
                }
            }
        }
    }
}

// block: u8 hmask[32] | u8 qs[64] | u8 scales[12] | f16 d
fn dq_q3_k(data: &[u8], out: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    for (b, y) in data.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
        let hm = &b[0..32];
        let qs = &b[32..96];
        let sc = &b[96..108];
        let d_all = f16_at(b, 108);

        let mut aux = [
            u32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]),
            u32::from_le_bytes([sc[4], sc[5], sc[6], sc[7]]),
            u32::from_le_bytes([sc[8], sc[9], sc[10], sc[11]]),
            0,
        ];
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales = [0i8; 16];
        for (i, a) in aux.iter().enumerate() {
            for (k, byte) in a.to_le_bytes().iter().enumerate() {
                scales[i * 4 + k] = *byte as i8;
            }
        }

        let mut is = 0;
        let mut yi = 0;
        let mut m: u8 = 1;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                for half in 0..2 {
                    let dl = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let idx = l + 16 * half;
                        let v =
                            ((q[idx] >> shift) & 3) as i32 - if hm[idx] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * v as f32;
                        yi += 1;
                    }
                }
                m <<= 1;
            }
        }
    }
}

/// Unpack the 6-bit (scale, min) pair `j` of a Q4_K / Q5_K block.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// block: f16 d | f16 dmin | u8 scales[12] | u8 qs[128]
fn dq_q4_k(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let min = f16_at(b, 2);
        let scales = &b[4..16];
        let qs = &b[16..144];
        for j in 0..4 {
            let q = &qs[j * 32..j * 32 + 32];
            let (sc1, m1) = scale_min_k4(2 * j, scales);
            let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
            let d1 = d * sc1 as f32;
            let mm1 = min * m1 as f32;
            let d2 = d * sc2 as f32;
            let mm2 = min * m2 as f32;
            let yo = &mut y[j * 64..j * 64 + 64];
            for l in 0..32 {
                yo[l] = d1 * (q[l] & 0x0F) as f32 - mm1;
                yo[l + 32] = d2 * (q[l] >> 4) as f32 - mm2;
            }
        }
    }
}

// block: f16 d | f16 dmin | u8 scales[12] | u8 qh[32] | u8 qs[128]
fn dq_q5_k(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let min = f16_at(b, 2);
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        for j in 0..4 {
            let ql = &qs[j * 32..j * 32 + 32];
            let (sc1, m1) = scale_min_k4(2 * j, scales);
            let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
            let d1 = d * sc1 as f32;
            let mm1 = min * m1 as f32;
            let d2 = d * sc2 as f32;
            let mm2 = min * m2 as f32;
            let u1 = 1u8 << (2 * j);
            let u2 = 2u8 << (2 * j);
            let yo = &mut y[j * 64..j * 64 + 64];
            for l in 0..32 {
                let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                yo[l] = d1 * ((ql[l] & 0x0F) + h1) as f32 - mm1;
                yo[l + 32] = d2 * ((ql[l] >> 4) + h2) as f32 - mm2;
            }
        }
    }
}

// block: u8 ql[128] | u8 qh[64] | i8 scales[16] | f16 d
fn dq_q6_k(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 208);
        for n in 0..2 {
            let ql = &b[n * 64..n * 64 + 64];
            let qh = &b[128 + n * 32..128 + n * 32 + 32];
            let sc = &b[192 + n * 8..192 + n * 8 + 8];
            let yo = &mut y[n * 128..n * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                yo[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                yo[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                yo[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                yo[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

// block: f16 d | u8 qs[16]
fn dq_iq4_nl(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_at(b, 0);
        let qs = &b[2..18];
        for j in 0..16 {
            y[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
            y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

// block: f16 d | u16 scales_h | u8 scales_l[4] | u8 qs[128]
fn dq_iq4_xs(data: &[u8], out: &mut [f32]) {
    for (b, y) in data.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
        let d = f16_at(b, 0);
        let scales_h = u16::from_le_bytes([b[2], b[3]]) as u32;
        let scales_l = &b[4..8];
        let qs = &b[8..136];
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u32
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let q = &qs[ib * 16..ib * 16 + 16];
            let yo = &mut y[ib * 32..ib * 32 + 32];
            for j in 0..16 {
                yo[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32;
                yo[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_type_is_an_error_not_zeros() {
        let mut out = vec![1.0f32; 256];
        let data = vec![0u8; 4096];
        assert!(dequantize(GgmlType::Q8K, &data, &mut out).is_err());
        assert!(dequantize(GgmlType::Unknown(99), &data, &mut out).is_err());
    }

    #[test]
    fn short_data_is_an_error() {
        let mut out = vec![0.0f32; 32];
        assert!(dequantize(GgmlType::Q4_0, &[0u8; 17], &mut out).is_err());
    }

    #[test]
    fn partial_block_is_an_error() {
        let mut out = vec![0.0f32; 33];
        assert!(dequantize(GgmlType::Q8_0, &[0u8; 128], &mut out).is_err());
    }

    #[test]
    fn q4_0_element_order_is_low_nibbles_then_high_nibbles() {
        // d = 1.0, qs[j] = (hi << 4) | lo with lo = j, hi = 15 - j
        let mut block = vec![0u8; 18];
        block[..2].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        for j in 0..16u8 {
            block[2 + j as usize] = ((15 - j) << 4) | j;
        }
        let mut out = vec![0.0f32; 32];
        dequantize(GgmlType::Q4_0, &block, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], j as f32 - 8.0);
            assert_eq!(out[j + 16], (15 - j) as f32 - 8.0);
        }
    }

    macro_rules! fixture_test {
        ($name:ident, $ty:expr, $file:literal) => {
            #[test]
            fn $name() {
                let q: &[u8] = include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/quant/",
                    $file,
                    ".q"
                ));
                let f: &[u8] = include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/quant/",
                    $file,
                    ".f32"
                ));
                let expected: Vec<f32> = f
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert_eq!(byte_len($ty, expected.len()).unwrap(), q.len());
                let got = dequantize_vec($ty, q, expected.len()).unwrap();
                // The fixture must not be trivially constant.
                assert!(expected.iter().any(|&v| v != expected[0]));
                for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                    let tol = 1e-6 * e.abs().max(1.0);
                    assert!(
                        (g - e).abs() <= tol,
                        "{} element {}: got {}, reference {}",
                        $file,
                        i,
                        g,
                        e
                    );
                }
            }
        };
    }

    // Reference values come from gguf-py; see scripts/gen_quant_fixtures.py.
    fixture_test!(fixture_f16, GgmlType::F16, "F16");
    fixture_test!(fixture_q4_0, GgmlType::Q4_0, "Q4_0");
    fixture_test!(fixture_q4_1, GgmlType::Q4_1, "Q4_1");
    fixture_test!(fixture_q5_0, GgmlType::Q5_0, "Q5_0");
    fixture_test!(fixture_q5_1, GgmlType::Q5_1, "Q5_1");
    fixture_test!(fixture_q8_0, GgmlType::Q8_0, "Q8_0");
    fixture_test!(fixture_q2_k, GgmlType::Q2K, "Q2_K");
    fixture_test!(fixture_q3_k, GgmlType::Q3K, "Q3_K");
    fixture_test!(fixture_q4_k, GgmlType::Q4K, "Q4_K");
    fixture_test!(fixture_q5_k, GgmlType::Q5K, "Q5_K");
    fixture_test!(fixture_q6_k, GgmlType::Q6K, "Q6_K");
    fixture_test!(fixture_iq4_nl, GgmlType::IQ4NL, "IQ4_NL");
    fixture_test!(fixture_iq4_xs, GgmlType::IQ4XS, "IQ4_XS");
    fixture_test!(fixture_iq1_s, GgmlType::IQ1S, "IQ1_S");
    fixture_test!(fixture_iq1_m, GgmlType::IQ1M, "IQ1_M");
    fixture_test!(fixture_iq2_xxs, GgmlType::IQ2XXS, "IQ2_XXS");
    fixture_test!(fixture_iq2_xs, GgmlType::IQ2XS, "IQ2_XS");
    fixture_test!(fixture_iq2_s, GgmlType::IQ2S, "IQ2_S");
    fixture_test!(fixture_iq3_xxs, GgmlType::IQ3XXS, "IQ3_XXS");
    fixture_test!(fixture_iq3_s, GgmlType::IQ3S, "IQ3_S");
    fixture_test!(fixture_tq1_0, GgmlType::TQ1_0, "TQ1_0");
    fixture_test!(fixture_tq2_0, GgmlType::TQ2_0, "TQ2_0");
    fixture_test!(fixture_mxfp4, GgmlType::MXFP4, "MXFP4");
}
