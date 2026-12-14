//! Fast matrix kernels for the CPU engine.
//!
//! * [`dot_row`] computes `dot(dequantize(row), x)` for one quantized weight
//!   row without materializing the f32 row ("fused" decode + dot). It serves
//!   token-by-token decoding, where every weight is used exactly once.
//! * [`gemm_nt`] multiplies an already decoded f32 weight tile with many
//!   activation vectors at once. It serves prompt evaluation, where each
//!   decoded row is reused for every token. On macOS it calls Accelerate's
//!   `cblas_sgemm`; elsewhere a portable register-blocked loop.
//!
//! Numerics: activations stay f32 (no int8 activation quantization as in
//! llama.cpp). Quantized integers are multiplied by their integer sub-block
//! scales exactly, converted to f32 exactly, and the per-block f16 scale is
//! applied to the partial sum. Offsets and minima (`q - 8`, `- dmin * m`) are
//! applied through precomputed sums of `x` over 32-element groups
//! ([`group_sums`]). The result therefore equals decode-then-dot up to the
//! order of f32 additions.
//!
//! Every kernel exists as portable scalar code (used on non-aarch64 targets
//! and as a test oracle) and, on aarch64, as NEON code.

use crate::model::gguf::GgmlType;

/// Whether the engine should use [`dot_row`] for this type: there is a fused
/// kernel for it and it is faster than decode-then-dot on this target.
///
/// Only the NEON kernels are. The portable scalar kernels measured slower
/// than the vectorized decode + dot they replace (Apple M3), so other
/// targets keep the existing path; the scalar kernels still serve as the
/// fallback of [`dot_row`] and as a test oracle.
pub fn supported(dtype: GgmlType) -> bool {
    cfg!(target_arch = "aarch64") && has_kernel(dtype)
}

/// Whether [`dot_row`] can handle this type at all.
fn has_kernel(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
    )
}

/// Sums of `x` over consecutive 32-element groups, as [`dot_row`] needs them.
pub fn group_sums(x: &[f32], out: &mut Vec<f32>) {
    out.clear();
    out.extend(x.chunks_exact(32).map(|c| {
        let mut s = [0.0f32; 8];
        for part in c.chunks_exact(8) {
            for (a, v) in s.iter_mut().zip(part) {
                *a += v;
            }
        }
        s.iter().sum::<f32>()
    }));
}

/// `dot(dequantize(dtype, row), x)` without decoding the row to memory.
///
/// `x.len()` must be a whole number of blocks of `dtype`, `row` must hold at
/// least that many blocks, and `sums` must be `group_sums(x)`.
///
/// # Panics
/// If there is no kernel for `dtype` or the lengths do not match.
pub fn dot_row(dtype: GgmlType, row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
    assert!(has_kernel(dtype), "no fused kernel for {:?}", dtype);
    let (block, bytes) = dtype.block_layout().expect("supported types have a layout");
    assert!(
        x.len().is_multiple_of(block),
        "row length is not a whole number of blocks"
    );
    let nb = x.len() / block;
    assert!(row.len() >= nb * bytes, "quantized row too short");
    assert_eq!(sums.len(), x.len() / 32, "sums must be group_sums(x)");
    let row = &row[..nb * bytes];

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline, so the target feature
        // the kernels are compiled for is always present. The kernels do
        // bounds-checked slicing; lengths were validated above.
        unsafe { neon::dot_row(dtype, row, x, sums) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar::dot_row(dtype, row, x, sums)
    }
}

/// `c[i * ldc + j] = dot(a[i * k..(i + 1) * k], b[j * k..(j + 1) * k])` for
/// `i < m`, `j < n`; that is `C = A · Bᵀ` with row-major A (m×k) and B (n×k).
///
/// # Panics
/// If a slice is too short or `ldc < n`.
pub fn gemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldc >= n, "ldc smaller than n");
    assert!(a.len() >= m * k, "A too short");
    assert!(b.len() >= n * k, "B too short");
    assert!(c.len() >= (m - 1) * ldc + n, "C too short");
    if k == 0 {
        for i in 0..m {
            c[i * ldc..i * ldc + n].fill(0.0);
        }
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if accelerate::sgemm_nt(m, n, k, a, b, c, ldc).is_some() {
            return;
        }
    }
    gemm_nt_portable(m, n, k, a, b, c, ldc);
}

/// Thread pool on which callers should run [`gemm_nt`] tiles, separate from
/// rayon's global pool.
///
/// On macOS `gemm_nt` uses Accelerate, which runs on the Apple matrix
/// coprocessor. Once the global pool's threads had run it during a prompt,
/// the token-by-token decoding that followed (which runs on those threads)
/// measured about 20% slower on an M3 Max (Qwen2.5 0.5B, median of 6 runs:
/// 40 vs 48 tok/s). Limiting Accelerate to one thread did not help;
/// keeping its calls on separate threads did. Same size as the global pool;
/// its threads sleep while no prompt is being evaluated.
pub fn gemm_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads())
            .thread_name(|i| format!("ssd-llm-gemm-{}", i))
            .build()
            .expect("cannot start the matrix-product thread pool")
    })
}

/// Portable `C = A · Bᵀ`: one 16-accumulator dot product per output, the
/// same loop the engine used before this module existed. (A 1x4
/// register-blocked variant measured slower on Apple M3.)
fn gemm_nt_portable(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        for (j, cv) in c[i * ldc..i * ldc + n].iter_mut().enumerate() {
            *cv = dot16(ar, &b[j * k..(j + 1) * k]);
        }
    }
}

/// Dot product with 16 independent accumulators so it vectorizes.
#[inline]
fn dot16(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 16;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f32; L];
    let ca = a.chunks_exact(L);
    let cb = b.chunks_exact(L);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..L {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[cfg(target_os = "macos")]
mod accelerate {
    use std::os::raw::c_int;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
    }

    /// `C = A · Bᵀ` through Accelerate. `None` if a dimension does not fit
    /// the BLAS integer type (the caller then uses the portable loop).
    pub(super) fn sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        ldc: usize,
    ) -> Option<()> {
        let mi = c_int::try_from(m).ok()?;
        let ni = c_int::try_from(n).ok()?;
        let ki = c_int::try_from(k).ok()?;
        let ldci = c_int::try_from(ldc).ok()?;
        // Bounds the caller (`gemm_nt`) already asserted; repeated here so
        // this function's safety does not depend on its caller.
        assert!(m > 0 && n > 0 && k > 0 && ldc >= n);
        assert!(a.len() >= m * k && b.len() >= n * k && c.len() >= (m - 1) * ldc + n);
        // SAFETY: row-major A is m×k with lda = k and B is n×k with ldb = k,
        // both fully inside their slices (asserted above). C is written at
        // c[i * ldc + j] for i < m, j < n; the largest index is
        // (m - 1) * ldc + n - 1 < c.len(). The slices do not overlap because
        // `c` is a unique borrow. alpha = 1, beta = 0: C is only written.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                mi,
                ni,
                ki,
                1.0,
                a.as_ptr(),
                ki,
                b.as_ptr(),
                ki,
                0.0,
                c.as_mut_ptr(),
                ldci,
            );
        }
        Some(())
    }
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

/// Unpack the 6-bit (scale, min) pair `j` of a Q4_K / Q5_K block
/// (same as ggml's `get_scale_min_k4`).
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

/// Portable kernels. Same algebra as the NEON ones.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
mod scalar {
    use super::{f16_at, scale_min_k4};
    use crate::model::gguf::GgmlType;

    pub(super) fn dot_row(dtype: GgmlType, row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        match dtype {
            GgmlType::Q4_0 => q4_0(row, x, sums),
            GgmlType::Q5_0 => q5_0(row, x, sums),
            GgmlType::Q8_0 => q8_0(row, x),
            GgmlType::Q4K => q4_k(row, x, sums),
            GgmlType::Q5K => q5_k(row, x, sums),
            GgmlType::Q6K => q6_k(row, x),
            other => unreachable!("no fused kernel for {:?}", other),
        }
    }

    // y = d * (q - 8)  =>  sum = d * (Σ q·x - 8 Σx)
    fn q4_0(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for ((b, xb), &s) in row.chunks_exact(18).zip(x.chunks_exact(32)).zip(sums) {
            let d = f16_at(b, 0);
            let mut acc = [0.0f32; 16];
            for j in 0..16 {
                acc[j] += (b[2 + j] & 0x0F) as f32 * xb[j];
                acc[j] += (b[2 + j] >> 4) as f32 * xb[j + 16];
            }
            total += d * (acc.iter().sum::<f32>() - 8.0 * s);
        }
        total
    }

    // y = d * (q - 16) with a fifth bit from qh
    fn q5_0(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for ((b, xb), &s) in row.chunks_exact(22).zip(x.chunks_exact(32)).zip(sums) {
            let d = f16_at(b, 0);
            let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            let qs = &b[6..22];
            let mut acc = [0.0f32; 16];
            for j in 0..16 {
                let lo = (qs[j] & 0x0F) as u32 | ((qh >> j) & 1) << 4;
                let hi = (qs[j] >> 4) as u32 | ((qh >> (j + 16)) & 1) << 4;
                acc[j] += lo as f32 * xb[j];
                acc[j] += hi as f32 * xb[j + 16];
            }
            total += d * (acc.iter().sum::<f32>() - 16.0 * s);
        }
        total
    }

    fn q8_0(row: &[u8], x: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for (b, xb) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
            let d = f16_at(b, 0);
            let mut acc = [0.0f32; 16];
            for j in 0..16 {
                acc[j] += (b[2 + j] as i8) as f32 * xb[j];
                acc[j] += (b[18 + j] as i8) as f32 * xb[j + 16];
            }
            total += d * acc.iter().sum::<f32>();
        }
        total
    }

    // y = d * sc * q - dmin * m  =>  sum = d Σ (sc q)·x - dmin Σ m Σx
    fn q4_k(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for ((b, xb), s) in row
            .chunks_exact(144)
            .zip(x.chunks_exact(256))
            .zip(sums.chunks_exact(8))
        {
            let d = f16_at(b, 0);
            let dmin = f16_at(b, 2);
            let scales = &b[4..16];
            let mut acc = [0.0f32; 16];
            let mut mins = 0.0f32;
            for j in 0..4 {
                let q = &b[16 + 32 * j..48 + 32 * j];
                let (sc1, m1) = scale_min_k4(2 * j, scales);
                let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
                mins += m1 as f32 * s[2 * j] + m2 as f32 * s[2 * j + 1];
                let xo = &xb[64 * j..64 * j + 64];
                for l in 0..32 {
                    let w1 = (q[l] & 0x0F) as u32 * sc1 as u32;
                    let w2 = (q[l] >> 4) as u32 * sc2 as u32;
                    acc[l % 16] += w1 as f32 * xo[l];
                    acc[l % 16] += w2 as f32 * xo[l + 32];
                }
            }
            total += d * acc.iter().sum::<f32>() - dmin * mins;
        }
        total
    }

    fn q5_k(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for ((b, xb), s) in row
            .chunks_exact(176)
            .zip(x.chunks_exact(256))
            .zip(sums.chunks_exact(8))
        {
            let d = f16_at(b, 0);
            let dmin = f16_at(b, 2);
            let scales = &b[4..16];
            let qh = &b[16..48];
            let mut acc = [0.0f32; 16];
            let mut mins = 0.0f32;
            for j in 0..4 {
                let ql = &b[48 + 32 * j..80 + 32 * j];
                let (sc1, m1) = scale_min_k4(2 * j, scales);
                let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
                mins += m1 as f32 * s[2 * j] + m2 as f32 * s[2 * j + 1];
                let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
                let xo = &xb[64 * j..64 * j + 64];
                for l in 0..32 {
                    let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                    let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                    let w1 = ((ql[l] & 0x0F) as u32 + h1) * sc1 as u32;
                    let w2 = ((ql[l] >> 4) as u32 + h2) * sc2 as u32;
                    acc[l % 16] += w1 as f32 * xo[l];
                    acc[l % 16] += w2 as f32 * xo[l + 32];
                }
            }
            total += d * acc.iter().sum::<f32>() - dmin * mins;
        }
        total
    }

    // y = d * sc * (q - 32) with signed 8-bit sub-block scales
    fn q6_k(row: &[u8], x: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for (b, xb) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
            let d = f16_at(b, 208);
            let mut acc = [0.0f32; 16];
            for n in 0..2 {
                let ql = &b[64 * n..64 * n + 64];
                let qh = &b[128 + 32 * n..160 + 32 * n];
                let sc = &b[192 + 8 * n..200 + 8 * n];
                let xo = &xb[128 * n..128 * n + 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    let a = &mut acc[l % 16];
                    *a += (q1 * (sc[is] as i8) as i32) as f32 * xo[l];
                    *a += (q2 * (sc[is + 2] as i8) as i32) as f32 * xo[l + 32];
                    *a += (q3 * (sc[is + 4] as i8) as i32) as f32 * xo[l + 64];
                    *a += (q4 * (sc[is + 6] as i8) as i32) as f32 * xo[l + 96];
                }
            }
            total += d * acc.iter().sum::<f32>();
        }
        total
    }
}

/// NEON kernels. Every function is compiled with the `neon` target feature,
/// which every aarch64 CPU has; arithmetic intrinsics are then safe to call,
/// and only the loads below need `unsafe`.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{f16_at, scale_min_k4};
    use crate::model::gguf::GgmlType;
    use std::arch::aarch64::*;

    /// A fixed-size view of `s[o..o + N]` (bounds-checked).
    #[inline(always)]
    fn arr<T, const N: usize>(s: &[T], o: usize) -> &[T; N] {
        s[o..o + N].try_into().expect("slice has length N")
    }

    #[inline(always)]
    fn ld_u8(a: &[u8; 16]) -> uint8x16_t {
        // SAFETY: `a` is 16 readable bytes; vld1q_u8 has no alignment
        // requirement; NEON is baseline on aarch64.
        unsafe { vld1q_u8(a.as_ptr()) }
    }

    #[inline(always)]
    fn ld_f32(a: &[f32; 4]) -> float32x4_t {
        // SAFETY: `a` is 4 readable f32; vld1q_f32 needs only f32 alignment,
        // which a `&[f32; 4]` has; NEON is baseline on aarch64.
        unsafe { vld1q_f32(a.as_ptr()) }
    }

    /// `acc += f32(w) * x` for 16 unsigned 16-bit weights in two halves.
    #[target_feature(enable = "neon")]
    #[inline]
    fn fma16_u16(acc: &mut [float32x4_t; 4], w0: uint16x8_t, w1: uint16x8_t, x: &[f32; 16]) {
        let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0)));
        let f1 = vcvtq_f32_u32(vmovl_high_u16(w0));
        let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1)));
        let f3 = vcvtq_f32_u32(vmovl_high_u16(w1));
        acc[0] = vfmaq_f32(acc[0], f0, ld_f32(arr(x, 0)));
        acc[1] = vfmaq_f32(acc[1], f1, ld_f32(arr(x, 4)));
        acc[2] = vfmaq_f32(acc[2], f2, ld_f32(arr(x, 8)));
        acc[3] = vfmaq_f32(acc[3], f3, ld_f32(arr(x, 12)));
    }

    /// `acc += f32(w) * x` for 16 signed 16-bit weights in two halves.
    #[target_feature(enable = "neon")]
    #[inline]
    fn fma16_s16(acc: &mut [float32x4_t; 4], w0: int16x8_t, w1: int16x8_t, x: &[f32; 16]) {
        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0)));
        let f1 = vcvtq_f32_s32(vmovl_high_s16(w0));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1)));
        let f3 = vcvtq_f32_s32(vmovl_high_s16(w1));
        acc[0] = vfmaq_f32(acc[0], f0, ld_f32(arr(x, 0)));
        acc[1] = vfmaq_f32(acc[1], f1, ld_f32(arr(x, 4)));
        acc[2] = vfmaq_f32(acc[2], f2, ld_f32(arr(x, 8)));
        acc[3] = vfmaq_f32(acc[3], f3, ld_f32(arr(x, 12)));
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn fma16_u8(acc: &mut [float32x4_t; 4], q: uint8x16_t, x: &[f32; 16]) {
        fma16_u16(acc, vmovl_u8(vget_low_u8(q)), vmovl_high_u8(q), x);
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn fma16_s8(acc: &mut [float32x4_t; 4], q: int8x16_t, x: &[f32; 16]) {
        fma16_s16(acc, vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q), x);
    }

    /// `acc += f32(q * s) * x` for 16 unsigned bytes and one unsigned scale.
    #[target_feature(enable = "neon")]
    #[inline]
    fn fma16_u8_scaled(acc: &mut [float32x4_t; 4], q: uint8x16_t, s: uint8x16_t, x: &[f32; 16]) {
        let w0 = vmull_u8(vget_low_u8(q), vget_low_u8(s));
        let w1 = vmull_high_u8(q, s);
        fma16_u16(acc, w0, w1, x);
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn sum4(a: &[float32x4_t; 4]) -> float32x4_t {
        vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3]))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn zero4() -> [float32x4_t; 4] {
        [vdupq_n_f32(0.0); 4]
    }

    #[target_feature(enable = "neon")]
    pub(super) fn dot_row(dtype: GgmlType, row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        match dtype {
            GgmlType::Q4_0 => q4_0(row, x, sums),
            GgmlType::Q5_0 => q5_0(row, x, sums),
            GgmlType::Q8_0 => q8_0(row, x),
            GgmlType::Q4K => q4_k(row, x, sums),
            GgmlType::Q5K => q5_k(row, x, sums),
            GgmlType::Q6K => q6_k(row, x),
            other => unreachable!("no fused kernel for {:?}", other),
        }
    }

    #[target_feature(enable = "neon")]
    fn q4_0(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let m4 = vdupq_n_u8(0x0F);
        let mut total = vdupq_n_f32(0.0);
        let mut offset = 0.0f32;
        for ((b, xb), &s) in row.chunks_exact(18).zip(x.chunks_exact(32)).zip(sums) {
            let d = f16_at(b, 0);
            let q = ld_u8(arr(b, 2));
            let mut acc = zero4();
            fma16_u8(&mut acc, vandq_u8(q, m4), arr(xb, 0));
            fma16_u8(&mut acc, vshrq_n_u8::<4>(q), arr(xb, 16));
            total = vfmaq_n_f32(total, sum4(&acc), d);
            offset += d * s;
        }
        vaddvq_f32(total) - 8.0 * offset
    }

    #[target_feature(enable = "neon")]
    fn q5_0(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        // Byte k of the spread qh vector selects qh byte IDX[k]; BIT[k] then
        // picks the bit for element k.
        const IDX_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        const IDX_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (idx_lo, idx_hi, bit) = (ld_u8(&IDX_LO), ld_u8(&IDX_HI), ld_u8(&BIT));
        let m4 = vdupq_n_u8(0x0F);
        let b16 = vdupq_n_u8(0x10);
        let mut total = vdupq_n_f32(0.0);
        let mut offset = 0.0f32;
        for ((b, xb), &s) in row.chunks_exact(22).zip(x.chunks_exact(32)).zip(sums) {
            let d = f16_at(b, 0);
            let qh =
                vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([b[2], b[3], b[4], b[5]])));
            let h_lo = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, idx_lo), bit), b16);
            let h_hi = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, idx_hi), bit), b16);
            let q = ld_u8(arr(b, 6));
            let mut acc = zero4();
            fma16_u8(&mut acc, vorrq_u8(vandq_u8(q, m4), h_lo), arr(xb, 0));
            fma16_u8(&mut acc, vorrq_u8(vshrq_n_u8::<4>(q), h_hi), arr(xb, 16));
            total = vfmaq_n_f32(total, sum4(&acc), d);
            offset += d * s;
        }
        vaddvq_f32(total) - 16.0 * offset
    }

    #[target_feature(enable = "neon")]
    fn q8_0(row: &[u8], x: &[f32]) -> f32 {
        let mut total = vdupq_n_f32(0.0);
        for (b, xb) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
            let d = f16_at(b, 0);
            let mut acc = zero4();
            fma16_s8(&mut acc, vreinterpretq_s8_u8(ld_u8(arr(b, 2))), arr(xb, 0));
            fma16_s8(
                &mut acc,
                vreinterpretq_s8_u8(ld_u8(arr(b, 18))),
                arr(xb, 16),
            );
            total = vfmaq_n_f32(total, sum4(&acc), d);
        }
        vaddvq_f32(total)
    }

    #[target_feature(enable = "neon")]
    fn q4_k(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let m4 = vdupq_n_u8(0x0F);
        let mut total = vdupq_n_f32(0.0);
        let mut min_total = 0.0f32;
        for ((b, xb), s) in row
            .chunks_exact(144)
            .zip(x.chunks_exact(256))
            .zip(sums.chunks_exact(8))
        {
            let b: &[u8; 144] = arr(b, 0);
            let xb: &[f32; 256] = arr(xb, 0);
            let d = f16_at(b, 0);
            let dmin = f16_at(b, 2);
            let scales = &b[4..16];
            let mut acc_lo = zero4();
            let mut acc_hi = zero4();
            let mut mins = 0.0f32;
            for j in 0..4 {
                let (sc1, m1) = scale_min_k4(2 * j, scales);
                let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
                mins += m1 as f32 * s[2 * j] + m2 as f32 * s[2 * j + 1];
                let (s1, s2) = (vdupq_n_u8(sc1), vdupq_n_u8(sc2));
                for h in 0..2 {
                    let q = ld_u8(arr(b, 16 + 32 * j + 16 * h));
                    let xo = 64 * j + 16 * h;
                    fma16_u8_scaled(&mut acc_lo, vandq_u8(q, m4), s1, arr(xb, xo));
                    fma16_u8_scaled(&mut acc_hi, vshrq_n_u8::<4>(q), s2, arr(xb, xo + 32));
                }
            }
            let blk = vaddq_f32(sum4(&acc_lo), sum4(&acc_hi));
            total = vfmaq_n_f32(total, blk, d);
            min_total += dmin * mins;
        }
        vaddvq_f32(total) - min_total
    }

    #[target_feature(enable = "neon")]
    fn q5_k(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
        let m4 = vdupq_n_u8(0x0F);
        let b16 = vdupq_n_u8(0x10);
        let mut total = vdupq_n_f32(0.0);
        let mut min_total = 0.0f32;
        for ((b, xb), s) in row
            .chunks_exact(176)
            .zip(x.chunks_exact(256))
            .zip(sums.chunks_exact(8))
        {
            let b: &[u8; 176] = arr(b, 0);
            let xb: &[f32; 256] = arr(xb, 0);
            let d = f16_at(b, 0);
            let dmin = f16_at(b, 2);
            let scales = &b[4..16];
            let qh = [ld_u8(arr(b, 16)), ld_u8(arr(b, 32))];
            let mut acc_lo = zero4();
            let mut acc_hi = zero4();
            let mut mins = 0.0f32;
            for j in 0..4 {
                let (sc1, m1) = scale_min_k4(2 * j, scales);
                let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
                mins += m1 as f32 * s[2 * j] + m2 as f32 * s[2 * j + 1];
                let (s1, s2) = (vdupq_n_u8(sc1), vdupq_n_u8(sc2));
                let (u1, u2) = (vdupq_n_u8(1 << (2 * j)), vdupq_n_u8(2 << (2 * j)));
                for (h, &qhv) in qh.iter().enumerate() {
                    let q = ld_u8(arr(b, 48 + 32 * j + 16 * h));
                    let h1 = vandq_u8(vtstq_u8(qhv, u1), b16);
                    let h2 = vandq_u8(vtstq_u8(qhv, u2), b16);
                    let lo = vorrq_u8(vandq_u8(q, m4), h1);
                    let hi = vorrq_u8(vshrq_n_u8::<4>(q), h2);
                    let xo = 64 * j + 16 * h;
                    fma16_u8_scaled(&mut acc_lo, lo, s1, arr(xb, xo));
                    fma16_u8_scaled(&mut acc_hi, hi, s2, arr(xb, xo + 32));
                }
            }
            let blk = vaddq_f32(sum4(&acc_lo), sum4(&acc_hi));
            total = vfmaq_n_f32(total, blk, d);
            min_total += dmin * mins;
        }
        vaddvq_f32(total) - min_total
    }

    #[target_feature(enable = "neon")]
    fn q6_k(row: &[u8], x: &[f32]) -> f32 {
        let m4 = vdupq_n_u8(0x0F);
        let m30 = vdupq_n_u8(0x30);
        let m3 = vdupq_n_u8(0x03);
        let c32 = vdupq_n_s8(32);
        let mut total = vdupq_n_f32(0.0);
        for (b, xb) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
            let b: &[u8; 210] = arr(b, 0);
            let xb: &[f32; 256] = arr(xb, 0);
            let d = f16_at(b, 208);
            let mut acc_a = zero4();
            let mut acc_b = zero4();
            for n in 0..2 {
                let sc = &b[192 + 8 * n..200 + 8 * n];
                for h in 0..2 {
                    let ql_a = ld_u8(arr(b, 64 * n + 16 * h));
                    let ql_b = ld_u8(arr(b, 64 * n + 32 + 16 * h));
                    let qh = ld_u8(arr(b, 128 + 32 * n + 16 * h));
                    let q1 = vorrq_u8(vandq_u8(ql_a, m4), vshlq_n_u8::<4>(vandq_u8(qh, m3)));
                    let q2 = vorrq_u8(vandq_u8(ql_b, m4), vandq_u8(vshlq_n_u8::<2>(qh), m30));
                    let q3 = vorrq_u8(vshrq_n_u8::<4>(ql_a), vandq_u8(qh, m30));
                    let q4 = vorrq_u8(vshrq_n_u8::<4>(ql_b), vandq_u8(vshrq_n_u8::<2>(qh), m30));
                    let xo = 128 * n + 16 * h;
                    for (k, q) in [q1, q2, q3, q4].into_iter().enumerate() {
                        let qs = vsubq_s8(vreinterpretq_s8_u8(q), c32);
                        let s = vdupq_n_s8(sc[h + 2 * k] as i8);
                        let w0 = vmull_s8(vget_low_s8(qs), vget_low_s8(s));
                        let w1 = vmull_high_s8(qs, s);
                        let acc = if k % 2 == 0 { &mut acc_a } else { &mut acc_b };
                        fma16_s16(acc, w0, w1, arr(xb, xo + 32 * k));
                    }
                }
            }
            let blk = vaddq_f32(sum4(&acc_a), sum4(&acc_b));
            total = vfmaq_n_f32(total, blk, d);
        }
        vaddvq_f32(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::quant;

    /// Small deterministic PRNG (xorshift64*), so tests need no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn f32(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    /// Random blocks of `dtype` whose f16 scale fields hold small finite
    /// values (random bits there would give NaN, Inf or huge scales).
    fn random_row(dtype: GgmlType, nb: usize, rng: &mut Rng) -> Vec<u8> {
        let (_, bytes) = dtype.block_layout().unwrap();
        let mut row: Vec<u8> = (0..nb * bytes).map(|_| rng.next() as u8).collect();
        for b in row.chunks_exact_mut(bytes) {
            for &off in f16_fields(dtype) {
                let v = half::f16::from_f32(rng.f32() * 0.05);
                b[off..off + 2].copy_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        row
    }

    /// Byte offsets of the f16 scale fields in a block.
    fn f16_fields(dtype: GgmlType) -> &'static [usize] {
        match dtype {
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => &[0],
            GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => unreachable!(),
        }
    }

    const TYPES: [GgmlType; 6] = [
        GgmlType::Q4_0,
        GgmlType::Q5_0,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ];

    /// Compare a kernel with decode-then-dot (in f64) on random rows,
    /// including rows that start at odd byte offsets.
    fn check(kernel: fn(GgmlType, &[u8], &[f32], &[f32]) -> f32, name: &str) {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for dtype in TYPES {
            let (block, bytes) = dtype.block_layout().unwrap();
            for &nb in &[1usize, 3, 8] {
                for offset in [0usize, 1, 3] {
                    let cols = nb * block;
                    let row = random_row(dtype, nb, &mut rng);
                    let mut buf = vec![0u8; offset];
                    buf.extend_from_slice(&row);
                    let qrow = &buf[offset..offset + nb * bytes];
                    let x: Vec<f32> = (0..cols).map(|_| rng.f32() * 3.0).collect();
                    let mut sums = Vec::new();
                    group_sums(&x, &mut sums);

                    let mut w = vec![0.0f32; cols];
                    quant::dequantize(dtype, qrow, &mut w).unwrap();
                    let exact: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let mag: f64 = w
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| (*a as f64 * *b as f64).abs())
                        .sum();
                    let got = kernel(dtype, qrow, &x, &sums) as f64;
                    assert!(
                        (got - exact).abs() <= 1e-5 * mag + 1e-6,
                        "{} {:?} nb={} offset={}: got {}, decode+dot {} (Σ|w·x| = {})",
                        name,
                        dtype,
                        nb,
                        offset,
                        got,
                        exact,
                        mag
                    );
                }
            }
        }
    }

    #[test]
    fn dispatched_kernels_match_decode_then_dot() {
        check(dot_row, "dot_row");
    }

    #[test]
    fn scalar_kernels_match_decode_then_dot() {
        check(scalar::dot_row, "scalar");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_kernels_match_decode_then_dot() {
        fn k(dtype: GgmlType, row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { neon::dot_row(dtype, row, x, sums) }
        }
        check(k, "neon");
    }

    #[test]
    fn kernels_handle_extreme_quant_values() {
        // All-ones / all-zero quant bits hit the largest and smallest codes.
        for dtype in TYPES {
            let (block, bytes) = dtype.block_layout().unwrap();
            for fill in [0x00u8, 0xFF] {
                let mut rng = Rng(7);
                let mut row = random_row(dtype, 2, &mut rng);
                let scales = row.clone();
                row.fill(fill);
                // Restore the f16 scales so values stay finite.
                for (b, s) in row.chunks_exact_mut(bytes).zip(scales.chunks_exact(bytes)) {
                    for &off in f16_fields(dtype) {
                        b[off..off + 2].copy_from_slice(&s[off..off + 2]);
                    }
                }
                let x: Vec<f32> = (0..2 * block).map(|i| (i % 7) as f32 - 3.0).collect();
                let mut sums = Vec::new();
                group_sums(&x, &mut sums);
                let mut w = vec![0.0f32; 2 * block];
                quant::dequantize(dtype, &row, &mut w).unwrap();
                let exact: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                let mag: f64 = w
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (*a as f64 * *b as f64).abs())
                    .sum();
                for got in [
                    dot_row(dtype, &row, &x, &sums),
                    scalar::dot_row(dtype, &row, &x, &sums),
                ] {
                    assert!(
                        (got as f64 - exact).abs() <= 1e-5 * mag + 1e-6,
                        "{:?} fill {:#x}: got {}, expected {}",
                        dtype,
                        fill,
                        got,
                        exact
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_nt_matches_naive() {
        let mut rng = Rng(42);
        for &(m, n, k, ldc) in &[
            (1, 1, 1, 1),
            (5, 7, 33, 9),
            (16, 128, 256, 130),
            (3, 4, 8, 4),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.f32()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| rng.f32()).collect();
            let mut c = vec![f32::NAN; (m - 1) * ldc + n];
            let mut cp = c.clone();
            gemm_nt(m, n, k, &a, &b, &mut c, ldc);
            gemm_nt_portable(m, n, k, &a, &b, &mut cp, ldc);
            for i in 0..m {
                for j in 0..n {
                    let e: f64 = (0..k)
                        .map(|kk| a[i * k + kk] as f64 * b[j * k + kk] as f64)
                        .sum();
                    let mag: f64 = (0..k)
                        .map(|kk| (a[i * k + kk] as f64 * b[j * k + kk] as f64).abs())
                        .sum();
                    for (got, which) in [(c[i * ldc + j], "gemm_nt"), (cp[i * ldc + j], "portable")]
                    {
                        assert!(
                            (got as f64 - e).abs() <= 1e-5 * mag + 1e-6,
                            "{} m={} n={} k={} ({}, {}): got {}, expected {}",
                            which,
                            m,
                            n,
                            k,
                            i,
                            j,
                            got,
                            e
                        );
                    }
                }
            }
        }
    }

    /// Single-threaded kernel timings on real row sizes. Run with
    /// `cargo test --release qdot::tests::bench_kernels -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_kernels() {
        use std::time::Instant;
        let mut rng = Rng(99);
        for dtype in TYPES {
            let (block, bytes) = dtype.block_layout().unwrap();
            for cols in [2048usize, 8192] {
                let rows = (1 << 22) / cols; // 4M weights
                let nb = cols / block;
                let mat = random_row(dtype, nb * rows, &mut rng);
                let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
                let mut sums = Vec::new();
                group_sums(&x, &mut sums);
                let mut scratch = vec![0.0f32; cols];
                let time = |f: &mut dyn FnMut() -> f32| {
                    let mut best = f64::MAX;
                    let mut sink = 0.0;
                    for _ in 0..7 {
                        let t = Instant::now();
                        sink += f();
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    std::hint::black_box(sink);
                    (rows * cols) as f64 / best / 1e9
                };
                let old = time(&mut || {
                    let mut s = 0.0;
                    for r in mat.chunks_exact(nb * bytes) {
                        quant::dequantize(dtype, r, &mut scratch).unwrap();
                        s += crate::inference::engine::dot(&scratch, &x);
                    }
                    s
                });
                let fused = time(&mut || {
                    mat.chunks_exact(nb * bytes)
                        .map(|r| dot_row(dtype, r, &x, &sums))
                        .sum()
                });
                let sc = time(&mut || {
                    mat.chunks_exact(nb * bytes)
                        .map(|r| scalar::dot_row(dtype, r, &x, &sums))
                        .sum()
                });
                println!(
                    "{:?} cols={}: decode+dot {:.2}  fused {:.2}  scalar-fused {:.2} Gweights/s",
                    dtype, cols, old, fused, sc
                );
            }
        }
    }
}
