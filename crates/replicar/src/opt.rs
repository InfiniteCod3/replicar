//! Shared small linear-system, Levenberg-Marquardt, and safeguarded Good Broyden helpers.

#[inline]
pub(crate) fn clamp_side(raw: f32, lim: f32) -> i8 {
    if raw <= -lim {
        -1
    } else if raw >= lim {
        1
    } else {
        0
    }
}

/// Solves a small symmetric positive-definite `dim x dim` linear system (`dim <= N`) in `f64` via
/// Gaussian elimination with partial pivoting (`|pivot| < 1e-12` or non-finite -> `None`).
#[inline]
pub(crate) fn solve_small<const N: usize>(
    mut a: [[f64; N]; N],
    mut b: [f64; N],
    dim: usize,
) -> Option<[f64; N]> {
    for col in 0..dim {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().take(dim).skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if !max_val.is_finite() || max_val < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..dim {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..dim {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; N];
    for row in (0..dim).rev() {
        let mut sum = b[row];
        for k in (row + 1)..dim {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Solves a small `dim x dim` linear system (`dim <= N`) in `f32` via Gaussian elimination with
/// partial pivoting (`|pivot| < tol` or non-finite -> `None`).
#[inline]
pub(crate) fn solve_small_f32<const N: usize>(
    mut a: [[f32; N]; N],
    mut b: [f32; N],
    dim: usize,
    tol: f32,
) -> Option<[f32; N]> {
    for col in 0..dim {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().take(dim).skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if !max_val.is_finite() || max_val < tol {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..dim {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..dim {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f32; N];
    for row in (0..dim).rev() {
        let mut sum = b[row];
        for k in (row + 1)..dim {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Linear-model predicted reduction `m(u_old) - m(u_new)` for column-major `jac: [[f32; M]; N]`
/// over active rows `0..r_len` and parameters `0..dim`, including diagonal prior `prior_w[j]^2 * u[j]^2`.
pub(crate) fn lm_predicted_reduction_col_f32<const M: usize, const N: usize>(
    jac: &[[f32; M]; N],
    r_len: usize,
    dim: usize,
    u_old: &[f32; N],
    u_new: &[f32; N],
    r_old: &[f32; M],
    prior_w: &[f32; N],
) -> f32 {
    let r_len = r_len.min(M);
    let dim = dim.min(N);
    let mut pred_red = 0.0f32;
    for i in 0..r_len {
        let mut js = 0.0f32;
        for j in 0..dim {
            let sj = u_new[j] - u_old[j];
            if sj != 0.0 {
                js += jac[j][i] * sj;
            }
        }
        pred_red -= js * (2.0 * r_old[i] + js);
    }
    for j in 0..dim {
        let sj = u_new[j] - u_old[j];
        if sj != 0.0 {
            let pw2 = prior_w[j] * prior_w[j];
            pred_red -= pw2 * sj * (u_old[j] + u_new[j]);
        }
    }
    pred_red
}

/// Linear-model predicted reduction of `||r||^2 + sum_j (prior_w(j) * u[j])^2` for flat
/// column-major `jac` (`dim * res_dim`), computed from accumulated quadratic deltas in `f64`.
#[inline]
pub(crate) fn lm_predicted_reduction_delta_f64(
    jac: &[f32],
    dim: usize,
    res_dim: usize,
    prior_w: impl Fn(usize) -> f32,
    u_old: &[f32],
    s: &[f32],
    r_old: &[f32],
) -> f64 {
    let mut delta_res = 0.0f64;
    for k in 0..res_dim {
        let mut js_k = 0.0f64;
        for j in 0..dim {
            let sj = s[j];
            if sj != 0.0 {
                js_k += f64::from(jac[j * res_dim + k]) * f64::from(sj);
            }
        }
        delta_res += js_k * (2.0 * f64::from(r_old[k]) + js_k);
    }
    let mut delta_pri = 0.0f64;
    for j in 0..dim {
        let sj = f64::from(s[j]);
        if sj != 0.0 {
            let pw = f64::from(prior_w(j));
            delta_pri += pw * pw * sj * (2.0 * f64::from(u_old[j]) + sj);
        }
    }
    let pred = -(delta_res + delta_pri);
    if pred.is_finite() { pred } else { 0.0 }
}

/// Linear-model predicted reduction of `||r||^2 + sum_j (prior_w(j) * u[j])^2` for flat
/// column-major `jac` (`dim * res_dim`), computed via explicit `||r||^2 - ||r + J s||^2` in `f64`.
#[inline]
pub(crate) fn lm_predicted_reduction_sq_f64(
    jac: &[f32],
    dim: usize,
    res_dim: usize,
    prior_w: impl Fn(usize) -> f32,
    u: &[f32],
    s: &[f32],
    res: &[f32],
) -> f64 {
    let mut pred = 0.0f64;
    for k in 0..res_dim {
        let rk = f64::from(res[k]);
        let mut js = 0.0f64;
        for j in 0..dim {
            let sj = f64::from(s[j]);
            if sj != 0.0 {
                js += f64::from(jac[j * res_dim + k]) * sj;
            }
        }
        pred += rk * rk - (rk + js) * (rk + js);
    }
    for j in 0..dim {
        let pw = f64::from(prior_w(j));
        let uj = f64::from(u[j]);
        let un = uj + f64::from(s[j]);
        pred += pw * pw * (uj * uj - un * un);
    }
    pred
}

#[inline]
pub(crate) fn invalidate_broyden(
    jac_valid: &mut bool,
    jac_is_broyden: &mut bool,
    refreshes: &mut usize,
    trials: &mut usize,
) {
    *jac_valid = false;
    *jac_is_broyden = false;
    if *refreshes < 1 {
        *refreshes += 1;
        *trials -= 1;
    }
}

/// Solves `(J^T J + diag(prior_w^2 + lambda)) delta = -(J^T r + prior_w^2 * u)` for column-major
/// `jac: [[f32; M]; N]`, rejecting tiny or non-finite steps (`||delta||^2 < 1e-6`).
pub(crate) fn solve_lm_step_col_f32<const M: usize, const N: usize>(
    jac: &[[f32; M]; N],
    r: &[f32; M],
    u: &[f32; N],
    prior_w: &[f32; N],
    lambda: f32,
    res_dim: usize,
    dim: usize,
) -> Option<[f32; N]> {
    let mut h = [[0.0f32; N]; N];
    let mut g = [0.0f32; N];
    for i in 0..dim {
        let pw2 = prior_w[i] * prior_w[i];
        let mut gi = pw2 * u[i];
        for k in 0..res_dim {
            gi += jac[i][k] * r[k];
        }
        g[i] = -gi;
        for j in 0..dim {
            let mut hij = if i == j { pw2 + lambda } else { 0.0 };
            for k in 0..res_dim {
                hij += jac[i][k] * jac[j][k];
            }
            h[i][j] = hij;
        }
    }
    solve_small_f32(h, g, dim, 1e-9).filter(|delta| {
        let step_sq: f32 = delta[..dim].iter().map(|x| x * x).sum();
        step_sq.is_finite() && step_sq >= 1e-6
    })
}

/// Safeguarded good-Broyden rank-1 Jacobian update for column-major `jac: [[f32; M]; N]`.
/// Leaves masked zero-effect/unchanged columns (`zero_phys_mask[j]`) and columns with `s[j] == 0.0`
/// untouched. Returns `false` without mutating `jac` on invalid dimensions, `||s_eff||^2 <= 1e-10`,
/// or non-finite inputs/outputs.
pub(crate) fn broyden_rank1_col_f32<const M: usize, const N: usize>(
    jac: &mut [[f32; M]; N],
    dim: usize,
    s: &[f32; N],
    r_old: &[f32; M],
    r_new: &[f32; M],
    zero_phys_mask: &[bool; N],
) -> bool {
    if dim > N {
        return false;
    }
    let mut s_eff = [0.0f32; N];
    let mut s_norm2 = 0.0f32;
    for j in 0..dim {
        let sj = s[j];
        if !sj.is_finite() {
            return false;
        }
        if zero_phys_mask[j] {
            continue;
        }
        s_eff[j] = sj;
        s_norm2 += sj * sj;
    }
    if !s_norm2.is_finite() || s_norm2 <= 1e-10 {
        return false;
    }
    let inv_s_norm2 = 1.0 / s_norm2;
    if !inv_s_norm2.is_finite() {
        return false;
    }
    let mut diff = [0.0f32; M];
    for i in 0..M {
        let mut js = 0.0f32;
        for j in 0..dim {
            let sj = s_eff[j];
            if sj != 0.0 {
                js += jac[j][i] * sj;
            }
        }
        let d = (r_new[i] - r_old[i]) - js;
        if !d.is_finite() {
            return false;
        }
        diff[i] = d;
    }
    let mut updated = *jac;
    for j in 0..dim {
        let sj = s_eff[j];
        if sj == 0.0 {
            continue;
        }
        let w = sj * inv_s_norm2;
        if !w.is_finite() {
            return false;
        }
        for i in 0..M {
            let v = updated[j][i] + diff[i] * w;
            if !v.is_finite() {
                return false;
            }
            updated[j][i] = v;
        }
    }
    *jac = updated;
    true
}

/// Safeguarded good-Broyden rank-1 update for flat column-major `jac` (`dim * res_dim`),
/// computed in `f64` with bit-mask `zero_phys_mask`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn broyden_rank1_flat_f64(
    jac: &mut [f32],
    dim: usize,
    res_dim: usize,
    max_dim: usize,
    s: &[f32],
    zero_phys_mask: u8,
    r_old: &[f32],
    r_new: &[f32],
) -> bool {
    if dim == 0
        || dim > max_dim
        || dim > 16
        || res_dim == 0
        || s.len() < dim
        || r_old.len() < res_dim
        || r_new.len() < res_dim
        || jac.len() < dim * res_dim
    {
        return false;
    }
    let mut s_eff = [0.0f64; 16];
    let mut s_norm2 = 0.0f64;
    for (j, (&sj_raw, slot)) in s[..dim].iter().zip(&mut s_eff[..dim]).enumerate() {
        let d = f64::from(sj_raw);
        if !d.is_finite() {
            return false;
        }
        if (zero_phys_mask & (1u8 << j)) == 0 {
            *slot = d;
            s_norm2 += d * d;
        }
    }
    if !s_norm2.is_finite() || s_norm2 <= 1e-10 {
        return false;
    }
    let inv_s_norm2 = 1.0 / s_norm2;
    if !inv_s_norm2.is_finite() {
        return false;
    }
    let mut scales_stack = [0.0f64; 128];
    let mut scales_heap = Vec::new();
    let scales: &mut [f64] = if res_dim <= scales_stack.len() {
        &mut scales_stack[..res_dim]
    } else {
        scales_heap.resize(res_dim, 0.0);
        &mut scales_heap
    };
    for (k, scale_slot) in scales.iter_mut().enumerate() {
        let ro = f64::from(r_old[k]);
        let rn = f64::from(r_new[k]);
        if !ro.is_finite() || !rn.is_finite() {
            return false;
        }
        let mut js_k = 0.0f64;
        for (j, &sj) in s_eff[..dim].iter().enumerate() {
            if sj != 0.0 {
                js_k += f64::from(jac[j * res_dim + k]) * sj;
            }
        }
        let scale = ((rn - ro) - js_k) * inv_s_norm2;
        if !scale.is_finite() {
            return false;
        }
        for (j, &sj) in s_eff[..dim].iter().enumerate() {
            if sj != 0.0 {
                let updated = (f64::from(jac[j * res_dim + k]) + scale * sj) as f32;
                if !updated.is_finite() {
                    return false;
                }
            }
        }
        *scale_slot = scale;
    }
    for (j, &sj) in s_eff[..dim].iter().enumerate() {
        if sj != 0.0 {
            let col = &mut jac[j * res_dim..(j + 1) * res_dim];
            for (entry, &scale) in col.iter_mut().zip(scales.iter()) {
                *entry = (f64::from(*entry) + scale * sj) as f32;
            }
        }
    }
    true
}

/// Applies a safeguarded Broyden rank-1 update to the first `PHYS` physics rows of row-major
/// `jac`, keeping masked zero-effect columns strictly `0.0` and leaving rows `>= PHYS` untouched.
pub(crate) fn broyden_update_row_major<const P: usize, const R: usize, const PHYS: usize>(
    jac: &mut [[f32; P]; R],
    s: &[f32; P],
    zero_phys_mask: &[bool; P],
    r_old: &[f32; R],
    r_new: &[f32; R],
) -> bool {
    if !s.iter().all(|v| v.is_finite())
        || !r_old.iter().all(|v| v.is_finite())
        || !r_new.iter().all(|v| v.is_finite())
    {
        return false;
    }
    let mut s_eff = [0.0f32; P];
    let mut s_norm2 = 0.0f32;
    for j in 0..P {
        if !zero_phys_mask[j] {
            s_eff[j] = s[j];
            s_norm2 += s[j] * s[j];
        }
    }
    if !s_norm2.is_finite() || s_norm2 <= 1e-10 {
        return false;
    }
    let inv_s_norm2 = 1.0 / s_norm2;
    let mut next_phys = [[0.0f32; P]; PHYS];
    for i in 0..PHYS {
        let y_i = r_new[i] - r_old[i];
        let mut js_i = 0.0f32;
        for j in 0..P {
            js_i += jac[i][j] * s_eff[j];
        }
        let scale = (y_i - js_i) * inv_s_norm2;
        if !scale.is_finite() {
            return false;
        }
        for j in 0..P {
            let updated = if zero_phys_mask[j] {
                0.0
            } else {
                jac[i][j] + scale * s_eff[j]
            };
            if !updated.is_finite() {
                return false;
            }
            next_phys[i][j] = updated;
        }
    }
    jac[..PHYS].copy_from_slice(&next_phys);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! blk { ($($t:tt)*) => {{ $($t)* }}; }
    macro_rules! chk_true { ($($e:expr);+ $(;)?) => { $(assert!($e);)+ }; }

    fn chk_jac<const M: usize, const N: usize>(a: &[[f32; M]; N], b: &[[f32; M]; N], l: &str) {
        blk! { for j in 0..N { for i in 0..M { assert_eq!(a[j][i].to_bits(), b[j][i].to_bits(), "{l}: [{j}][{i}]"); } } }
    }

    #[test]
    fn solve_small_f64_and_f32_solve_spd_and_reject_singular() {
        blk! {
            let (mut a, b) = ([[0.0f64; 6]; 6], [9.0, 8.0, 0.0, 0.0, 0.0, 0.0]); (a[0][0], a[0][1], a[1][0], a[1][1]) = (5.0, 2.0, 2.0, 4.0);
            let x = solve_small(a, b, 2).expect("nonsingular f64");
            let af = [[4.0f32, 1.0, 0.0, 0.0, 0.5], [1.0, 3.0, 1.0, 0.0, 0.0], [0.0, 1.0, 2.0, 1.0, 0.0], [0.0, 0.0, 1.0, 2.0, 0.5], [0.5, 0.0, 0.0, 0.5, 3.0]];
            let exp = [1.5f32, -0.5, 2.0, -1.0, 0.75];
            let bf: [f32; 5] = std::array::from_fn(|i| (0..5).map(|j| af[i][j] * exp[j]).sum());
            let got = solve_small_f32(af, bf, 5, 1e-10).expect("nonsingular f32");
            chk_true!((x[0] - 1.25).abs() < 1e-9 && (x[1] - 1.375).abs() < 1e-9; solve_small([[0.0f64; 6]; 6], b, 2).is_none(); (0..5).all(|i| (got[i] - exp[i]).abs() < 1e-5); solve_small_f32([[0.0f32; 5]; 5], bf, 5, 1e-10).is_none(););
        }
    }

    #[test]
    fn broyden_rank1_col_f32_secant_mask_and_guards() {
        blk! {
            let mut j = [[1.5f32, -0.5, 2.0, 0.25, -1.25, 0.75], [3.2, -1.7, 0.4, 2.1, -0.9, 1.3], [-0.8, 1.4, -0.3, 1.9, 0.6, -2.2], [7.0, -8.0, 9.0, -10.0, 11.0, -12.0]];
            let (orig, d, s, nm) = (j, 3, [0.25f32, 0.0, -0.5, 99.0], [false; 4]);
            let (ro, rn) = ([1.0f32, -2.0, 0.5, 3.0, -1.5, 0.25], [0.4f32, -0.8, 1.2, 1.1, -0.3, -0.75]);
            let (uo, pw) = ([0.4f32, -0.2, 0.6, 5.0], [0.40f32, 0.45, 0.65, 9.0]);
            let un = [uo[0] + s[0], uo[1] + s[1], uo[2] + s[2], 104.0];
            let pred = lm_predicted_reduction_col_f32(&j, 4, d, &uo, &un, &ro, &pw);
            let m0: f32 = (0..4).map(|i| ro[i] * ro[i]).sum::<f32>() + (0..d).map(|k| (pw[k] * uo[k]).powi(2)).sum::<f32>();
            let m1: f32 = (0..4).map(|i| (ro[i] + j[0][i] * s[0] + j[1][i] * s[1] + j[2][i] * s[2]).powi(2)).sum::<f32>() + (0..d).map(|k| (pw[k] * un[k]).powi(2)).sum::<f32>();
            chk_true!((pred - (m0 - m1)).abs() < 1e-5; broyden_rank1_col_f32(&mut j, d, &s, &ro, &rn, &nm); (0..6).all(|i| ((0..d).map(|k| j[k][i] * s[k]).sum::<f32>() - (rn[i] - ro[i])).abs() < 1e-5));
            assert_eq!((j[1].map(f32::to_bits), j[3].map(f32::to_bits)), (orig[1].map(f32::to_bits), orig[3].map(f32::to_bits)));
            let snap = j;
            chk_true!(!broyden_rank1_col_f32(&mut j, d, &[0.0; 4], &ro, &rn, &nm); !broyden_rank1_col_f32(&mut j, d, &[1e-6, 0.0, 0.0, 0.0], &ro, &rn, &nm); !broyden_rank1_col_f32(&mut j, 5, &s, &ro, &rn, &nm));
            chk_jac(&j, &snap, "rejected step");
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let (mut br, mut bs) = (rn, s); (br[2], bs[0]) = (bad, bad);
                chk_true!(!broyden_rank1_col_f32(&mut j, d, &s, &ro, &br, &nm); !broyden_rank1_col_f32(&mut j, d, &bs, &ro, &rn, &nm));
            }
            chk_jac(&j, &snap, "non-finite inputs");
            let (mut jm, mut jr) = ([orig[0], [0.0; 6], orig[2], orig[3]], [orig[0], [0.0; 6], orig[2], orig[3]]);
            chk_true!(broyden_rank1_col_f32(&mut jm, d, &[0.25, -0.6, -0.5, 99.0], &ro, &rn, &[false, true, false, false]); broyden_rank1_col_f32(&mut jr, d, &s, &ro, &rn, &nm));
            chk_jac(&jm, &jr, "masked vs active");
        }
    }

    #[test]
    fn broyden_rank1_flat_f64_secant_mask_and_guards() {
        blk! {
            let ((d, rd), j0) = ((3usize, 4usize), [1.0f32, 2.0, -1.0, 0.5, -0.5, 1.5, 2.0, -1.0, 3.0, -2.0, 0.25, 4.0]);
            let (s, ro, rn) = ([0.25f32, -0.5, 0.0], [2.0f32, -1.0, 0.5, 3.0], [1.2f32, -0.4, -0.3, 2.8]);
            let (pw, uo) = ([0.25f32, 0.40, 0.30], [0.2f32, -0.1, 0.0]);
            let pred = lm_predicted_reduction_delta_f64(&j0, d, rd, |j| pw[j], &uo, &s, &ro);
            let sq = |v: f64| v * v;
            let old_l: f64 = ro.iter().map(|&v| sq(f64::from(v))).sum::<f64>() + (0..d).map(|j| sq(f64::from(pw[j]) * f64::from(uo[j]))).sum::<f64>();
            let new_l: f64 = (0..rd).map(|k| sq(f64::from(ro[k]) + (0..d).map(|j| f64::from(j0[j * rd + k]) * f64::from(s[j])).sum::<f64>())).sum::<f64>() + (0..d).map(|j| sq(f64::from(pw[j]) * (f64::from(uo[j]) + f64::from(s[j])))).sum::<f64>();
            let mut j = j0;
            chk_true!((pred - (old_l - new_l)).abs() < 1e-6; broyden_rank1_flat_f64(&mut j, d, rd, 12, &s, 0, &ro, &rn); (0..rd).all(|k| ((0..d).map(|x| j[x * rd + k] * s[x]).sum::<f32>() - (rn[k] - ro[k])).abs() < 1e-5));
            assert_eq!(j[8..12].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), j0[8..12].iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            let mut jz = j0; jz[8..12].fill(0.0); let (mut jm, mut jr) = (jz, jz);
            chk_true!(broyden_rank1_flat_f64(&mut jm, d, rd, 12, &[0.25, -0.5, 0.35], 1u8 << 2, &ro, &rn); broyden_rank1_flat_f64(&mut jr, d, rd, 12, &s, 0, &ro, &rn));
            assert_eq!(jm.map(f32::to_bits), jr.map(f32::to_bits));
            let snap = j0.map(f32::to_bits);
            for (sb, rb, nb) in [(&[1e-6f32, 0.0, 0.0][..], &ro[..], &rn[..]), (&[f32::NAN, 0.2, 0.0], &ro, &rn), (&s, &[f32::INFINITY, -1.0, 0.5, 3.0], &rn), (&s, &ro, &[1.2, f32::NAN, -0.3, 2.8])] {
                let mut jt = j0; chk_true!(!broyden_rank1_flat_f64(&mut jt, d, rd, 12, sb, 0, rb, nb); jt.map(f32::to_bits) == snap);
            }
        }
    }

    #[test]
    fn broyden_update_row_major_secant_mask_and_guards() {
        blk! {
            const P: usize = 5; const R: usize = 17;
            let (reg, mut jac) = ([0.1f32, 0.2, 0.3, 0.4, 0.5], [[0.0f32; P]; R]);
            for i in 0..12 { for j in 0..P { jac[i][j] = ((i * 3 + j + 1) as f32 * 0.41).sin() * 2.0; } }
            for j in 0..P { jac[12 + j][j] = reg[j]; }
            let (orig, s) = (jac, [0.2, -0.15, 0.0, 0.3, -0.1]);
            let (ro, rn): ([f32; R], [f32; R]) = (std::array::from_fn(|i| (i as f32 * 0.37).cos()), std::array::from_fn(|i| (i as f32 * 0.53).sin() * 0.8));
            assert!(broyden_update_row_major::<P, R, 12>(&mut jac, &s, &[false; P], &ro, &rn));
            for i in 0..12 { chk_true!(((0..P).map(|j| jac[i][j] * s[j]).sum::<f32>() - (rn[i] - ro[i])).abs() < 1e-5; jac[i][2].to_bits() == orig[i][2].to_bits()); }
            for i in 12..R { assert_eq!(jac[i].map(f32::to_bits), orig[i].map(f32::to_bits)); }
            let (mask, mut jm) = ([false, false, true, true, false], orig); jm[..12].iter_mut().for_each(|row| (row[2], row[3]) = (0.0, 0.0));
            chk_true!(broyden_update_row_major::<P, R, 12>(&mut jm, &[0.1, 0.0, -0.5, 0.25, 0.0], &mask, &ro, &rn); jm[..12].iter().all(|r| r[2].to_bits() == 0 && r[3].to_bits() == 0); !broyden_update_row_major::<P, R, 12>(&mut jm, &[0.0, 0.0, -0.5, 0.25, 0.0], &mask, &ro, &rn););
        }
    }
}
