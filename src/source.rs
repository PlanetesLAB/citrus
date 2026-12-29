use std::f64::consts::PI;

use codata as cc;
use planetes_ext::types::{RMatrix, RVector};

use crate::collparts::MolData;
use crate::lines::ContinuumLine;
use crate::pops::Populations;

/// Rotates the magnetic field from the model frame into the observer frame via
/// $\mathbf{B}' = R^\mathrm{T} \mathbf{B}$ and returns
/// $[\cos^2\gamma, \cos(2\phi), \sin(2\phi)]$, where $\gamma$ is the angle
/// between $\mathbf{B}'$ and the observer $XY$ plane and $\phi$ is its azimuth
/// in that plane. Returns `[0.0; 3]` when the sky-plane projection vanishes.
fn stokes_angles(mag_field: &RVector, rotation_matrix: &RMatrix) -> [f64; 3] {
    let b_p = rotation_matrix.t().dot(mag_field);
    let b_xy_squared = b_p[0] * b_p[0] + b_p[1] * b_p[1];
    if b_xy_squared == 0.0 {
        return [0.0; 3];
    }

    let b_squared = b_xy_squared + b_p[2] * b_p[2];
    [
        b_xy_squared / b_squared,
        (b_p[0] * b_p[0] - b_p[1] * b_p[1]) / b_xy_squared,
        2.0 * b_p[0] * b_p[1] / b_xy_squared,
    ]
}

#[must_use]
pub fn source_fn_line(
    mol: &Populations,
    mol_data: &MolData,
    vfac: f64,
    linei: usize,
    jnu: f64,
    alpha: f64,
) -> (f64, f64) {
    let hpip: f64 =
        cc::PLANCK_CONSTANT_CGS * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS / (4.0 * PI * PI.sqrt());
    (
        jnu + vfac * hpip * mol.spec_num_dens[mol_data.lau[linei]] * mol_data.aeinst[linei],
        alpha
            + vfac
                * hpip
                * (mol.spec_num_dens[mol_data.lal[linei]] * mol_data.beinstl[linei]
                    - mol.spec_num_dens[mol_data.lau[linei]] * mol_data.beinstu[linei]),
    )
}

#[must_use]
pub fn source_fn_cont(jnu: f64, alpha: f64, cont: &ContinuumLine) -> (f64, f64) {
    (jnu + cont.dust * cont.knu, alpha + cont.knu)
}

/// Computes polarized dust continuum emissivities for Stokes $(I, Q, U)$ and
/// extinction coefficient $\alpha_\nu$.
#[must_use]
pub fn source_fn_polarized(
    mag_field: &RVector,
    cont: &ContinuumLine,
    rotation_matrix: &RMatrix,
) -> ([f64; 3], f64) {
    const MAX_POLARIZATION: f64 = 0.15;

    let trig_funcs = stokes_angles(mag_field, rotation_matrix);

    let jnu = cont.dust * cont.knu;
    let snu = [
        jnu * (1.0 - MAX_POLARIZATION * (trig_funcs[0] - (2.0 / 3.0))),
        jnu * MAX_POLARIZATION * trig_funcs[1] * trig_funcs[0],
        jnu * MAX_POLARIZATION * trig_funcs[2] * trig_funcs[0],
    ];

    (snu, cont.knu)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use codata as cc;
    use planetes_ext::types::{RMatrix, RVector, UVector};

    use crate::collparts::MolData;
    use crate::lines::ContinuumLine;
    use crate::pops::Populations;

    use super::{source_fn_cont, source_fn_line, source_fn_polarized};

    #[test]
    fn source_fn_cont_accumulates_dust_emission_and_extinction() {
        let cont = ContinuumLine {
            dust: 2.5,
            knu: 4.0,
        };
        let (jnu, alpha) = source_fn_cont(1.0, 0.5, &cont);
        assert!((jnu - 11.0).abs() < 1e-15);
        assert!((alpha - 4.5).abs() < 1e-15);
    }

    #[test]
    fn source_fn_line_computes_cgs_emission_and_absorption() {
        let mol = Populations {
            spec_num_dens: RVector::from_vec(vec![10.0, 2.0]),
            ..Default::default()
        };
        let mol_data = MolData {
            lal: UVector::from_vec(vec![0]),
            lau: UVector::from_vec(vec![1]),
            aeinst: RVector::from_vec(vec![1e-7]),
            beinstl: RVector::from_vec(vec![3e8]),
            beinstu: RVector::from_vec(vec![1e8]),
            ..Default::default()
        };
        let vfac = 0.5;
        let hpip =
            cc::PLANCK_CONSTANT_CGS * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS / (4.0 * PI * PI.sqrt());
        let (jnu, alpha) = source_fn_line(&mol, &mol_data, vfac, 0, 0.0, 0.0);
        assert!((jnu - vfac * hpip * 2.0 * 1e-7).abs() < 1e-40);
        assert!((alpha - vfac * hpip * (10.0 * 3e8 - 2.0 * 1e8)).abs() < 1e-25);
    }

    #[test]
    fn source_fn_polarized_handles_line_of_sight_and_sky_plane_bfields() {
        let eye = RMatrix::eye(3);
        let cont = ContinuumLine {
            dust: 2.0,
            knu: 5.0,
        };
        let jnu = 10.0;
        let p_max = 0.15;

        // Magnetic field purely along the line of sight gives zero Q and U.
        let b_los = RVector::from_vec(vec![0.0, 0.0, 1.0]);
        let (snu_los, alpha_los) = source_fn_polarized(&b_los, &cont, &eye);
        assert!((alpha_los - 5.0).abs() < 1e-15);
        assert!((snu_los[0] - jnu * (1.0 + p_max * (2.0 / 3.0))).abs() < 1e-14);
        assert_eq!(snu_los[1], 0.0);
        assert_eq!(snu_los[2], 0.0);

        // Magnetic field in the sky plane along +X gives positive Q and zero U.
        let b_x = RVector::from_vec(vec![1.0, 0.0, 0.0]);
        let (snu_x, _) = source_fn_polarized(&b_x, &cont, &eye);
        assert!((snu_x[0] - jnu * (1.0 - p_max / 3.0)).abs() < 1e-14);
        assert!((snu_x[1] - p_max * jnu).abs() < 1e-14);
        assert_eq!(snu_x[2], 0.0);

        // Magnetic field in the sky plane at 45 deg gives zero Q and positive U.
        let b_diag = RVector::from_vec(vec![1.0, 1.0, 0.0]);
        let (snu_diag, _) = source_fn_polarized(&b_diag, &cont, &eye);
        assert!(snu_diag[1].abs() < 1e-14);
        assert!((snu_diag[2] - p_max * jnu).abs() < 1e-14);
    }
}
