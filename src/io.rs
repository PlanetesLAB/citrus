use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::path::Path;

use anyhow::Result;
use anyhow::bail;
use planetes_ext::types::RVector;

use crate::engine::LamKap;

/// Reads a two-column dust opacity table (wavelength in $\mu\mathrm{m}$,
/// opacity in $\mathrm{cm^2\,g^{-1}}$) and stores $\log_{10}(\lambda / \mathrm{cm})$
/// and $\log_{10}(\kappa / \mathrm{cm^2\,g^{-1}})$.
///
/// # Errors
/// Returns an error if the file cannot be read, contains malformed or
/// non-positive entries, or has fewer than two rows.
pub fn read_dust_file(filename: &str) -> Result<LamKap> {
    let file = File::open(Path::new(filename))?;
    parse_dust_table(BufReader::new(file))
}

fn parse_dust_table<R: BufRead>(reader: R) -> Result<LamKap> {
    let mut lam = Vec::new();
    let mut kap = Vec::new();

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split_whitespace();
        let (Some(lam_str), Some(kap_str), None) = (cols.next(), cols.next(), cols.next()) else {
            bail!(
                "expected two columns on line {} of dust opacity table",
                line_idx + 1
            );
        };
        let lam_um: f64 = lam_str.parse()?;
        let kappa: f64 = kap_str.parse()?;
        if !(lam_um.is_finite() && lam_um > 0.0 && kappa.is_finite() && kappa > 0.0) {
            bail!(
                "non-positive or non-finite dust opacity entry on line {}",
                line_idx + 1
            );
        }
        lam.push((lam_um * 1e-4).log10());
        kap.push(kappa.log10());
    }

    if lam.len() < 2 {
        bail!("dust opacity table must contain at least two rows");
    }

    Ok(LamKap {
        lam: RVector::from_vec(lam),
        kap: RVector::from_vec(kap),
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use codata as cc;

    use crate::utils::interpolate_kappa;

    use super::{parse_dust_table, read_dust_file};

    #[test]
    fn parse_dust_table_converts_microns_to_log10_cgs() {
        let table = "# comment\n1.0 100.0\n10.0 10.0\n100.0 1.0\n";
        let lk = parse_dust_table(Cursor::new(table)).unwrap();
        assert_eq!(lk.lam.len(), 3);
        assert!((lk.lam[0] - (-4.0)).abs() < 1e-15);
        assert!((lk.kap[0] - 2.0).abs() < 1e-15);

        let freq_10um = cc::SPEED_OF_LIGHT_IN_VACUUM_CGS / 1e-3;
        let kappa = interpolate_kappa(freq_10um, &lk.lam.view(), &lk.kap.view()).unwrap();
        assert!((kappa - 10.0).abs() < 1e-12);
    }

    #[test]
    fn read_dust_file_loads_example_table() {
        let path = format!("{}/examples/jena_thin_e6.tab", env!("CARGO_MANIFEST_DIR"));
        let lk = read_dust_file(&path).unwrap();
        assert_eq!(lk.lam.len(), 67);

        // First row is 1.000 um -> 1.309e4 cm^2/g.
        let freq_1um = cc::SPEED_OF_LIGHT_IN_VACUUM_CGS / 1e-4;
        let kappa = interpolate_kappa(freq_1um, &lk.lam.view(), &lk.kap.view()).unwrap();
        assert!(((kappa - 1.309e4) / 1.309e4).abs() < 1e-12);
    }
}
