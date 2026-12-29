use anyhow::Result;
use anyhow::bail;
use planetes_ext::types::RVector;

use crate::collparts::MolData;
use crate::collparts::check_user_density_weights;
use crate::config::Config;
use crate::grid;
use crate::io::read_dust_file;
use crate::models::Model;
use crate::raytrace::raytrace;

pub struct Engine<M> {
    pub model: M,
    pub config: Config,
}

impl<M: Model> Engine<M> {
    #[must_use]
    pub fn new(model: M, config: Config) -> Self {
        Self { model, config }
    }

    /// Run the code.
    ///
    /// # Errors
    /// Returns an error if the configuration, dust table, grid, or ray-tracing fails.
    pub fn run(&mut self, mol_data: Option<&[MolData]>) -> Result<()> {
        self.config.parse(&self.model)?;
        let par = &mut self.config.parameters;
        let imgs = &mut self.config.images;
        if par.n_solve_iters > par.n_solve_iters_done || par.lte_only {
            par.do_solve_rte = true;
        }
        par.do_mol_calcs = par.do_solve_rte || par.n_line_images > 0;
        if par.do_mol_calcs && par.mol_data_files.is_empty() {
            bail!("You must set the molecular data file.");
        }

        if !par.do_mol_calcs && par.init_lte {
            eprintln!(
                "WARNING: Your choice of `init_lte` will have no effect as no molecular calculations are requested."
            );
        }

        if par.n_species > 0 && !par.do_mol_calcs {
            bail!(
                "If you only want to do continuum calculations, you must supply no molecular data files."
            );
        }

        let mut gp = {
            check_user_density_weights(par)?;
            grid::read_or_build_grid(par)?
        };

        let lam_kap = match &par.dust_file {
            Some(dust) if !dust.is_empty() => Some(read_dust_file(dust)?),
            _ => {
                eprintln!("No dust file provided.");
                None
            }
        };

        let mol_slice = mol_data.unwrap_or(&[]);

        if par.n_cont_images > 0 {
            for img in imgs.iter_mut() {
                raytrace(img, gp.as_mut_slice(), par, mol_slice, lam_kap.as_ref())?;
            }
        }

        Ok(())
    }
}

pub struct LamKap {
    pub lam: RVector,
    pub kap: RVector,
}
