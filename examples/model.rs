use std::env;

use anyhow::Result;
use anyhow::bail;
use codata as cc;
use planetes_ext::interp;
use planetes_ext::types::Vec3;

use citrus::config::Config;
use citrus::engine::Engine;
use citrus::models::Model;

pub struct Lime;

impl Model for Lime {
    fn density(&self, point: &Vec3) -> f64 {
        let rmin = 0.7 * cc::astro::AU_CGS;
        let r = point.norm().max(rmin);
        1.5e6 * (r / (300.0 * cc::astro::AU_CGS)).powf(-1.5)
    }

    fn temperature(&self, point: &Vec3) -> f64 {
        const RADII_CM: [f64; 10] = [
            2.0e15, 5.0e15, 8.0e15, 1.1e16, 1.4e16, 1.7e16, 2.0e16, 2.3e16, 2.6e16, 2.9e16,
        ];
        const TEMPS_K: [f64; 10] = [
            44.777, 31.037, 25.718, 22.642, 20.560, 19.023, 17.826, 16.857, 16.050, 15.364,
        ];
        interp::linear(point.norm(), &RADII_CM, &TEMPS_K)
    }

    fn abundance(&self, _point: &Vec3) -> f64 {
        1e-9
    }

    fn doppler(&self, _point: &Vec3) -> f64 {
        2.0e4
    }

    fn velocity(&self, point: &Vec3) -> Vec3 {
        let rmin = 0.1 * cc::astro::AU_CGS;
        let r = point.norm().max(rmin);
        let free_fall_velocity =
            (2.0 * cc::NEWTONIAN_CONSTANT_OF_GRAVITATION_CGS * cc::astro::M_SUN_CGS / r).sqrt();

        Vec3::new(
            -point.x * free_fall_velocity / r,
            -point.y * free_fall_velocity / r,
            -point.z * free_fall_velocity / r,
        )
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 1 {
        bail!("Usage: model <path-to-input-file>");
    }

    let input_config = Config::from_path(&args[0])?;
    let mut engine = Engine::new(Lime, input_config);
    engine.run(None)?;
    Ok(())
}
