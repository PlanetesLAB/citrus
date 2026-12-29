use std::collections::HashMap;
use std::fs::File;
use std::io::Write;

use anyhow::Result;
use anyhow::{anyhow, bail};
use planetes_ext::types::RVector;
use qhull::QhBuilder;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::config::ParameterInput;
use crate::constants;
use crate::constants::N_DIMS;
use crate::lines::ContinuumLine;
use crate::pops::Populations;

#[derive(Default)]
pub struct Point {
    pub x: [f64; N_DIMS],
    pub xn: [f64; N_DIMS],
}

#[derive(Default)]
pub struct Grid {
    pub id: i32,
    pub x: Vec<f64>,
    pub vel: RVector,
    pub mag_field: RVector, // Magnetic field can only be 3D
    pub v1: RVector,
    pub v2: RVector,
    pub v3: RVector,
    pub num_neigh: usize,
    pub dir: Vec<Point>,
    pub neigh: Vec<usize>,
    pub w: RVector,
    pub sink: bool,
    pub nphot: i64,
    pub conv: i64,
    pub dens: RVector,
    pub t: [f64; 2],
    pub dopb_turb: f64,
    pub ds: RVector,
    pub mol: Option<Vec<Populations>>,
    pub cont: ContinuumLine,
}

impl Grid {
    fn new() -> Self {
        Grid {
            x: vec![0.0; N_DIMS],
            vel: RVector::zeros(N_DIMS),
            t: [-1.0; 2],
            id: -1,
            ..Default::default()
        }
    }
}

#[derive(Default)]
pub struct Cell {
    pub vertex: [usize; N_DIMS + 1],
    pub neigh: [Option<usize>; N_DIMS + 1],
    pub id: usize,
    pub centre: [f64; N_DIMS],
}

pub struct Link {
    pub id: u32,
    pub gis: [u32; 2],
    pub vels: RVector,
}

pub struct MoleculeInfo {
    pub mol_name: String,
    pub n_levels: usize,
    pub n_lines: usize,
}

pub struct GridInfo {
    pub n_internal_points: u32,
    pub n_sink_points: u32,
    pub n_links: u32,
    pub n_nn_indices: u32,
    pub n_dims: u16,
    pub n_species: u16,
    pub n_densities: u16,
    pub n_link_vels: u16,
    pub mols: Vec<MoleculeInfo>,
}

#[derive(Default, Debug)]
pub struct Keyword {
    pub datatype: i64,
    pub keyname: String,
    pub comment: String,
    pub char_value: String,
    pub int_value: usize,
    pub float_value: f64,
    pub double_value: f64,
    pub bool_value: bool,
}

pub enum DelaunayResult {
    Cells(Vec<Cell>),
    NoCells,
}

pub fn set_default_grid(num_points: usize, num_species: usize) -> Vec<Grid> {
    let mut gp = Vec::new();
    for _ in 0..num_points {
        let mut g = Grid::new();
        if num_species > 0 {
            g.mol
                .get_or_insert_with(Vec::new)
                .push(Populations::default());
        } else {
            g.mol = None;
        }
        gp.push(g);
    }

    gp
}

/// Pre-define the grid
///
/// # Errors
/// This function may fail if the configuration is invalid.
pub fn pre_define(par: &mut ParameterInput, gp: &mut [Grid]) -> Result<()> {
    let mut rand_gen = if true {
        // Use fixed seed for reproducibility
        // Note: SeedableRng::seed_from_u64 takes a u64 seed
        StdRng::seed_from_u64(6_611_304)
    } else {
        let mut thread_rng = rand::rng();
        // Seed from the system's entropy source for non-reproducible randomness
        // StdRng::from_entropy is a good way to get a random seed
        StdRng::from_rng(&mut thread_rng)
    };
    par.n_densities = 1;
    for dens in gp.iter_mut().map(|g| &mut g.dens) {
        dens.fill(0.0);
    }

    // Open grid file
    // let file = File::open(&par.pre_grid)?;
    // let reader = BufReader::new(file);

    // for (i, line) in reader.lines().enumerate().take(par.p_intensity) {
    //     let line = line?;
    //     let values: RVector = line
    //         .split_whitespace()
    //         .map(|v| {
    //             v.parse::<f64>().map_err(|e| {
    //                 eprintln!("Failed to parse {}: {}", v, e);
    //                 e
    //             })
    //         })
    //         .collect::<Result<RVector, ParseFloatError>>()?;

    //     if values.len() != 9 {
    //         bail!("Expected 9 values");
    //     }

    //     let id = values[0] as i32;
    //     if id >= par.p_intensity as i32 {
    //         bail!("Invalid grid point ID: {}", id);
    //     }

    //     gp[i].id = id;
    //     gp[i].x[0] = values[1];
    //     gp[i].x[1] = values[2];
    //     gp[i].x[2] = values[3];

    //     gp[i].dens[0] = values[4];

    //     gp[i].t[0] = values[5];
    //     gp[i].t[1] = values[5];

    //     gp[i].vel[0] = values[6];
    //     gp[i].vel[1] = values[7];
    //     gp[i].vel[2] = values[8];

    //     gp[i].dopb_turb = 200.0;

    //     if let Some(ref mut molecule) = gp[i].mol {
    //         molecule[0].abun = 1e-9;
    //     } else {
    //         bail!("No molecular data found");
    //     }

    //     gp[i].sink = false;
    //     gp[i].dir = Vec::new();
    //     gp[i].neigh = Vec::new();
    //     gp[i].mag_field = RVector::zeros(3);

    //     utils::progress_bar(i as f64 / par.p_intensity as f64, 50);
    // }

    // check grid densities
    if par.do_mol_calcs {
        check_grid_densities(gp, par);
    }

    // if random generator was set assign densities for the rest of the grid
    let mut i = par.p_intensity; // Initialize `i` manually since we want to control it
    while i < par.ncell {
        let x = rand_gen.random_range(-1.0..1.0);
        let y = rand_gen.random_range(-1.0..1.0);
        let z = rand_gen.random_range(-1.0..1.0);

        if (x * x + y * y + z * z) < 1.0 {
            let scale = par.radius * (1.0f64 / (x * x + y * y + z * z)).sqrt();

            gp[i].id = i as i32;
            gp[i].x[0] = x * scale;
            gp[i].x[1] = y * scale;
            gp[i].x[2] = z * scale;
            gp[i].sink = true;

            // Update the molecule data if it's available
            if let Some(molecule) = &mut gp[i].mol {
                molecule[0].abun = 0.0;
                molecule[0].nmol = 0.0;
            } else {
                bail!("No molecular data found");
            }

            gp[i].dens[0] = constants::CITRUS_GLOBAL_EPS; // Assuming CITRUS_EPS is defined
            gp[i].t[0] = par.cmb_temp;
            gp[i].t[1] = par.cmb_temp;
            gp[i].mag_field = RVector::zeros(3);
            gp[i].dopb_turb = 0.0;

            // Initialize velocity array to 0.0
            for j in 0..N_DIMS {
                gp[i].vel[j] = 0.0;
            }

            // Continue to next iteration
            i += 1;
        } else {
            // If the condition is not met, retry this iteration
            // Do not increment `i` when the condition fails
        }
    }

    // call Delaunay triangulation
    let _ = delaunay(gp, par.ncell, false, true)?;

    /* We just asked delaunay() to flag any grid points with IDs lower than
     * par->pIntensity (which means their distances from model centre are less
     * than the model radius) but which are nevertheless found to be sink points
     * by virtue of the geometry of the mesh of Delaunay cells. Now we need to
     * reshuffle the list of grid points, then reset par->pIntensity, such that
     * all the non-sink points still have IDs lower than par->pIntensity.
     */

    let n_extra_sinks = reorder_grid(gp, par.ncell);
    par.p_intensity -= n_extra_sinks;
    par.n_sink_points += n_extra_sinks;

    dist_calc(gp, par.ncell);

    if par.grid_file.is_some() {
        write_vtk_unstructured_points(gp, par)?;
    }

    Ok(())
}

/// Read or build the grid
///
/// # Errors
/// This function may fail if the configuration is invalid.
pub fn read_or_build_grid(par: &mut ParameterInput) -> Result<Vec<Grid>> {
    if par.grid_in_file.is_some() {
        read_grid_init(par);
    }

    Ok(Vec::new())
}

fn read_grid_init(par: &mut ParameterInput) {
    let num_desired_kwds = 3;
    let mut desired_kwds = {
        let mut v = Vec::with_capacity(num_desired_kwds);
        for _ in 0..num_desired_kwds {
            v.push(Keyword::default());
        }
        v
    };

    desired_kwds[0].datatype = 3; // LIME DOUBLE
    desired_kwds[0].keyname = "RADIUS  ".to_string();

    desired_kwds[1].datatype = 3; // LIME DOUBLE
    desired_kwds[1].keyname = "MINSCALE".to_string();

    desired_kwds[2].datatype = 1; // LIME INT
    desired_kwds[2].keyname = "NSOLITER".to_string();

    read_grid(); // TODO: Implement this function

    par.radius = desired_kwds[0].double_value;
    par.min_scale = desired_kwds[1].double_value;
    par.n_solve_iters_done = desired_kwds[2].int_value;

    par.radius_squ = par.radius * par.radius;
    par.min_scale_squ = par.min_scale * par.min_scale;
}

/// This is designed to be a generic function to read the grid data from file. It is
/// assumed that the data will be stored in several tables of different size,
/// corresponding to the different dimensionalities of the elements of the 'grid'
/// struct. See 'writeGrid' for a description.
///
/// Some sanity checks are performed here and also in the deeper functions, but any
/// check of the validity of the state of completeness of the grid data (as encoded
/// in the returned argument dataFlags) is left to the calling routine.
fn read_grid() {
    todo!()
}

fn check_grid_densities(gp: &[Grid], par: &ParameterInput) {
    let mut warning_already_issued = false;

    for (i, _) in gp.iter().enumerate().take(par.p_intensity) {
        if !warning_already_issued && gp[i].dens[0] < constants::TYPICAL_ISM_DENS {
            warning_already_issued = true;
            let msg = "WARNING: You have a grid point with a density lower than the typical ISM density. \
            This may cause numerical issues. Please check your input file.";
            eprintln!("{msg}");
        }
    }
}

/// The principal purpose of this function is to perform a Delaunay triangulation
/// for the set of points defined by the input argument 'g'. This is achieved via
/// routines in the 3rd-party package qhull.
///
/// A note about qhull nomenclature: a vertex is what you think it is - i.e., a
/// point; but a facet means in this context a Delaunay triangle (in 2D) or
/// tetrahedron (in 3D). This nomenclature arises because the Delaunay cells are
/// indeed facets (or rather projections of facets) of the convex hull constructed
/// in 1 higher dimension.
///
/// Required elements of structs:
///         struct grid *gp:
///                 .id
///                 .x
///
/// Elements of structs are set as follows:
///         struct grid *gp:
///                 .sink
///                 .numNeigh
///                 .neigh (this is malloc'd too large and at present not
/// realloc'd.)
///
///         cellType *dc (if getCells>0):
///                 .id
///                 .neigh
///                 .vertx
///
/// # Errors
/// This function may fail if the configuration is invalid.
///
/// # Panics
/// This function may panic if the model is invalid.
pub fn delaunay(
    gp: &mut [Grid],
    num_points: usize,
    get_cells: bool,
    check_sink: bool,
) -> Result<DelaunayResult> {
    let mut pt_array = Vec::with_capacity(num_points * N_DIMS);
    for gpi in gp.iter().take(num_points) {
        for di in 0..N_DIMS {
            pt_array.push(gpi.x[di]);
        }
    }

    let qh = QhBuilder::default()
        .delaunay(true)
        .project_delaunay(true)
        .scale_last(true)
        .triangulate(true)
        .build_managed(N_DIMS, pt_array)
        .map_err(|e| anyhow!("Failed to build Qhull: {e:?}"))?;

    if check_sink {
        let mut sink_indices = Vec::new();
        for facet in qh.facets() {
            if !facet.upper_delaunay() {
                let neighbors = facet
                    .neighbors()
                    .ok_or_else(|| anyhow!("Failed to get neighbors"))?;
                for neighbor in neighbors.iter() {
                    if neighbor.upper_delaunay() {
                        let vertices = neighbor
                            .vertices()
                            .ok_or_else(|| anyhow!("Failed to get vertices"))?;
                        for vertex in vertices.iter() {
                            let ppi = vertex
                                .point_id(&qh)
                                .map_err(|_| anyhow!("Failed to get point ID"))?;
                            sink_indices.push(ppi as usize);
                        }
                    }
                }
            }
        }
        for index in sink_indices {
            gp[index].sink = true;
        }
    }

    for gpi in gp.iter_mut().take(num_points) {
        gpi.neigh.clear();
        gpi.num_neigh = 0;
    }

    let mut point_ids_this_facet = [0usize; N_DIMS + 1];
    let mut facet_id_to_index = HashMap::new();
    for facet in qh.facets() {
        if !facet.upper_delaunay() {
            let vertices = facet
                .vertices()
                .ok_or_else(|| anyhow!("Failed to get vertices"))?;
            for (j, vertex) in vertices.iter().enumerate() {
                let point_id_this = vertex
                    .point_id(&qh)
                    .map_err(|_| anyhow!("Failed to get point ID"))?;
                point_ids_this_facet[j] = point_id_this as usize;
            }
            for i in 0..=N_DIMS {
                let id_i = point_ids_this_facet[i];
                for (j, &id_j) in point_ids_this_facet.iter().enumerate().take(N_DIMS + 1) {
                    if i != j && !gp[id_i].neigh.contains(&id_j) {
                        gp[id_i].neigh.push(id_j);
                    }
                }
            }
            if get_cells {
                let idx = facet_id_to_index.len();
                facet_id_to_index.insert(facet.id() as usize, idx);
            }
        }
    }

    for gp_point in &mut gp[..num_points] {
        gp_point.num_neigh = gp_point.neigh.len();
        if gp_point.num_neigh == 0 {
            bail!("`qhull` failed silently. A smoother `grid_density` might help.");
        }
    }

    if get_cells {
        let num_cells = facet_id_to_index.len();
        let mut cells: Vec<Cell> = (0..num_cells)
            .map(|id| Cell {
                id,
                ..Default::default()
            })
            .collect();
        let mut fi: usize = 0;
        for facet in qh.facets() {
            if !facet.upper_delaunay() {
                let vertices = facet
                    .vertices()
                    .ok_or_else(|| anyhow!("Failed to get vertices"))?;
                for (i, vertex) in vertices.iter().enumerate() {
                    let point_id = vertex
                        .point_id(&qh)
                        .map_err(|_| anyhow!("Failed to get point ID"))?;
                    cells[fi].vertex[i] = point_id as usize;
                }
                let neighbors = facet
                    .neighbors()
                    .ok_or_else(|| anyhow!("Failed to get neighbors"))?;
                for (i, neighbor) in neighbors.iter().enumerate() {
                    if neighbor.upper_delaunay() {
                        cells[fi].neigh[i] = None;
                    } else {
                        let &neigh_idx = facet_id_to_index
                            .get(&(neighbor.id() as usize))
                            .ok_or_else(|| {
                                anyhow!("Something went wrong with the Delaunay triangulation")
                            })?;
                        cells[fi].neigh[i] = Some(neigh_idx);
                    }
                }
                fi += 1;
            }
        }
        Ok(DelaunayResult::Cells(cells))
    } else {
        Ok(DelaunayResult::NoCells)
    }
}

/// Partition `gp[..num_points]` so all non-sink points precede sink points,
/// keeping sequential IDs and remapping neighbor indices accordingly.
fn reorder_grid(gp: &mut [Grid], num_points: usize) -> usize {
    if num_points == 0 {
        return 0;
    }
    let mut n_extra_sinks = 0;
    let mut indices: Vec<usize> = (0..num_points).collect();

    let mut up_i = 0;
    let mut down_i = num_points - 1;
    loop {
        while up_i < num_points && !gp[up_i].sink {
            up_i += 1;
        }
        while down_i > 0 && gp[down_i].sink {
            down_i -= 1;
        }
        if up_i >= down_i {
            break;
        }
        n_extra_sinks += 1;

        indices.swap(up_i, down_i);
        gp.swap(up_i, down_i);

        gp[down_i].id = down_i as i32;
        gp[up_i].id = up_i as i32;
    }

    for point in &mut gp[..num_points] {
        for neigh_idx in &mut point.neigh {
            *neigh_idx = indices[*neigh_idx];
        }
    }

    n_extra_sinks
}

/// Calculate neighbor displacement vectors, unit directions, and Euclidean edge lengths.
fn dist_calc(gp: &mut [Grid], num_points: usize) {
    for i in 0..num_points {
        let num_neigh = gp[i].num_neigh;
        let mut dirs = Vec::with_capacity(num_neigh);
        let mut ds = RVector::zeros(num_neigh);

        for k in 0..num_neigh {
            let neigh_idx = gp[i].neigh[k];
            let mut x = [0.0; N_DIMS];
            for di in 0..N_DIMS {
                x[di] = gp[neigh_idx].x[di] - gp[i].x[di];
            }
            let len = x.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let mut xn = [0.0; N_DIMS];
            if len > 0.0 {
                for di in 0..N_DIMS {
                    xn[di] = x[di] / len;
                }
            }
            dirs.push(Point { x, xn });
            ds[k] = len;
        }

        gp[i].dir = dirs;
        gp[i].ds = ds;
    }
}

/// Write the grid points to a VTK file
/// The VTK file is written in the unstructured points format.
fn write_vtk_unstructured_points(gp: &[Grid], par: &ParameterInput) -> Result<()> {
    // pt_array contains the grid point locations in the format required by qhull.
    let mut pt_array = Vec::with_capacity(par.ncell * N_DIMS);
    for gpi in gp.iter().take(par.ncell) {
        for di in 0..N_DIMS {
            pt_array.push(gpi.x[di]);
        }
    }

    let mut file = File::create(par.grid_file.as_ref().unwrap())?;

    // Write the VTK header
    writeln!(file, "# vtk DataFile Version 3.0")?;
    writeln!(file, "citrus grid points")?;
    writeln!(file, "ASCII")?;
    writeln!(file, "DATASET UNSTRUCTURED_GRID")?;
    writeln!(file, "POINTS {} double", par.ncell)?;

    for gp_i in &gp[..par.ncell] {
        writeln!(
            file,
            "{:.6e} {:.6e} {:.6e}",
            gp_i.x[0], gp_i.x[1], gp_i.x[2]
        )?;
    }

    let qh = QhBuilder::default()
        .delaunay(true)
        .project_delaunay(true)
        .scale_last(true)
        .triangulate(true)
        .is_tracing(0)
        .build_managed(N_DIMS, pt_array)
        .map_err(|e| anyhow!("Failed to build Qhull: {e:?}"))?;

    let mut l: usize = 0;

    for facet in qh.facets() {
        if !facet.upper_delaunay() {
            l += 1;
        }
    }

    writeln!(file, "CELLS {} {}", l, 5 * l)?;
    for facet in qh.facets() {
        if !facet.upper_delaunay() {
            writeln!(file, "4 ")?;
            let vertices = facet
                .vertices()
                .ok_or_else(|| anyhow!("Failed to get vertices"))?;
            for vertex in vertices.iter() {
                let point_id = vertex.point_id(&qh);
                match point_id {
                    Ok(point_id) => {
                        writeln!(file, "{point_id} ")?;
                    }
                    Err(_) => {
                        bail!("Failed to get point ID");
                    }
                }
            }
        }
    }

    writeln!(file, "CELL_TYPES {l}")?;
    for _ in 0..l {
        writeln!(file, "10")?;
    }
    writeln!(file, "POINT_DATA {}", par.ncell)?;
    writeln!(file, "SCALARS H2_density float 1")?;
    writeln!(file, "LOOKUP_TABLE default")?;
    for gp_i in &gp[..par.ncell] {
        writeln!(file, "{:.6e}", gp_i.dens[0])?;
    }
    writeln!(file, "SCALARS Mol_density float 1")?;
    writeln!(file, "LOOKUP_TABLE default")?;
    if par.n_species > 0 {
        for gp_i in &gp[..par.ncell] {
            let mol_pop = gp_i
                .mol
                .as_ref()
                .ok_or_else(|| anyhow!("Failed to get molecular data"))?;
            writeln!(file, "{:.6e}", mol_pop[0].abun * gp_i.dens[0])?;
        }
    } else {
        for _ in 0..par.ncell {
            writeln!(file, "{:.6e}", 0.0)?;
        }
    }
    writeln!(file, "SCALARS Gas_temperature float 1")?;
    writeln!(file, "LOOKUP_TABLE default")?;
    for gp_i in &gp[..par.ncell] {
        writeln!(file, "{:.6e}", gp_i.t[0])?;
    }
    writeln!(file, "SCALARS velocity float 1")?;
    for gp_i in &gp[..par.ncell] {
        let length = gp_i.vel.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if length > 0.0 {
            writeln!(
                file,
                "{:.6e} {:.6e} {:.6e}",
                gp_i.vel[0] / length,
                gp_i.vel[1] / length,
                gp_i.vel[2] / length
            )?;
        } else {
            writeln!(
                file,
                "{:.6e} {:.6e} {:.6e}",
                gp_i.vel[0], gp_i.vel[1], gp_i.vel[2]
            )?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::DelaunayResult;
    use super::Grid;
    use super::{delaunay, dist_calc, reorder_grid};

    fn octahedron_with_center() -> Vec<Grid> {
        let coords = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
        ];
        coords
            .iter()
            .enumerate()
            .map(|(id, &x)| Grid {
                id: id as i32,
                x: x.to_vec(),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn delaunay_3d_builds_neighbors_sinks_and_tetrahedra() {
        let mut gp = octahedron_with_center();
        let n = gp.len();
        let DelaunayResult::Cells(cells) = delaunay(&mut gp, n, true, true).unwrap() else {
            panic!("expected Delaunay cells");
        };

        // 6 outer vertices are sinks; interior center point is not.
        for g in &gp[..6] {
            assert!(g.sink);
        }
        assert!(!gp[6].sink);

        // Center point connects to all 6 outer vertices, and adjacency is symmetric.
        assert_eq!(gp[6].num_neigh, 6);
        for (i, g) in gp.iter().enumerate() {
            assert_eq!(g.num_neigh, g.neigh.len());
            for &j in &g.neigh {
                assert!(gp[j].neigh.contains(&i));
            }
        }

        // Octahedron split around the origin has 8 tetrahedra of volume 1/6 each (total 4/3).
        assert_eq!(cells.len(), 8);
        let mut total_vol = 0.0;
        for (idx, cell) in cells.iter().enumerate() {
            assert_eq!(cell.id, idx);
            let v = |i: usize| &gp[cell.vertex[i]].x;
            let a = [v(1)[0] - v(0)[0], v(1)[1] - v(0)[1], v(1)[2] - v(0)[2]];
            let b = [v(2)[0] - v(0)[0], v(2)[1] - v(0)[1], v(2)[2] - v(0)[2]];
            let c = [v(3)[0] - v(0)[0], v(3)[1] - v(0)[1], v(3)[2] - v(0)[2]];
            let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
            total_vol += det.abs() / 6.0;
            for neigh in cell.neigh.iter().flatten() {
                assert!(cells[*neigh].neigh.contains(&Some(idx)));
            }
        }
        assert!((total_vol - 4.0 / 3.0).abs() < 1e-14);
    }

    #[test]
    fn reorder_grid_partitions_sinks_and_remaps_neighbors() {
        let mut gp = octahedron_with_center();
        let n = gp.len();
        delaunay(&mut gp, n, false, true).unwrap();

        let original_coords: Vec<Vec<f64>> = gp.iter().map(|g| g.x.clone()).collect();
        let moved = reorder_grid(&mut gp, n);
        assert_eq!(moved, 1);

        // Center point moved to index 0; all remaining 6 points are sinks.
        assert!(!gp[0].sink);
        assert_eq!(gp[0].x, original_coords[6]);
        assert!(gp[1..].iter().all(|g| g.sink));

        // IDs are sequential and every neighbor link still connects the same physical points.
        for (i, g) in gp.iter().enumerate() {
            assert_eq!(g.id, i as i32);
            for &j in &g.neigh {
                assert!(gp[j].neigh.contains(&i));
            }
        }
        assert_eq!(gp[0].num_neigh, 6);
    }

    #[test]
    fn dist_calc_populates_edge_vectors_and_lengths() {
        let mut gp = octahedron_with_center();
        let n = gp.len();
        delaunay(&mut gp, n, false, true).unwrap();
        dist_calc(&mut gp, n);

        // Every edge from the origin to an octahedron vertex has length 1.
        assert_eq!(gp[6].dir.len(), 6);
        assert_eq!(gp[6].ds.len(), 6);
        for k in 0..6 {
            assert!((gp[6].ds[k] - 1.0).abs() < 1e-15);
            let unit_norm = gp[6].dir[k].xn.iter().map(|&v| v * v).sum::<f64>().sqrt();
            assert!((unit_norm - 1.0).abs() < 1e-15);
        }
    }
}
