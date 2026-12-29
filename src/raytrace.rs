use std::array;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::mem;
use std::vec;

use anyhow::Result;
use anyhow::anyhow;
use codata as cc;
use planetes_ext::physics::Blackbody;
use planetes_ext::types::{RMatrix, RVector, UVector};
use qhull::QhBuilder;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

use crate::collparts::MolData;
use crate::config::RayTraceAlgorithm;
use crate::config::{ImageInput, ParameterInput};
use crate::constants;
use crate::constants::N_DIMS;
use crate::engine::LamKap;
use crate::grid::DelaunayResult;
use crate::grid::delaunay;
use crate::grid::{Cell, Grid};
use crate::lines::ContinuumLine;
use crate::pops::Populations;
use crate::source::{source_fn_cont, source_fn_line, source_fn_polarized};
use crate::utils::{
    calc_dust_data, calc_source_fn, gauss_line, get_dtg, get_dust_temp, get_erf, interpolate_kappa,
};

#[derive(Debug)]
pub enum RTCResult {
    NoEntryFaces {
        entry: Intersect,
    },
    Success {
        entry_intersect_first_cell: Intersect,
        chain_cell_ids: Vec<usize>,
        exit_intersects: Vec<Intersect>,
        len_chain_ptrs: usize,
    },
    FailedToBuildChain {
        entry: Intersect,
    },
}

#[derive(Debug)]
pub enum RTCError {
    SVDFail,
    NonSpan,
    SolverFail,
    TooManyEntries,
    UnknownError,
    MultipleCandidates,
    OppositeVertexAmbiguity,
    NeighborNotFound,
    NotFound,
    EmptyGrid,
    Other(String),
}

impl From<anyhow::Error> for RTCError {
    fn from(err: anyhow::Error) -> Self {
        RTCError::Other(err.to_string())
    }
}

impl std::fmt::Display for RTCError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RTCError::SVDFail => write!(f, "SVD decomposition failed"),
            RTCError::NonSpan => write!(f, "Non-spanning simplex"),
            RTCError::SolverFail => write!(f, "Solver failed"),
            RTCError::TooManyEntries => write!(f, "Too many entries"),
            RTCError::UnknownError => write!(f, "Unknown error"),
            RTCError::MultipleCandidates => write!(f, "Multiple candidates"),
            RTCError::OppositeVertexAmbiguity => write!(f, "Opposite vertex ambiguity"),
            RTCError::NeighborNotFound => write!(f, "Neighbor not found"),
            RTCError::NotFound => write!(f, "Not found"),
            RTCError::EmptyGrid => write!(f, "Grid is empty"),
            RTCError::Other(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for RTCError {}

#[derive(Debug)]
pub struct ChainContext {
    cell_visited: Vec<bool>,
    isimplex: usize,
    entry_face_index: usize,
    ncells_in_chain: usize,
    len_chain_ptrs: usize,
    chain_of_cell_ids: Vec<usize>,
    cell_exit_intersects: Vec<Intersect>,
}

impl ChainContext {
    fn build_ray_cell_chain(
        &mut self,
        ndims: usize,
        x: &RVector,
        dir: &RVector,
        rtp: &RTPreparation,
        simplices: &[Simplex],
    ) -> Result<i32, RTCError> {
        let num_faces = ndims + 1;

        let buffer_size = 1024;
        let mut intersects: Vec<Option<Intersect>> = (0..num_faces).map(|_| None).collect();
        let mut good_exit_fis = Vec::with_capacity(num_faces);
        let mut marginal_exit_fis = Vec::with_capacity(num_faces);

        let mut following_single_chain = true;
        while following_single_chain {
            self.cell_visited[self.isimplex] = true;
            if self.ncells_in_chain >= self.len_chain_ptrs {
                self.len_chain_ptrs += buffer_size;
                self.chain_of_cell_ids.resize(self.len_chain_ptrs, 0);
                self.cell_exit_intersects
                    .resize_with(self.len_chain_ptrs, || Intersect::new(ndims));
            }
            (self.chain_of_cell_ids)[self.ncells_in_chain] = self.isimplex;

            for slot in &mut intersects {
                *slot = None;
            }
            good_exit_fis.clear();
            marginal_exit_fis.clear();

            for fi in 0..num_faces {
                if fi != self.entry_face_index
                    && simplices[self.isimplex].neigh[fi].is_none_or(|n| !(self.cell_visited)[n])
                {
                    let face =
                        rtp.simplices[self.isimplex].extract_face(ndims, fi, &rtp.vertex_coords);
                    let mut intersect = face.intersect_line_with_face(x, dir);
                    intersect.fi = fi;
                    if intersect.orientation == Orientation::ExitFace {
                        if intersect.coll_par - constants::CITRUS_RT_EPS > 0.0 {
                            good_exit_fis.push(fi);
                        } else if intersect.coll_par + constants::CITRUS_RT_EPS > 0.0 {
                            marginal_exit_fis.push(fi);
                        }
                    }
                    intersects[fi] = Some(intersect);
                }
            }
            if good_exit_fis.len() > 1 {
                return Err(RTCError::MultipleCandidates);
            } else if good_exit_fis.len() == 1 || marginal_exit_fis.len() == 1 {
                let exit_fi = if good_exit_fis.len() == 1 {
                    good_exit_fis[0]
                } else {
                    marginal_exit_fis[0]
                };
                (self.cell_exit_intersects)[self.ncells_in_chain] =
                    intersects[exit_fi].take().ok_or(RTCError::NotFound)?;
                self.ncells_in_chain += 1;
                if let Some(neigh_idx) = simplices[self.isimplex].neigh[exit_fi] {
                    self.entry_face_index =
                        simplices[neigh_idx].get_new_entry_face_index(ndims, self.isimplex)?;
                    self.isimplex = neigh_idx;
                } else {
                    self.chain_of_cell_ids.truncate(self.ncells_in_chain);
                    self.cell_exit_intersects.truncate(self.ncells_in_chain);
                    self.len_chain_ptrs = self.ncells_in_chain;
                    return Ok(0);
                }
            } else {
                following_single_chain = false;
            }
        }

        if marginal_exit_fis.is_empty() {
            return Ok(3);
        }

        let saved_isimplex = self.isimplex;
        let saved_entry_face = self.entry_face_index;
        let saved_ncells = self.ncells_in_chain;

        let mut i = 0;
        let mut status = 4;
        while i < marginal_exit_fis.len() && status > 0 {
            let exit_fi = marginal_exit_fis[i];
            self.isimplex = saved_isimplex;
            self.entry_face_index = saved_entry_face;
            self.ncells_in_chain = saved_ncells;
            (self.chain_of_cell_ids)[self.ncells_in_chain] = saved_isimplex;
            (self.cell_exit_intersects)[self.ncells_in_chain] =
                intersects[exit_fi].take().ok_or(RTCError::NotFound)?;
            self.ncells_in_chain += 1;
            if let Some(neigh_idx) = simplices[saved_isimplex].neigh[exit_fi] {
                self.entry_face_index =
                    simplices[neigh_idx].get_new_entry_face_index(ndims, saved_isimplex)?;
                self.isimplex = neigh_idx;
                status = self.build_ray_cell_chain(ndims, x, dir, rtp, simplices)?;
            } else {
                self.chain_of_cell_ids.truncate(self.ncells_in_chain);
                self.cell_exit_intersects.truncate(self.ncells_in_chain);
                self.len_chain_ptrs = self.ncells_in_chain;
                return Ok(0);
            }

            i += 1;
        }

        Ok(status)
    }
}

/// NOTE: it is assumed that `vertex[i]` is opposite the face that abuts with
/// * `neigh[i]` for all `i`.
#[derive(Debug, Default)]
pub struct Simplex {
    pub id: usize,
    pub vertex: UVector,
    pub centres: RVector,
    pub neigh: Vec<Option<usize>>, // use index, not reference
}

impl Simplex {
    /// Given a simplex dc and the face index (in the range {0...numDims}) fi,
    /// this returns the desired information about that face. Note that the ordering of
    /// the elements of face.r[] is the same as the ordering of the vertices of the
    /// simplex, dc[].vertx[]; just the vertex fi is omitted.
    ///
    /// Note that the element 'centre' of the faceType struct is mean to contain the
    /// spatial coordinates of the centre of the simplex, not of the face. This is
    /// designed to facilitate orientation of the face and thus to help determine
    /// whether rays which cross it are entering or exiting the simplex.
    fn extract_face(&self, ndims: usize, fi: usize, vertex_coords: &RVector) -> Face {
        let num_faces = ndims + 1;
        let mut face = Face::new(ndims);
        let mut vvi = 0;
        for vi in 0..num_faces {
            if vi != fi {
                let gi = self.vertex[vi];
                for di in 0..ndims {
                    face.r[vvi][di] = vertex_coords[ndims * gi + di];
                }
                vvi += 1;
            }
        }
        for di in 0..ndims {
            face.simplex_centres[di] = self.centres[di];
        }
        face
    }

    /// Finds the index of the old cell in the face list of the new cell.
    fn get_new_entry_face_index(&self, ndims: usize, dci: usize) -> Result<usize, RTCError> {
        let num_faces = ndims + 1;
        self.neigh
            .iter()
            .take(num_faces)
            .enumerate()
            .find_map(|(i, &neigh_idx)| {
                if neigh_idx == Some(dci) {
                    Some(i)
                } else {
                    None
                }
            })
            .ok_or(RTCError::NotFound)
    }
}

/// This struct is meant to record all relevant information about the
/// intersection between a ray (defined by a direction unit vector 'dir' and a
/// starting position 'r') and a face of a simplex.
#[derive(Debug, Default)]
pub struct Intersect {
    /// The index (in the range {0...N}) of the face (and thus of the opposite
    /// vertex, i.e. the one 'missing' from the bary[] list of this face).
    pub fi: usize,
    /// `> 0` means the ray exits, `< 0` means it enters, `== 0` means the
    /// face is parallel to the ray.
    pub orientation: Orientation,
    pub bary: RVector,
    /// `dist` is defined via `r_int = r + dist*dir`.
    pub dist: f64,
    /// `coll_par` is a measure of how close to any edge of the face `r_int`
    /// lies.
    pub coll_par: f64,
}

impl Intersect {
    fn new(ndims: usize) -> Self {
        Self {
            bary: RVector::zeros(ndims),
            ..Default::default()
        }
    }
}

#[derive(Debug, Default, PartialEq)]
pub enum Orientation {
    ExitFace,
    EntryFace,
    #[default]
    ParallelFace,
}

#[derive(Debug, Default)]
pub struct Face {
    /// `r` is a list of the the `N` vertices of the face, each of which has `N`
    /// cartesian components.
    pub r: Vec<RVector>,
    /// `simplex_centres` is a convenience pointer array which gives
    /// the location of the geometric centres of the simplexes.
    pub simplex_centres: RVector,
}

impl Face {
    fn new(ndims: usize) -> Self {
        Self {
            r: vec![RVector::zeros(ndims); ndims],
            simplex_centres: RVector::zeros(ndims),
        }
    }

    /// Each of the faces of a polytope in N spatial dimensions is itself a polytope in
    /// N-1 dimensions. Each face can therefore be represented via the coordinates of
    /// its vertices expressed in an (N-1)-dimensional frame oriented so as to be
    /// parallel to the face. The function of the present routine is to perform this
    /// decomposition and to return both the (N-1)-dimensional frame (specified via the
    /// coordinates in N dimensions of its N-1 basis vectors) and the coordinates in it
    /// of each of the M face vertices. (If the face is simplicial, M==N.)
    ///
    /// Note that numVertices (a.k.a. M) is expected to be >= numDims (a.k.a. N). The
    /// thing would not make much sense otherwise.
    fn basis(&self, nvertices: usize) -> FaceBasis {
        let ndims = self.r.len();
        let mut vs = vec![RVector::zeros(ndims); nvertices - 1];
        let mut facebasis = FaceBasis::new(ndims);
        for di in 0..ndims {
            facebasis.origin[di] = self.r[0][di];
        }
        for (vi, vsi) in vs.iter_mut().enumerate().take(nvertices - 1) {
            for di in 0..ndims {
                vsi[di] = self.r[vi + 1][di] - self.r[0][di];
            }
        }
        for i in 0..(ndims - 1) {
            for di in 0..ndims {
                facebasis.axes[i][di] = vs[i][di];
            }
            for j in 0..i {
                let mut dotval = 0.0;
                for di in 0..ndims {
                    dotval += facebasis.axes[i][di] * facebasis.axes[j][di];
                }
                for di in 0..ndims {
                    facebasis.axes[i][di] -= dotval * facebasis.axes[j][di];
                }
            }
            let mut norm = 0.0;
            for di in 0..ndims {
                norm += facebasis.axes[i][di] * facebasis.axes[i][di];
            }
            norm = 1.0 / norm.sqrt();
            for di in 0..ndims {
                facebasis.axes[i][di] *= norm;
            }
        }

        for ddi in 0..(ndims - 1) {
            facebasis.r[0][ddi] = 0.0;
        }
        for vi in 1..nvertices {
            for ddi in 0..(ndims - 1) {
                let mut dotval = 0.0;
                for di in 0..ndims {
                    dotval += vs[vi - 1][di] * facebasis.axes[ddi][di];
                }
                facebasis.r[vi][ddi] = dotval;
            }
        }
        facebasis
    }

    fn intersect_line_with_face(&self, x: &RVector, dir: &RVector) -> Intersect {
        let ndims = self.r.len();
        let mut vs = RMatrix::zeros((ndims - 1, ndims));
        let mut norm = RVector::zeros(ndims);
        let mut px_in_face = RVector::zeros(ndims - 1);
        let mut t_mat = vec![RVector::zeros(ndims - 1); ndims - 1];
        let mut b_vec = RVector::zeros(ndims - 1);
        let mut intersect = Intersect::new(ndims);

        for vi in 0..(ndims - 1) {
            for di in 0..ndims {
                vs[[vi, di]] = self.r[vi + 1][di] - self.r[0][di];
            }
        }
        if ndims == 2 {
            norm[0] = -vs[[0, 1]];
            norm[1] = vs[[0, 0]];
        } else if ndims == 3 {
            // Calculate norm via cross product.
            for di in 0..ndims {
                let j = (di + 1) % ndims;
                let k = (di + 2) % ndims;
                norm[di] = vs[[0, j]] * vs[[1, k]] - vs[[0, k]] * vs[[1, j]];
            }
        } else {
            unreachable!("only 2D and 3D simplices are supported");
        }

        let mut test_sum_for_clockwise = 0.0;
        for di in 0..ndims {
            test_sum_for_clockwise += norm[di] * (self.r[0][di] - self.simplex_centres[di]);
        }
        if test_sum_for_clockwise < 0.0 {
            norm *= -1.0;
        }

        let norm_dot_dx = (&norm * dir).sum();
        intersect.orientation = match norm_dot_dx {
            x if x > 0.0 => Orientation::ExitFace,
            x if x < 0.0 => Orientation::EntryFace,
            _ => return intersect,
        };

        let mut numerator = 0.0;
        for di in 0..ndims {
            numerator += norm[di] * (self.r[0][di] - x[di]);
        }
        intersect.dist = numerator / norm_dot_dx;
        let face_plus_basis = self.basis(ndims);
        for i in 0..(ndims - 1) {
            px_in_face[i] = 0.0;
            for di in 0..ndims {
                px_in_face[i] += (x[di] + intersect.dist * dir[di] - face_plus_basis.origin[di])
                    * face_plus_basis.axes[i][di];
            }
        }

        if ndims == 2 || ndims == 3 {
            for i in 0..(ndims - 1) {
                for j in 0..(ndims - 1) {
                    t_mat[i][j] = face_plus_basis.r[j + 1][i] - face_plus_basis.r[0][i];
                    b_vec[i] = px_in_face[i] - face_plus_basis.r[0][i];
                }
            }
            if ndims == 2 {
                intersect.bary[1] = b_vec[0] / t_mat[0][0];
            } else {
                let det = t_mat[0][0] * t_mat[1][1] - t_mat[0][1] * t_mat[1][0];
                intersect.bary[1] = (t_mat[1][1] * b_vec[0] - t_mat[0][1] * b_vec[1]) / det;
                intersect.bary[2] = (-t_mat[1][0] * b_vec[0] + t_mat[0][0] * b_vec[1]) / det;
            }
        } else {
            unreachable!("only 2D and 3D simplices are supported");
        }

        intersect.bary[0] = 1.0;
        for i in 1..ndims {
            intersect.bary[0] -= intersect.bary[i];
        }
        let di = 0;
        if intersect.bary[di] < 0.5 {
            intersect.coll_par = intersect.bary[di];
        } else {
            intersect.coll_par = 1.0 - intersect.bary[di];
        }
        for di in 1..ndims {
            if intersect.bary[di] < 0.5 {
                if intersect.bary[di] < intersect.coll_par {
                    intersect.coll_par = intersect.bary[di];
                }
            } else if 1.0 - intersect.bary[di] < intersect.coll_par {
                intersect.coll_par = 1.0 - intersect.bary[di];
            }
        }

        intersect
    }
}

#[derive(Debug, Default)]
pub struct FaceBasis {
    pub axes: Vec<RVector>,
    ///  `r` expresses the location of the N vertices of a simplicial polytope face
    /// in N-space, in terms of components along the N-1 orthogonal axes in the
    /// sub-plane of the face. Thus you should malloc r as r[N][N-1].
    pub r: Vec<RVector>,
    pub origin: RVector,
}

impl FaceBasis {
    fn new(ndims: usize) -> Self {
        FaceBasis {
            axes: vec![RVector::zeros(ndims); ndims - 1],
            r: vec![RVector::zeros(ndims - 1); ndims],
            origin: RVector::zeros(ndims),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct RayData {
    pub x: f64,
    pub y: f64,
    pub intensity: RVector,
    pub tau: RVector,
    pub ppi: usize,
    pub is_inside_image: bool,
}

#[derive(Debug, Default)]
pub struct BaryVelocityBuffer {
    pub num_vertices: usize,
    pub num_edges: usize,
    pub edge_vertex_indices: Vec<[usize; 2]>,
    pub vertex_velocities: Vec<RVector>,
    pub edge_velocities: Vec<RVector>,
    pub entry_cell_bary: RVector,
    pub mid_cell_bary: RVector,
    pub exit_cell_bary: RVector,
    pub shape_fns: RVector,
}

impl BaryVelocityBuffer {
    fn new() -> Self {
        let num_vertices = N_DIMS + 1;
        let num_edges = num_vertices * (num_vertices - 1) / 2;
        let mut vb = BaryVelocityBuffer {
            num_vertices,
            num_edges,
            entry_cell_bary: RVector::zeros(num_vertices),
            mid_cell_bary: RVector::zeros(num_vertices),
            exit_cell_bary: RVector::zeros(num_vertices),
            vertex_velocities: vec![RVector::zeros(N_DIMS); num_vertices],
            edge_vertex_indices: vec![[0; 2]; num_edges],
            edge_velocities: vec![RVector::zeros(N_DIMS); num_edges],
            shape_fns: RVector::zeros(num_vertices + num_edges),
        };
        let mut ei = 0;
        for i0 in 0..vb.num_vertices - 1 {
            for i1 in i0 + 1..vb.num_vertices {
                vb.edge_vertex_indices[ei][0] = i0;
                vb.edge_vertex_indices[ei][1] = i1;
                ei += 1;
            }
        }
        vb
    }
}

#[derive(Debug, Default)]
pub struct GridInterp {
    pub x: [f64; N_DIMS],
    pub magnetic_field: RVector,
    pub x_component_ray: f64,
    pub mol: Vec<Populations>,
    pub cont: ContinuumLine,
}

pub struct RTPreparation {
    pub simplices: Vec<Simplex>,
    // pub vel_buffer: Option<BaryVelocityBuffer>,
    pub vertex_coords: RVector,
}

#[derive(Debug, Default)]
struct InterCellKey {
    exited_face_ids: [usize; 3],
    fi_entered_cell: i32,
}

fn follow_ray_through_cells(
    ndims: usize,
    x: &RVector,
    dir: &RVector,
    rtp: &RTPreparation,
) -> Result<RTCResult, RTCError> {
    const MAX_NUM_ENTRY_FACES: usize = 100;
    let num_faces = ndims + 1;

    let mut num_entry_faces = 0;
    let mut entry_simplices = Vec::new();
    let mut entry_fis = Vec::new();
    let mut entry_intersects = Vec::new();

    for (isimplex, simplex) in rtp.simplices.iter().enumerate() {
        for (fi, neigh) in simplex.neigh.iter().take(num_faces).enumerate() {
            if neigh.is_none() {
                let face = rtp.simplices[isimplex].extract_face(ndims, fi, &rtp.vertex_coords);
                let mut intersect = face.intersect_line_with_face(x, dir);
                intersect.fi = fi;
                if intersect.orientation == Orientation::EntryFace
                    && intersect.coll_par + constants::CITRUS_RT_EPS > 0.0
                {
                    if num_entry_faces > MAX_NUM_ENTRY_FACES {
                        return Err(RTCError::TooManyEntries);
                    }
                    entry_simplices.push(isimplex);
                    entry_fis.push(fi);
                    entry_intersects.push(intersect);
                    num_entry_faces += 1;
                }
            }
        }
    }

    if num_entry_faces == 0 {
        return Ok(RTCResult::NoEntryFaces {
            entry: Intersect::default(),
        });
    }

    let mut i = 0;
    let mut status = 1;
    let mut cntxt = ChainContext {
        cell_visited: vec![false; rtp.simplices.len()],
        isimplex: 0,
        entry_face_index: 0,
        ncells_in_chain: 0,
        len_chain_ptrs: 0,
        chain_of_cell_ids: Vec::with_capacity(1024),
        cell_exit_intersects: Vec::with_capacity(1024),
    };
    while i < num_entry_faces && status > 0 {
        cntxt.cell_visited.fill(false);
        cntxt.isimplex = entry_simplices[i];
        cntxt.entry_face_index = entry_fis[i];
        cntxt.ncells_in_chain = 0;
        status = cntxt.build_ray_cell_chain(ndims, x, dir, rtp, rtp.simplices.as_slice())?;
        i += 1;
    }

    if status == 0 {
        Ok(RTCResult::Success {
            entry_intersect_first_cell: mem::take(&mut entry_intersects[i - 1]),
            chain_cell_ids: cntxt.chain_of_cell_ids,
            exit_intersects: cntxt.cell_exit_intersects,
            len_chain_ptrs: cntxt.len_chain_ptrs,
        })
    } else {
        Ok(RTCResult::FailedToBuildChain {
            entry: Intersect::default(),
        })
    }
}

fn calc_grid_cont_dust_opacity(
    gp: &mut [Grid],
    par: &ParameterInput,
    freq: f64,
    lam_kap: Option<&LamKap>,
) -> Result<()> {
    const DEFAULT_GAS_TO_DUST_RATIO: f64 = 100.0;

    let kappa = match lam_kap {
        Some(lk) => RVector::from_elem(1, interpolate_kappa(freq, &lk.lam.view(), &lk.kap.view())?),
        None => RVector::from_elem(1, 0.0),
    };

    let mut knus = RVector::from_elem(1, 0.0);
    let mut dusts = RVector::from_elem(1, 0.0);
    let freqs = RVector::from_elem(1, freq);

    for gpi in gp.iter_mut().take(par.ncell) {
        let t_kelvin = get_dust_temp(&gpi.t);
        let dtg = get_dtg(par, &gpi.dens.view(), DEFAULT_GAS_TO_DUST_RATIO);
        calc_dust_data(
            &mut knus,
            &mut dusts,
            &kappa.view(),
            &freqs.view(),
            t_kelvin,
            dtg,
            1,
        );
        gpi.cont.knu = knus[0];
        gpi.cont.dust = dusts[0];
    }

    Ok(())
}

/// The bulk velocity of the model material can vary significantly with position,
/// thus so can the value of the line-shape function at a given frequency and
/// direction. The present function calculates 'vfac', an approximate average of the
/// line-shape function along a path of length ds in the direction of the line of
/// sight.
///
/// # Note
/// This is called from within the multi-threaded block.
fn calc_line_amp_sample(projection_velocities: &RVector, delta_v: f64, binv: f64) -> f64 {
    if projection_velocities.is_empty() {
        return 0.0;
    }
    let sum: f64 = projection_velocities
        .iter()
        .map(|&proj_vel| gauss_line(delta_v - proj_vel, binv))
        .sum();
    sum / (projection_velocities.len() as f64)
}

/// The bulk velocity of the model material can vary significantly with position,
/// thus so can the value of the line-shape function at a given frequency and
/// direction. The present function calculates 'vfac', an approximate average of the
/// line-shape function along a path of length ds in the direction of the line of
/// sight.
///
/// # Note
/// This is called from within the multi-threaded block.
fn calc_line_amp_interp(binv: f64, delta_v: f64, projection_vel_ray: f64) -> f64 {
    gauss_line(delta_v - projection_vel_ray, binv)
}

/// Approximates the average line-shape function along a path segment.
///
/// The bulk velocity of the model material can vary significantly with position,
/// which affects the value of the line-shape function at a given frequency and
/// direction. This function computes `vfac`, an approximate average of the
/// line-shape function along a path of length `ds` in the direction of the
/// line of sight.
///
/// # Note
/// This function is invoked within a multi-threaded context.
fn calc_line_amp_erf(
    binv: f64,
    delta_v: f64,
    projection_vel_old: f64,
    projection_vel_new: f64,
) -> f64 {
    const THRESHOLD: f64 = 1e-4;

    let vb_old = binv * (delta_v - projection_vel_old);
    let vb_new = binv * (delta_v - projection_vel_new);
    if (vb_new - vb_old).abs() > (2.0 * THRESHOLD) {
        get_erf(vb_old, vb_new)
    } else {
        gauss_line(f64::midpoint(vb_new, vb_old), 1.0)
    }
}

/// Computes the distance to the next Voronoi face in a given direction.
///
/// Returns `ds`, the (always positive) distance from the current position `x`
/// to the next Voronoi face in the direction of vector `dx`, and `nposn`,
/// the ID of the neighboring grid cell adjacent to that face.
///
/// # Note
/// This function is invoked within a multi-threaded context.
fn line_plane_intersect(
    grid: &Grid,
    x: &RVector,
    dx: &RVector,
    mut ds: f64,
    cutoff: f64,
) -> (f64, usize) {
    let mut nposn = grid.id as usize;
    for i in 0..grid.num_neigh {
        let numerator = (grid.x[0] + grid.dir[i].x[0] / 2.0 - x[0]) * grid.dir[i].x[0]
            + (grid.x[1] + grid.dir[i].x[1] / 2.0 - x[1]) * grid.dir[i].x[1]
            + (grid.x[2] + grid.dir[i].x[2] / 2.0 - x[2]) * grid.dir[i].x[2];
        let denominator =
            dx[0] * grid.dir[i].x[0] + dx[1] * grid.dir[i].x[1] + dx[2] * grid.dir[i].x[2];
        if denominator.abs() > 0.0 {
            let newdist = numerator / denominator;
            if newdist < ds && newdist > cutoff {
                ds = newdist;
                nposn = grid.neigh[i];
            }
        }
    }
    (ds, nposn)
}

/// Evaluates the light intensity along a line of sight for a given image pixel.
///
/// For a specified pixel position, this function computes the total light
/// emitted or absorbed along the corresponding line of sight through the
/// (potentially rotated) model. The computation is performed across multiple
/// frequencies—one per channel in the output image.
///
/// The algorithm follows a similar approach to `calculateJBar()`, which determines
/// the average radiant flux impinging on a grid cell. A notional photon is
/// initiated at the model side nearest to the observer and propagated in the
/// receding direction until it reaches the far side.
///
/// While this approach is conceptually non-physical, it simplifies the computation.
///
/// # Note
/// This function is invoked within a multi-threaded context.
fn trace_ray(
    ray: &mut RayData,
    gp: &[Grid],
    img: &ImageInput,
    par: &ParameterInput,
    mol_data: &[MolData],
) -> Result<(), RTCError> {
    const N_STEPS_THROUGH_CELL: usize = 10;
    const N_STEPS_INV: f64 = 1.0 / (N_STEPS_THROUGH_CELL as f64);
    let projection_velocities = RVector::zeros(N_STEPS_THROUGH_CELL);

    let cutoff = par.min_scale * 1.0e-7;
    let xp = ray.x;
    let yp = ray.y;
    if xp * xp + yp * yp > par.radius_squ {
        return Ok(());
    }

    let mut x = RVector::zeros(N_DIMS);
    let mut dx = RVector::zeros(N_DIMS);

    let zp = -(par.radius_squ - (xp * xp + yp * yp)).sqrt();
    for di in 0..N_DIMS {
        x[di] = xp * img.rotation_matrix[[di, 0]]
            + yp * img.rotation_matrix[[di, 1]]
            + zp * img.rotation_matrix[[di, 2]];
        dx[di] = img.rotation_matrix[[di, 2]];
    }

    let mut dist2 = (x[0] - gp[0].x[0]) * (x[0] - gp[0].x[0])
        + (x[1] - gp[0].x[1]) * (x[1] - gp[0].x[1])
        + (x[2] - gp[0].x[2]) * (x[2] - gp[0].x[2]);
    let mut posn = 0;
    for (i, gpi) in gp.iter().enumerate().take(par.ncell).skip(1) {
        let ndist2 = (x[0] - gpi.x[0]) * (x[0] - gpi.x[0])
            + (x[1] - gpi.x[1]) * (x[1] - gpi.x[1])
            + (x[2] - gpi.x[2]) * (x[2] - gpi.x[2]);
        if ndist2 < dist2 {
            posn = i;
            dist2 = ndist2;
        }
    }
    let mut col = 0.0;
    while col < 2.0 * zp.abs() {
        let (ds, nposn) = line_plane_intersect(&gp[posn], &x, &dx, -2.0 * zp - col, cutoff);
        if par.polarization {
            let (snu_pol, alpha) =
                source_fn_polarized(&gp[posn].mag_field, &gp[posn].cont, &img.rotation_matrix)?;
            let dtau = alpha * ds;
            let (mut remnant_snu, _) = calc_source_fn(dtau, par.taylor_cutoff);
            remnant_snu *= ds;
            for (stokesi, snu_poli) in snu_pol.iter().enumerate().take(img.nchan) {
                let brightness_increment = (-ray.tau[stokesi]).exp() * remnant_snu * snu_poli;
                ray.intensity[stokesi] += brightness_increment;
                ray.tau[stokesi] += dtau;
            }
        } else if img.do_line && par.use_vel_func_in_raytrace {
            for i in 0..N_STEPS_THROUGH_CELL {
                let _ = i as f64 * ds * N_STEPS_INV;
                // let vel = velocity(x[0] + (dx[0] * d), x[1] + (dx[1] * d), x[2] + (dx[2] * d));
                // projection_velocities[i] = dx.dot(&vel);
            }
            let mut cont_jnu = 0.0;
            let mut cont_alpha = 0.0;
            (cont_jnu, cont_alpha) = source_fn_cont(cont_jnu, cont_alpha, &gp[posn].cont);
            for ichan in 0..img.nchan {
                let mut jnu = cont_jnu;
                let mut alpha = cont_alpha;
                let v_this_chan = (ichan as f64 - (img.nchan - 1) as f64 * 0.5) * img.vel_res;
                if img.do_line {
                    for moli in 0..par.n_species {
                        for linei in 0..mol_data[moli].nline {
                            if mol_data[moli].freq[linei] > img.freq - img.bandwidth * 0.5
                                && mol_data[moli].freq[linei] < img.freq + img.bandwidth * 0.5
                            {
                                let line_red_shift = if let Some(trans) = img.trans {
                                    (mol_data[moli].freq[trans] - mol_data[moli].freq[linei])
                                        / mol_data[moli].freq[trans]
                                        * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS
                                } else {
                                    (img.freq - mol_data[moli].freq[linei])
                                        / mol_data[moli].freq[linei]
                                        * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS
                                };
                                let delta_v = v_this_chan - img.source_velocity - line_red_shift;
                                let binv = if let Some(mols) = &gp[posn].mol {
                                    mols[moli].binv
                                } else {
                                    // This should never happen
                                    return Err(RTCError::EmptyGrid);
                                };
                                let vfac = if par.use_vel_func_in_raytrace {
                                    calc_line_amp_sample(&projection_velocities, delta_v, binv)
                                } else {
                                    gauss_line(delta_v - dx.dot(&gp[posn].vel), binv)
                                };
                                if let Some(mols) = &gp[posn].mol {
                                    (jnu, alpha) = source_fn_line(
                                        &mols[moli],
                                        &mol_data[moli],
                                        vfac,
                                        linei,
                                        jnu,
                                        alpha,
                                    );
                                } else {
                                    return Err(RTCError::EmptyGrid);
                                }
                            }
                        }
                    }
                }
                let dtau = alpha * ds;
                let (mut remnant_snu, _) = calc_source_fn(dtau, par.taylor_cutoff);
                remnant_snu *= jnu * ds;
                let brightness_increment = (-ray.tau[ichan]).exp() * remnant_snu;
                ray.intensity[ichan] += brightness_increment;
                ray.tau[ichan] += dtau;
            }
        }

        for di in 0..N_DIMS {
            x[di] += ds * dx[di];
        }
        col += ds;
        posn = nposn;
    }
    Ok(())
}

/// Performs linear interpolation over a simplex (triangle) using barycentric coordinates.
///
/// This function takes:
/// 1. `N` values `V_i` at the vertices of a simplex (triangle),
/// 2. The barycentric coordinates of a point within the simplex,
///    and returns the interpolated value at that point.
///
/// This approach is equivalent to using linear shape functions in Finite Element Analysis.
/// The interpolation uses shape functions `Q_i`, where each shape function:
/// - Is zero at all vertices except the `i`-th,
/// - Has value one at the `i`-th vertex.
///
/// The interpolated value at point `r_` is computed as:
///
/// ```
///           N
///           ┌
/// f(r_) =   │   V_i * Q_i(r_)
///           └
///          i=1
/// ```
///
/// For linear interpolation, each shape function `Q_i(r_)` is equal to the `i`-th barycentric coordinate `B_i` of `r_`.
///
/// In this case, `N == 3`; the simplex is a triangular face of a Delaunay cell,
/// and the interpolation point is the intersection of a ray with that face.
/// This technique is used to interpolate several grid-based quantities.
///
/// For further reference, see the Wikipedia article on [Barycentric coordinates](https://en.wikipedia.org/wiki/Barycentric_coordinate_system).
///
/// # Note
/// This is called from within the multi-threaded block.
fn do_barycentric_interpolation(
    gip: &mut GridInterp,
    gp: &[Grid],
    mol_data: &[MolData],
    par: &ParameterInput,
    gis: &[usize; 3],
    intersect: &Intersect,
    x_cmpts_ray: &RVector,
) {
    gip.x_component_ray = intersect.bary.dot(x_cmpts_ray);
    for di in 0..N_DIMS {
        let vals: RVector = gis.iter().map(|&i| gp[i].x[di]).collect();
        gip.x[di] = vals.dot(&intersect.bary);
    }
    for di in 0..3 {
        let vals: RVector = gis.iter().map(|&i| gp[i].mag_field[di]).collect();
        gip.magnetic_field[di] = vals.dot(&intersect.bary);
    }
    for (moli, mdi) in mol_data.iter().enumerate().take(par.n_species) {
        let binvals: RVector = gis
            .iter()
            .filter_map(|&i| {
                gp[i]
                    .mol
                    .as_ref()
                    .and_then(|mol_vec| mol_vec.get(moli).map(|m| m.binv))
            })
            .collect();
        gip.mol[moli].binv = binvals.dot(&intersect.bary);
        for leveli in 0..mdi.nlev {
            let vals: RVector = gis
                .iter()
                .filter_map(|&i| {
                    gp[i]
                        .mol
                        .as_ref()
                        .and_then(|mol_vec| mol_vec.get(moli).map(|m| m.spec_num_dens[leveli]))
                })
                .collect();
            gip.mol[moli].spec_num_dens[leveli] = vals.dot(&intersect.bary);
        }
    }
    let dustvals: RVector = gis.iter().map(|&i| gp[i].cont.dust).collect();
    gip.cont.dust = dustvals.dot(&intersect.bary);
    let knuvals: RVector = gis.iter().map(|&i| gp[i].cont.knu).collect();
    gip.cont.knu = knuvals.dot(&intersect.bary);
}

fn do_segment_interpolation(
    gips: &mut [GridInterp],
    par: &ParameterInput,
    mol_data: &[MolData],
    ia: usize,
    si: usize,
    n_seg_inv: f64,
) {
    let frac_a = (si as f64 + 0.5) * n_seg_inv;
    let frac_b = 1.0 - frac_a;
    let ib = 1 - ia;

    gips[2].x_component_ray = frac_a * gips[ib].x_component_ray + frac_b * gips[ia].x_component_ray;

    for di in 0..N_DIMS {
        gips[2].x[di] = frac_a * gips[ib].x[di] + frac_b * gips[ia].x[di];
    }
    for di in 0..3 {
        gips[2].magnetic_field[di] =
            frac_a * gips[ib].magnetic_field[di] + frac_b * gips[ia].magnetic_field[di];
    }

    for (moli, mdi) in mol_data.iter().enumerate().take(par.n_species) {
        gips[2].mol[moli].binv =
            frac_a * gips[ib].mol[moli].binv + frac_b * gips[ia].mol[moli].binv;
        for leveli in 0..mdi.nlev {
            gips[2].mol[moli].spec_num_dens[leveli] = frac_a
                * gips[ib].mol[moli].spec_num_dens[leveli]
                + frac_b * gips[ia].mol[moli].spec_num_dens[leveli];
        }
    }

    gips[2].cont.dust = frac_a * gips[ib].cont.dust + frac_b * gips[ia].cont.dust;
    gips[2].cont.knu = frac_a * gips[ib].cont.knu + frac_b * gips[ia].cont.knu;
}

fn calc_second_order_shape_functions(
    buffer: &mut BaryVelocityBuffer,
    rayi: usize,
) -> Result<(), RTCError> {
    let barys = match rayi {
        0 => &buffer.entry_cell_bary,
        1 => &buffer.exit_cell_bary,
        2 => &buffer.mid_cell_bary,
        _ => return Err(RTCError::Other("Bad ray index".to_string())),
    };

    let mut counter = 0;
    for vi in 0..buffer.num_vertices {
        buffer.shape_fns[counter] = barys[vi] * (2.0 * barys[vi] - 1.0);
        counter += 1;
    }

    for ei in 0..buffer.num_edges {
        buffer.shape_fns[counter] = 4.0
            * barys[buffer.edge_vertex_indices[ei][0]]
            * (barys[buffer.edge_vertex_indices[ei][1]]);
        counter += 1;
    }

    Ok(())
}

fn do_barycentric_interpolation_vel<const N_DIMS: usize>(
    vels: &mut RVector,
    buffer: &BaryVelocityBuffer,
) {
    vels.fill(0.0);
    let mut counter = 0;
    for vi in 0..buffer.num_vertices {
        for (di, vel) in vels.iter_mut().enumerate().take(N_DIMS) {
            *vel += buffer.vertex_velocities[vi][di] * buffer.shape_fns[counter];
        }
        counter += 1;
    }
    for ei in 0..buffer.num_edges {
        for (di, vel) in vels.iter_mut().enumerate().take(N_DIMS) {
            *vel += buffer.edge_velocities[ei][di] * buffer.shape_fns[counter];
        }
        counter += 1;
    }
}

fn do_barycentric_interpolations_vel<const N_DIMS: usize, const SAMPLES: usize>(
    buffer: &mut BaryVelocityBuffer,
    ray_velocities: &mut [RVector; SAMPLES],
    do_ray: [bool; 3],
) -> Result<(), RTCError> {
    for i in 0..3 {
        if do_ray[i] {
            calc_second_order_shape_functions(buffer, i)?;
            do_barycentric_interpolation_vel::<N_DIMS>(&mut ray_velocities[i], buffer);
        }
    }
    Ok(())
}

fn do_segment_interpolation_scalar(ys: &RVector, x: f64) -> f64 {
    let mut shape_fns = RVector::zeros(3);
    shape_fns[0] = (x - 1.0) * (2.0 * x - 1.0);
    shape_fns[1] = x * (2.0 * x - 1.0);
    shape_fns[2] = 4.0 * x * (1.0 - x);
    ys.dot(&shape_fns)
}

/// For a given image pixel position, this function evaluates the intensity of the
/// total light emitted/absorbed along that line of sight through the (possibly
/// rotated) model. The calculation is performed for several frequencies, one per
/// channel of the output image.
///
/// Note that the algorithm employed here to solve the RTE is similar to that
/// employed in the function calculateJBar() which calculates the average radiant
/// flux impinging on a grid cell: namely the notional photon is started at the side
/// of the model near the observer and 'propagated' in the receding direction until
/// it 'reaches' the far side. This is rather non-physical in conception but it
/// makes the calculation easier.
///
/// This version of traceray implements a new algorithm in which the population
/// values are interpolated linearly from those at the vertices of the Delaunay cell
/// which the working point falls within.
///
/// A note about the object 'gips': this is an array with 3 elements, each one a
/// struct of type 'gridInterp'. This struct is meant to store as many of the
/// grid-point quantities (interpolated from the appropriate values at actual grid
/// locations) as are necessary for solving the radiative transfer equations along
/// the ray path. The first 2 entries give the values for the entry and exit points
/// to a Delaunay cell, but which is which can change, and is indicated via the
/// variables entryI and exitI (this is a convenience to avoid copying the values,
/// since the values for the exit point of one cell are obviously just those for
/// entry point of the next). The third entry stores values interpolated along the
/// ray path within a cell.
///
/// # Note
/// This is called from within the multi-threaded block.
fn trace_ray_smooth(
    ray: &mut RayData,
    gips: &mut [GridInterp],
    gp: &[Grid],
    img: &ImageInput,
    par: &ParameterInput,
    mol_data: &[MolData],
    rtp: &RTPreparation,
) -> Result<(), RTCError> {
    const NUM_SEGMENTS: usize = 5;
    const N_SEGMENTS_INV: f64 = 1.0 / (NUM_SEGMENTS as f64);

    const NUM_FACES: usize = N_DIMS + 1;
    const N_VERT_PER_FACE: usize = 3;
    const NUM_RAY_INTERP_SAMPLE: usize = 3;

    for ichan in 0..img.nchan {
        ray.tau[ichan] = 0.0;
        ray.intensity[ichan] = 0.0;
    }

    let xp = ray.x;
    let yp = ray.y;

    if (xp * xp + yp * yp) > par.radius_squ {
        return Ok(());
    }

    let mut x = RVector::zeros(N_DIMS);
    let mut dir = RVector::zeros(N_DIMS);

    let zp = -(par.radius_squ - (xp * xp + yp * yp)).sqrt();
    for di in 0..N_DIMS {
        x[di] = xp * img.rotation_matrix[[di, 0]]
            + yp * img.rotation_matrix[[di, 1]]
            + zp * img.rotation_matrix[[di, 2]];
        dir[di] = img.rotation_matrix[[di, 2]];
    }

    let status = follow_ray_through_cells(N_DIMS, &x, &dir, rtp)?;
    let RTCResult::Success {
        entry_intersect_first_cell,
        chain_cell_ids,
        exit_intersects,
        len_chain_ptrs,
    } = status
    else {
        return Ok(());
    };
    // let (entry_intersect_first_cell, chain_cell_ids, exit_intersects, len_chain_ptrs) = match status
    // {
    //     RTCResult::Success {
    //         entry_intersect_first_cell,
    //         chain_cell_ids,
    //         exit_intersects,
    //         len_chain_ptrs,
    //     } => (
    //         entry_intersect_first_cell,
    //         chain_cell_ids,
    //         exit_intersects,
    //         len_chain_ptrs,
    //     ),
    //     _ => return Ok(()),
    // };

    let mut gis = [[0; N_VERT_PER_FACE]; 2];

    let (inter_cell_keys, mut vel_buffer): (Vec<InterCellKey>, Option<BaryVelocityBuffer>) =
        if img.do_line && img.do_interpolate_vels {
            let vel_buffer = BaryVelocityBuffer::new();
            let mut inter_cell_keys = Vec::with_capacity(len_chain_ptrs - 1);
            let mut dci1 = chain_cell_ids[0];
            for ci in 0..len_chain_ptrs - 1 {
                let dci0 = dci1;
                dci1 = chain_cell_ids[ci + 1];
                let mut vvi = 0;
                for fi in 0..NUM_FACES {
                    if fi != exit_intersects[ci].fi {
                        gis[0][vvi] = rtp.simplices[dci0].vertex[fi];
                        vvi += 1;
                    }
                }
                inter_cell_keys.push(InterCellKey {
                    fi_entered_cell: -1,
                    ..Default::default()
                });

                let mut vvi = 0;
                for vi in 0..vel_buffer.num_vertices {
                    let trial_gi = rtp.simplices[dci1].vertex[vi];
                    if let Some(fi) = gis[0]
                        .iter()
                        .take(N_VERT_PER_FACE)
                        .position(|&g| g == trial_gi)
                    {
                        inter_cell_keys[ci].exited_face_ids[vvi] = fi;
                        vvi += 1;
                    } else {
                        if inter_cell_keys[ci].fi_entered_cell != -1 {
                            return Err(RTCError::OppositeVertexAmbiguity);
                        }
                        inter_cell_keys[ci].fi_entered_cell = vi as i32;
                    }
                }
            }
            (inter_cell_keys, Some(vel_buffer))
        } else {
            (Vec::new(), None)
        };

    let mut entry_index = 0;
    let mut exit_index = 1;
    let dci = chain_cell_ids[0];

    let mut vvi = 0;
    for fi in 0..NUM_FACES {
        if fi != entry_intersect_first_cell.fi {
            gis[entry_index][vvi] = rtp.simplices[dci].vertex[fi];
            vvi += 1;
        }
    }

    let mut x_components_ray = Vec::with_capacity(N_VERT_PER_FACE);

    for vi in 0..N_VERT_PER_FACE {
        let mut gpis = Vec::with_capacity(N_DIMS);
        for val in &gp[gis[entry_index][vi]].x {
            gpis.push(*val);
        }
        let gpis = RVector::from_vec(gpis);
        x_components_ray.push(dir.dot(&gpis));
    }

    do_barycentric_interpolation(
        &mut gips[entry_index],
        gp,
        mol_data,
        par,
        &gis[entry_index],
        &entry_intersect_first_cell,
        &RVector::from_vec(x_components_ray),
    );

    let mut do_ray = [true; NUM_RAY_INTERP_SAMPLE];
    let mut ray_velocities: [RVector; NUM_RAY_INTERP_SAMPLE] =
        array::from_fn(|_| RVector::zeros(N_DIMS));

    let mut projection_ray_velocities = RVector::zeros(NUM_RAY_INTERP_SAMPLE);

    for ci in 0..len_chain_ptrs {
        let dci = chain_cell_ids[ci];
        let mut vvi = 0;
        for fi in 0..NUM_FACES {
            if fi != exit_intersects[ci].fi {
                gis[exit_index][vvi] = rtp.simplices[dci].vertex[fi];
                vvi += 1;
            }
        }
        let mut x_components_ray = Vec::with_capacity(N_VERT_PER_FACE);

        for vi in 0..N_VERT_PER_FACE {
            let mut gpis = Vec::with_capacity(N_DIMS);
            for val in &gp[gis[exit_index][vi]].x {
                gpis.push(*val);
            }
            let gpis = RVector::from_vec(gpis);
            x_components_ray.push(dir.dot(&gpis));
        }
        do_barycentric_interpolation(
            &mut gips[exit_index],
            gp,
            mol_data,
            par,
            &gis[exit_index],
            &exit_intersects[ci],
            &RVector::from_vec(x_components_ray),
        );

        let mut projection_vel_old = 0.0;
        let mut projection_vel_offset = 0.0;
        let mut projection_vel_new = 0.0;
        let projection_vel_ray = 0.0;

        if img.do_line
            && img.do_interpolate_vels
            && let Some(ref mut buffer) = vel_buffer
        {
            for vi in 0..buffer.num_vertices {
                let gi = rtp.simplices[dci].vertex[vi];
                for di in 0..N_DIMS {
                    buffer.vertex_velocities[vi][di] = gp[gi].vel[di];
                }
            }
            for ei in 0..buffer.num_edges {
                let gi0 = rtp.simplices[dci].vertex[buffer.edge_vertex_indices[ei][0]];
                let gi1 = rtp.simplices[dci].vertex[buffer.edge_vertex_indices[ei][1]];
                let Some(edge_index) = gp[gi0].neigh[..gp[gi0].num_neigh]
                    .iter()
                    .position(|&neigh_id| neigh_id == gi1)
                else {
                    return Err(RTCError::NeighborNotFound);
                };
                for di in 0..N_DIMS {
                    buffer.edge_velocities[ei][di] = gp[gi0].v2[3 * edge_index + di];
                }
            }
            if ci == 0 {
                let mut vvi = 0;
                for vi in 0..buffer.num_vertices {
                    if vi == entry_intersect_first_cell.fi {
                        buffer.entry_cell_bary[vi] = 0.0;
                    } else {
                        buffer.entry_cell_bary[vi] = entry_intersect_first_cell.bary[vvi];
                        vvi += 1;
                    }
                }
                do_ray[0] = true;
                do_ray[1] = true;
                do_ray[2] = true;
            } else {
                let mut vvi = 0;
                for vi in 0..buffer.num_vertices {
                    if vi == inter_cell_keys[ci - 1].fi_entered_cell as usize {
                        buffer.entry_cell_bary[vi] = 0.0;
                    } else {
                        buffer.entry_cell_bary[vi] = exit_intersects[ci - 1].bary
                            [inter_cell_keys[ci - 1].exited_face_ids[vvi]];
                        vvi += 1;
                    }
                }
                do_ray[0] = false;
                do_ray[1] = true;
                do_ray[2] = true;
                for di in 0..N_DIMS {
                    ray_velocities[0][di] = ray_velocities[1][di];
                }
            }
            let mut vvi = 0;
            for vi in 0..buffer.num_vertices {
                if vi == exit_intersects[ci].fi {
                    buffer.exit_cell_bary[vi] = 0.0;
                } else {
                    buffer.exit_cell_bary[vi] = exit_intersects[ci].bary[vvi];
                    vvi += 1;
                }
                buffer.mid_cell_bary[vi] =
                    f64::midpoint(buffer.entry_cell_bary[vi], buffer.exit_cell_bary[vi]);
            }
            do_barycentric_interpolations_vel::<N_DIMS, N_VERT_PER_FACE>(
                buffer,
                &mut ray_velocities,
                do_ray,
            )?;
            for i in 0..NUM_RAY_INTERP_SAMPLE {
                projection_ray_velocities[i] = dir.dot(&ray_velocities[i]);
            }
            projection_vel_old = do_segment_interpolation_scalar(&projection_ray_velocities, 0.0);
            let projection_vel_second_deriv = (projection_ray_velocities[0]
                + projection_ray_velocities[1]
                - 2.0 * projection_ray_velocities[2])
                * 4.0;
            projection_vel_offset =
                -projection_vel_second_deriv * N_SEGMENTS_INV * N_SEGMENTS_INV / 6.0;
        }
        let ds =
            (gips[exit_index].x_component_ray - gips[entry_index].x_component_ray) * N_SEGMENTS_INV;
        for si in 0..NUM_SEGMENTS {
            do_segment_interpolation(gips, par, mol_data, entry_index, si, N_SEGMENTS_INV);
            if par.polarization {
                let (snu_pol, alpha) = source_fn_polarized(
                    &gips[2].magnetic_field,
                    &gips[2].cont,
                    &img.rotation_matrix,
                )?;
                let dtau = alpha * ds;
                let (mut remnant_snu, _) = calc_source_fn(dtau, par.taylor_cutoff);
                remnant_snu *= ds;
                for (stokesi, snu_poli) in snu_pol.iter().enumerate().take(img.nchan) {
                    let brightness_increment = (-ray.tau[stokesi]).exp() * remnant_snu * snu_poli;
                    ray.intensity[stokesi] += brightness_increment;
                    ray.tau[stokesi] += dtau;
                }
            } else if img.do_line {
                if img.do_interpolate_vels {
                    projection_vel_new = do_segment_interpolation_scalar(
                        &projection_ray_velocities,
                        (si as f64 + 1.0) * (N_SEGMENTS_INV),
                    );
                } else {
                    // let vel = velocity(gips[2].x[0], gips[2].x[1], gips[2].x[2]);
                    // projection_vel_ray = dir.dot(&vel);
                }
            }
            let cont_jnu = 0.0;
            let cont_alpha = 0.0;
            let (cont_jnu, cont_alpha) = source_fn_cont(cont_jnu, cont_alpha, &gips[2].cont);
            for ichan in 0..img.nchan {
                let ichanf = ichan as f64;
                let nchanf = img.nchan as f64;
                let mut jnu = cont_jnu;
                let mut alpha = cont_alpha;
                let v_this_channel = (ichanf - (nchanf - 1.0) * 0.5) * img.vel_res;
                if img.do_line {
                    for (moli, mdi) in mol_data.iter().enumerate().take(par.n_species) {
                        for linei in 0..mdi.nline {
                            if mdi.freq[linei] > img.freq - img.bandwidth * 0.5
                                && mdi.freq[linei] < img.freq + img.bandwidth * 0.5
                            {
                                let line_red_shift = if let Some(trans) = img.trans {
                                    (mdi.freq[trans] - mdi.freq[linei]) / mdi.freq[trans]
                                        * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS
                                } else {
                                    (img.freq - mdi.freq[linei]) / mdi.freq[linei]
                                        * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS
                                };
                                let delta_v = v_this_channel - img.source_velocity - line_red_shift;
                                let vfac = if img.do_interpolate_vels {
                                    calc_line_amp_erf(
                                        gips[2].mol[moli].binv,
                                        delta_v - projection_vel_offset,
                                        projection_vel_old,
                                        projection_vel_new,
                                    )
                                } else {
                                    calc_line_amp_interp(
                                        gips[2].mol[moli].binv,
                                        delta_v,
                                        projection_vel_ray,
                                    )
                                };
                                (jnu, alpha) = source_fn_line(
                                    &gips[2].mol[moli],
                                    mdi,
                                    vfac,
                                    linei,
                                    jnu,
                                    alpha,
                                );
                            }
                        }
                    }
                }
                let dtau = alpha * ds;
                let (mut remnant_snu, _) = calc_source_fn(dtau, par.taylor_cutoff);
                remnant_snu *= jnu * ds;
                let brightness_increment = (-ray.tau[ichan]).exp() * remnant_snu;
                ray.intensity[ichan] += brightness_increment;
                ray.tau[ichan] += dtau;
            }
        }
        entry_index = exit_index;
        exit_index = 1 - exit_index;
    }

    Ok(())
}

fn locate_ray_on_image(
    x: &[f64; 2],
    size: f64,
    img_centre_x_pxls: f64,
    img_centre_y_pxls: f64,
    img: &ImageInput,
) -> (bool, usize) {
    let xi = (x[0] / size + img_centre_x_pxls).floor() as usize;
    let yi = (x[1] / size + img_centre_y_pxls).floor() as usize;

    if xi == 0 || xi >= img.pxls || yi == 0 || yi >= img.pxls {
        (false, 0)
    } else {
        (true, (yi * img.pxls + xi))
    }
}

fn assign_ray_on_image(
    img: &mut ImageInput,
    x: &[f64; 2],
    size: f64,
    img_centre_x_pxls: f64,
    img_centre_y_pxls: f64,
    max_num_rays_per_pixel: usize,
) -> Option<RayData> {
    let (is_inside_image, ppi) =
        locate_ray_on_image(x, size, img_centre_x_pxls, img_centre_y_pxls, img);

    if !is_inside_image {
        return Some(RayData {
            is_inside_image: false,
            ppi: 0,
            x: x[0],
            y: x[1],
            intensity: RVector::zeros(img.nchan),
            tau: RVector::zeros(img.nchan),
        });
    }
    let pixel_data = &mut img.pixel[ppi];
    if max_num_rays_per_pixel > 0 && pixel_data.num_rays >= max_num_rays_per_pixel {
        return None;
    }

    pixel_data.num_rays += 1;

    Some(RayData {
        is_inside_image: true,
        ppi,
        x: x[0],
        y: x[1],
        intensity: RVector::zeros(img.nchan),
        tau: RVector::zeros(img.nchan),
    })
}

fn calc_triangular_barycentric_coords(vertices: &[[f64; 2]; 3], x: f64, y: f64) -> RVector {
    let mat = [
        [
            vertices[0][0] - vertices[2][0],
            vertices[1][0] - vertices[2][0],
        ],
        [
            vertices[0][1] - vertices[2][1],
            vertices[1][1] - vertices[2][1],
        ],
    ];
    let vec = [x - vertices[2][0], y - vertices[2][1]];
    let det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    let b1 = (mat[1][1] * vec[0] - mat[0][1] * vec[1]) / det;
    let b2 = (-mat[1][0] * vec[0] + mat[0][0] * vec[1]) / det;
    let b3 = 1.0 - b1 - b2;
    RVector::from_vec(vec![b1, b2, b3])
}

fn extract_grid_xs(num_points: usize, gp: &[Grid]) -> RVector {
    let mut xvals = RVector::zeros(num_points * N_DIMS);
    for iul in 0..num_points {
        for ius in 0..N_DIMS {
            xvals[iul * N_DIMS + ius] = gp[iul].x[ius];
        }
    }
    xvals
}

fn convert_cell_to_simplex(cells: &[Cell], par: &ParameterInput, gp: &[Grid]) -> Vec<Simplex> {
    let mut simplices = Vec::with_capacity(par.ncell);

    // Step 1: Initialize all simplices with geometry and vertex data
    for (icell, cell) in cells.iter().enumerate() {
        let mut simplex = Simplex {
            id: icell,
            vertex: UVector::zeros(N_DIMS + 1),
            centres: RVector::zeros(N_DIMS),
            neigh: vec![None; N_DIMS + 1],
        };

        for vi in 0..=N_DIMS {
            simplex.vertex[vi] = cell.vertex[vi];

            let gi = simplex.vertex[vi];
            for di in 0..N_DIMS {
                simplex.centres[di] += gp[gi].x[di];
            }
        }

        for di in 0..N_DIMS {
            simplex.centres[di] *= 1.0 / (N_DIMS + 1) as f64;
        }

        simplices.push(simplex);
    }

    // Step 2: Assign neighbor indices
    for (icell, cell) in cells.iter().enumerate() {
        for vi in 0..=N_DIMS {
            match cell.neigh[vi] {
                Some(neighbor_cell_index) => {
                    simplices[icell].neigh[vi] = Some(neighbor_cell_index);
                }
                None => {
                    simplices[icell].neigh[vi] = None;
                }
            }
        }
    }

    simplices
}

fn get_2d_cells(rays: &[RayData], num_active_rays: usize) -> Result<Vec<Simplex>> {
    const N_DIMS_2D: usize = 2;
    const N_FACES_2D: usize = N_DIMS_2D + 1;
    const N_FACES_2D_INV: f64 = 1.0 / (N_FACES_2D as f64);

    let mut pt_array = Vec::with_capacity(N_DIMS_2D * num_active_rays);
    for ray in rays.iter().take(num_active_rays) {
        pt_array.push(ray.x);
        pt_array.push(ray.y);
    }

    let pt_array_clone = pt_array.clone();

    let qh = QhBuilder::default()
        .delaunay(true)
        .project_delaunay(true)
        .scale_last(true)
        .triangulate(true)
        .build_managed(N_DIMS_2D, pt_array)
        .map_err(|e| anyhow!("Failed to build Qhull: {e:?}"))?;

    let mut facet_id_to_index = HashMap::new();
    for facet in qh.facets() {
        if !facet.upper_delaunay() {
            let idx = facet_id_to_index.len();
            facet_id_to_index.insert(facet.id() as usize, idx);
        }
    }

    let num_cells = facet_id_to_index.len();
    let mut simplices_2d: Vec<Simplex> = (0..num_cells)
        .map(|id| Simplex {
            id,
            vertex: UVector::zeros(N_FACES_2D),
            centres: RVector::zeros(N_DIMS_2D),
            neigh: vec![None; N_FACES_2D],
        })
        .collect();

    let mut fi = 0;
    for facet in qh.facets() {
        if !facet.upper_delaunay() {
            let neighbors = facet
                .neighbors()
                .ok_or_else(|| anyhow!("Failed to get neighbors"))?;
            for (i, neighbor) in neighbors.iter().enumerate() {
                if neighbor.upper_delaunay() {
                    simplices_2d[fi].neigh[i] = None;
                } else {
                    let &neigh_idx = facet_id_to_index
                        .get(&(neighbor.id() as usize))
                        .ok_or_else(|| {
                            anyhow!("Something went wrong with the Delaunay triangulation")
                        })?;
                    simplices_2d[fi].neigh[i] = Some(neigh_idx);
                }
            }
            let vertices = facet
                .vertices()
                .ok_or_else(|| anyhow!("Failed to get vertices"))?;
            for (i, vertex) in vertices.iter().enumerate() {
                let point_id_this = vertex
                    .point_id(&qh)
                    .map_err(|_| anyhow!("Failed to get point ID"))?;
                simplices_2d[fi].vertex[i] = point_id_this as usize;
            }
            fi += 1;
        }
    }

    for simplex_2d in &mut simplices_2d {
        for di in 0..N_DIMS_2D {
            let mut sum = 0.0;
            for vi in 0..N_FACES_2D {
                let id = simplex_2d.vertex[vi];
                sum += pt_array_clone[id * N_DIMS_2D + di];
            }
            simplex_2d.centres[di] = sum * N_FACES_2D_INV;
        }
    }
    Ok(simplices_2d)
}

fn prepare_raytrace(gp: &mut [Grid], par: &ParameterInput) -> Result<Option<RTPreparation>> {
    const NUM_FACES: usize = N_DIMS + 1;
    const N_FACES_INV: f64 = 1.0 / (NUM_FACES as f64);
    match par.ray_trace_algorithm {
        RayTraceAlgorithm::Modern => match delaunay(gp, par.ncell, true, false)? {
            DelaunayResult::Cells(mut cells) => {
                for (icell, cell) in cells.iter_mut().enumerate() {
                    for di in 0..N_DIMS {
                        let sum: f64 = (0..NUM_FACES).map(|vi| gp[cell.vertex[vi]].x[di]).sum();
                        cell.centre[di] = sum * N_FACES_INV;
                    }
                    cell.id = icell;
                }

                let vertex_coords = extract_grid_xs(par.ncell, gp);
                let simplices = convert_cell_to_simplex(&cells, par, gp);

                Ok(Some(RTPreparation {
                    simplices,
                    vertex_coords,
                }))
            }
            DelaunayResult::NoCells => Ok(None),
        },
        RayTraceAlgorithm::Legacy => Ok(None),
    }
}

/// Ray-traces an image across the 3D grid using either the Voronoi neighbor-hopping
/// (`Legacy`) or Delaunay simplex-chain (`Modern`) algorithm.
///
/// # Errors
/// Returns [`RTCError`] if dust opacity interpolation, triangulation, or cell traversal fails.
pub fn raytrace(
    img: &mut ImageInput,
    gp: &mut [Grid],
    par: &ParameterInput,
    mol_data: &[MolData],
    lam_kap: Option<&LamKap>,
) -> Result<(), RTCError> {
    const MAX_NUM_RAYS_PER_PIXEL: usize = 20;
    const NUM_INTERP_PTS: usize = 3;
    const MIN_NUM_RAYS_FOR_AVERAGE: usize = 2;

    let pixel_size = img.distance * img.img_res;
    let tot_n_img_pxls = img.pxls * img.pxls;
    let img_centre_x_pxls = img.pxls as f64 / 2.0;
    let img_centre_y_pxls = img.pxls as f64 / 2.0;

    if img.do_line {
        if let Some(trans) = img.trans {
            img.freq = mol_data[img.mol_i].freq[trans];
        }
        if img.bandwidth > 0.0 && img.vel_res > 0.0 {
            img.nchan = (img.bandwidth
                / (img.vel_res / cc::SPEED_OF_LIGHT_IN_VACUUM_CGS * img.freq))
                as usize;
        } else if img.bandwidth > 0.0 && img.nchan > 0 {
            img.vel_res =
                img.bandwidth * cc::SPEED_OF_LIGHT_IN_VACUUM_CGS / img.freq / img.nchan as f64;
        } else {
            img.bandwidth =
                img.nchan as f64 * img.vel_res / cc::SPEED_OF_LIGHT_IN_VACUUM_CGS * img.freq;
        }
    }

    let cmb_freq = if img.do_line {
        let (cmb_mol_i, cmb_line_i) = if let Some(trans) = img.trans {
            (img.mol_i, trans)
        } else {
            let mut min_freq = (img.freq - mol_data[0].freq[0]).abs();
            let mut cmb_mol_i = 0;
            let mut cmb_line_i = 0;
            for (mol_i, mol_data_i) in mol_data.iter().enumerate().take(par.n_species) {
                for line_i in 0..mol_data[mol_i].nline {
                    if mol_i == 0 && line_i == 0 {
                        continue;
                    }
                    let abs_delta_freq = (img.freq - mol_data_i.freq[line_i]).abs();
                    if abs_delta_freq < min_freq {
                        min_freq = abs_delta_freq;
                        cmb_mol_i = mol_i;
                        cmb_line_i = line_i;
                    }
                }
            }
            (cmb_mol_i, cmb_line_i)
        };
        mol_data[cmb_mol_i].freq[cmb_line_i]
    } else {
        img.freq
    };

    let local_cmb = Blackbody::new(constants::LOCAL_CMB_TEMP).b_nu(cmb_freq);
    calc_grid_cont_dust_opacity(gp, par, cmb_freq, lam_kap)?;

    for pixel in img.pixel.iter_mut().take(tot_n_img_pxls) {
        for ichan in 0..img.nchan {
            pixel.intense[ichan] = 0.0;
            pixel.tau[ichan] = 0.0;
        }
        pixel.num_rays = 0;
    }

    let mut num_pts_in_annulus = 0;
    for gpi in gp.iter().take(par.p_intensity) {
        let rsqu = gpi.x[0] * gpi.x[0] + gpi.x[1] * gpi.x[1];
        if rsqu > (4.0 / 9.0) * par.radius_squ {
            num_pts_in_annulus += 1;
        }
    }
    let num_circle_rays = if num_pts_in_annulus > 0 {
        let circle_spacing =
            (1.0 / 6.0) * par.radius * (5.0 * PI / f64::from(num_pts_in_annulus)).sqrt();
        (2.0 * PI * par.radius / circle_spacing) as usize
    } else {
        0
    };

    let mut xs = [0.0; 2];

    let mut rays = Vec::with_capacity(par.p_intensity + num_circle_rays);

    for gpi in gp.iter().take(par.p_intensity) {
        for (i, xsi) in xs.iter_mut().enumerate() {
            *xsi = (0..N_DIMS)
                .map(|d| gpi.x[d] * img.rotation_matrix[[d, i]])
                .sum();
        }
        if let Some(ray) = assign_ray_on_image(
            img,
            &xs,
            pixel_size,
            img_centre_x_pxls,
            img_centre_y_pxls,
            MAX_NUM_RAYS_PER_PIXEL,
        ) {
            rays.push(ray);
        }
    }

    let num_active_rays_internal = rays.len();
    if num_circle_rays > 0 {
        let scale = 2.0 * PI / (num_circle_rays as f64);
        for i in 0..num_circle_rays {
            let angle = i as f64 * scale;
            xs[0] = par.radius * angle.cos();
            xs[1] = par.radius * angle.sin();
            if let Some(ray) = assign_ray_on_image(
                img,
                &xs,
                pixel_size,
                img_centre_x_pxls,
                img_centre_y_pxls,
                MAX_NUM_RAYS_PER_PIXEL,
            ) {
                rays.push(ray);
            }
        }
    }

    let rtp_opt = prepare_raytrace(gp, par)?;
    let rtp_ref = rtp_opt.as_ref();

    rays.par_iter_mut()
        .take(num_active_rays_internal)
        .try_for_each(|ray| {
            // Thread-local variables
            let mut gips = Vec::with_capacity(NUM_INTERP_PTS);
            for _ in 0..NUM_INTERP_PTS {
                gips.push(GridInterp::default());
            }
            match par.ray_trace_algorithm {
                RayTraceAlgorithm::Legacy => {
                    trace_ray(ray, gp, img, par, mol_data)?;
                }
                RayTraceAlgorithm::Modern => {
                    let rtp = rtp_ref.ok_or(RTCError::EmptyGrid)?;
                    trace_ray_smooth(ray, &mut gips, gp, img, par, mol_data, rtp)?;
                }
            }
            Ok::<(), RTCError>(())
        })?;

    for ray in rays.iter_mut().skip(num_active_rays_internal) {
        for ichan in 0..img.nchan {
            ray.intensity[ichan] = 0.0;
            ray.tau[ichan] = 0.0;
        }
    }

    for ray in &mut rays {
        if ray.is_inside_image && img.pixel[ray.ppi].num_rays >= MIN_NUM_RAYS_FOR_AVERAGE {
            for ichan in 0..img.nchan {
                img.pixel[ray.ppi].intense[ichan] += ray.intensity[ichan];
                img.pixel[ray.ppi].tau[ichan] += ray.tau[ichan];
            }
        }
    }

    let mut num_pixels_for_interp = 0;
    for ppi in 0..tot_n_img_pxls {
        if img.pixel[ppi].num_rays >= MIN_NUM_RAYS_FOR_AVERAGE {
            let nrays_inv = 1.0 / (img.pixel[ppi].num_rays as f64);
            for ichan in 0..img.nchan {
                img.pixel[ppi].intense[ichan] *= nrays_inv;
                img.pixel[ppi].tau[ichan] *= nrays_inv;
            }
        } else {
            num_pixels_for_interp += 1;
        }
    }

    let mut raster_starts = RVector::zeros(2);
    let raster_dirs = RVector::from_vec(vec![0.0, 1.0]);
    let mut gis = UVector::zeros(3);
    let mut triangle = [[0.0; 2]; 3];

    if num_pixels_for_interp > 0 {
        let mut raster_cell_ids = UVector::zeros(img.pxls);
        let mut raster_pixel_is_in_cells = vec![false; img.pxls];
        let mut grid_2d_coords = RVector::zeros(2 * rays.len());
        for (ri, _) in rays.iter().enumerate() {
            grid_2d_coords[ri * 2] = rays[ri].x;
            grid_2d_coords[ri * 2 + 1] = rays[ri].y;
        }
        let simplices_2d = get_2d_cells(rays.as_slice(), rays.len())?;
        raster_starts[1] = pixel_size * (0.5 - img_centre_y_pxls);
        let rtp = RTPreparation {
            simplices: simplices_2d,
            vertex_coords: grid_2d_coords,
        };
        for xi in 0..img.pxls {
            let x = pixel_size * (0.5 + xi as f64 - img_centre_x_pxls);
            raster_starts[0] = x;
            for yi in 0..img.pxls {
                raster_pixel_is_in_cells[yi] = false;
                raster_cell_ids[yi] = 0;
            }
            let status = follow_ray_through_cells(2, &raster_starts, &raster_dirs, &rtp)?;
            let RTCResult::Success {
                entry_intersect_first_cell,
                chain_cell_ids,
                exit_intersects,
                len_chain_ptrs,
            } = status
            else {
                continue;
            };
            let mut start_yi = img.pxls; // default
            for yi in 0..img.pxls {
                let delta_y = pixel_size * yi as f64;
                if delta_y >= entry_intersect_first_cell.dist {
                    start_yi = yi;
                    break;
                }
            }
            let mut si = 0;
            for yi in start_yi..img.pxls {
                let delta_y = pixel_size * yi as f64;
                while si < len_chain_ptrs && delta_y >= exit_intersects[si].dist {
                    si += 1;
                }
                if si >= len_chain_ptrs {
                    break;
                }
                raster_cell_ids[yi] = chain_cell_ids[si];
                raster_pixel_is_in_cells[yi] = true;
            }
            for yi in 0..img.pxls {
                let ppi = yi * img.pxls + xi;
                if img.pixel[ppi].num_rays >= MIN_NUM_RAYS_FOR_AVERAGE {
                    continue;
                }
                let y = pixel_size * (0.5 + yi as f64 - img_centre_y_pxls);
                if raster_pixel_is_in_cells[yi] {
                    let dci = raster_cell_ids[yi];
                    for vi in 0..3 {
                        gis[vi] = rtp.simplices[dci].vertex[vi];
                        triangle[vi][0] = rays[gis[vi]].x;
                        triangle[vi][1] = rays[gis[vi]].y;
                    }
                    let barys = calc_triangular_barycentric_coords(&triangle, x, y);
                    for ichan in 0..img.nchan {
                        let vals_intensity: RVector =
                            gis.iter().map(|&i| rays[i].intensity[ichan]).collect();
                        img.pixel[ppi].intense[ichan] += vals_intensity.dot(&barys);
                        let vals_tau: RVector = gis.iter().map(|&i| rays[i].tau[ichan]).collect();
                        img.pixel[ppi].tau[ichan] += vals_tau.dot(&barys);
                    }
                }
            }
        }
    }

    let last_chan = if par.polarization { 0 } else { img.nchan };

    for pixel in img.pixel.iter_mut().take(tot_n_img_pxls) {
        for ichan in 0..last_chan {
            pixel.intense[ichan] += ((-pixel.tau[ichan]).exp() - 1.0) * local_cmb;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use codata as cc;
    use planetes_ext::physics::Blackbody;
    use planetes_ext::types::RVector;

    use crate::config::ParameterInput;
    use crate::engine::LamKap;
    use crate::grid::DelaunayResult;
    use crate::grid::delaunay;
    use crate::grid::{Grid, Point};

    use super::RTCResult;
    use super::{RTPreparation, RayData};
    use super::{
        calc_grid_cont_dust_opacity, calc_line_amp_erf, calc_line_amp_interp, calc_line_amp_sample,
        convert_cell_to_simplex, extract_grid_xs, follow_ray_through_cells, get_2d_cells,
        line_plane_intersect,
    };

    #[test]
    fn calc_line_amp_sample_averages_gaussian_profile() {
        let binv = 1.0 / 200.0;
        let vels = RVector::from_vec(vec![0.0, 200.0]);
        let actual = calc_line_amp_sample(&vels, 0.0, binv);
        let expected = f64::midpoint(1.0, (-1.0_f64).exp());
        assert!((actual - expected).abs() < 1e-15);
    }

    #[test]
    fn calc_line_amp_interp_evaluates_gaussian_profile() {
        let binv = 1.0 / 200.0;
        assert!((calc_line_amp_interp(binv, 100.0, 100.0) - 1.0).abs() < 1e-15);
        assert!((calc_line_amp_interp(binv, 300.0, 100.0) - (-1.0_f64).exp()).abs() < 1e-15);
        assert_eq!(calc_line_amp_interp(binv, 1e9, 0.0), 0.0);
    }

    #[test]
    fn calc_line_amp_erf_is_symmetric_in_velocity_direction() {
        let binv = 1.0 / 200.0;
        let forward = calc_line_amp_erf(binv, 0.0, 0.0, 200.0);
        let reverse = calc_line_amp_erf(binv, 0.0, 200.0, 0.0);
        let expected = 0.746_824_132_812_427_1;
        assert!((forward - expected).abs() < 1e-11);
        assert!((forward - reverse).abs() < 1e-15);

        // Tiny velocity gradient falls back smoothly to the midpoint Gaussian.
        let small = calc_line_amp_erf(binv, 200.0, 0.0, 1e-4);
        assert!((small - (-1.0_f64).exp()).abs() < 1e-6);
    }

    #[test]
    fn calc_grid_cont_dust_opacity_uses_frequency_and_finite_dtg() {
        let par = ParameterInput {
            ncell: 1,
            ..Default::default()
        };
        let mut gp = vec![Grid {
            dens: RVector::from_vec(vec![1e6]),
            t: [30.0, 20.0],
            ..Default::default()
        }];
        let lk = LamKap {
            lam: RVector::from_vec(vec![-3.0, -2.0, -1.0]),
            kap: RVector::from_vec(vec![3.0, 1.0, -1.0]),
        };
        let freq = cc::SPEED_OF_LIGHT_IN_VACUUM_CGS / 1e-2;
        calc_grid_cont_dust_opacity(&mut gp, &par, freq, Some(&lk)).unwrap();

        let expected_knu = 10.0 * cc::ATOMIC_UNIT_OF_MASS_CGS * 2.4 * 1e6 / 100.0;
        let expected_dust = Blackbody::new(20.0).b_nu(freq);
        assert!(((gp[0].cont.knu - expected_knu) / expected_knu).abs() < 1e-12);
        assert!(((gp[0].cont.dust - expected_dust) / expected_dust).abs() < 1e-15);
    }

    #[test]
    fn line_plane_intersect_picks_nearest_voronoi_face_or_keeps_current() {
        let cell = Grid {
            id: 7,
            x: vec![0.0, 0.0, 0.0],
            num_neigh: 2,
            dir: vec![
                Point {
                    x: [10.0, 0.0, 0.0],
                    xn: [1.0, 0.0, 0.0],
                },
                Point {
                    x: [2.0, 0.0, 0.0],
                    xn: [1.0, 0.0, 0.0],
                },
            ],
            neigh: vec![1, 2],
            ..Default::default()
        };

        let x = RVector::from_vec(vec![0.0, 0.0, 0.0]);
        let dx = RVector::from_vec(vec![1.0, 0.0, 0.0]);
        let (ds, next) = line_plane_intersect(&cell, &x, &dx, 100.0, 1e-9);
        assert!((ds - 1.0).abs() < 1e-15);
        assert_eq!(next, 2);

        // When no face lies within the remaining distance, stay in the current cell.
        let (ds_short, stay) = line_plane_intersect(&cell, &x, &dx, 0.5, 1e-9);
        assert!((ds_short - 0.5).abs() < 1e-15);
        assert_eq!(stay, 7);
    }

    #[test]
    fn get_2d_cells_triangulates_square_with_valid_centroids_and_neighbors() {
        let coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)];
        let rays: Vec<RayData> = coords
            .iter()
            .map(|&(x, y)| RayData {
                x,
                y,
                intensity: RVector::zeros(1),
                tau: RVector::zeros(1),
                ppi: 0,
                is_inside_image: true,
            })
            .collect();

        let simplices = get_2d_cells(&rays, rays.len()).unwrap();
        assert_eq!(simplices.len(), 4);

        for (idx, simplex) in simplices.iter().enumerate() {
            assert_eq!(simplex.id, idx);
            let mean_x = simplex.vertex.iter().map(|&v| coords[v].0).sum::<f64>() / 3.0;
            let mean_y = simplex.vertex.iter().map(|&v| coords[v].1).sum::<f64>() / 3.0;
            assert!((simplex.centres[0] - mean_x).abs() < 1e-15);
            assert!((simplex.centres[1] - mean_y).abs() < 1e-15);

            for neigh in simplex.neigh.iter().flatten() {
                assert!(simplices[*neigh].neigh.contains(&Some(idx)));
            }
        }
    }

    #[test]
    fn follow_ray_through_2d_cells_crosses_unit_square() {
        let coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)];
        let rays: Vec<RayData> = coords
            .iter()
            .map(|&(x, y)| RayData {
                x,
                y,
                intensity: RVector::zeros(1),
                tau: RVector::zeros(1),
                ppi: 0,
                is_inside_image: true,
            })
            .collect();
        let simplices = get_2d_cells(&rays, rays.len()).unwrap();
        let mut vertex_coords = RVector::zeros(2 * coords.len());
        for (i, &(x, y)) in coords.iter().enumerate() {
            vertex_coords[2 * i] = x;
            vertex_coords[2 * i + 1] = y;
        }
        let rtp = RTPreparation {
            simplices,
            vertex_coords,
        };

        let start = RVector::from_vec(vec![0.3, -1.0]);
        let dir = RVector::from_vec(vec![0.0, 1.0]);
        let RTCResult::Success {
            entry_intersect_first_cell,
            chain_cell_ids,
            exit_intersects,
            len_chain_ptrs,
        } = follow_ray_through_cells(2, &start, &dir, &rtp).unwrap()
        else {
            panic!("expected 2D ray to cross unit square");
        };

        assert_eq!(len_chain_ptrs, 3);
        assert_eq!(chain_cell_ids.len(), 3);
        assert_eq!(exit_intersects.len(), 3);
        assert!((entry_intersect_first_cell.dist - 1.0).abs() < 1e-14);
        assert!((exit_intersects[0].dist - 1.3).abs() < 1e-14);
        assert!((exit_intersects[1].dist - 1.7).abs() < 1e-14);
        assert!((exit_intersects[2].dist - 2.0).abs() < 1e-14);
    }

    #[test]
    fn follow_ray_through_3d_cells_crosses_octahedron() {
        let coords = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
        ];
        let mut gp: Vec<Grid> = coords
            .iter()
            .enumerate()
            .map(|(id, &x)| Grid {
                id: id as i32,
                x: x.to_vec(),
                ..Default::default()
            })
            .collect();
        let par = ParameterInput {
            ncell: gp.len(),
            ..Default::default()
        };
        let DelaunayResult::Cells(cells) = delaunay(&mut gp, par.ncell, true, true).unwrap() else {
            panic!("expected 3D Delaunay cells");
        };
        let rtp = RTPreparation {
            simplices: convert_cell_to_simplex(&cells, &par, &gp),
            vertex_coords: extract_grid_xs(par.ncell, &gp),
        };

        // At (x, y) = (0.2, 0.3), the octahedron |x| + |y| + |z| <= 1 spans z in [-0.5, 0.5].
        let start = RVector::from_vec(vec![0.2, 0.3, -2.0]);
        let dir = RVector::from_vec(vec![0.0, 0.0, 1.0]);
        let RTCResult::Success {
            entry_intersect_first_cell,
            chain_cell_ids,
            exit_intersects,
            len_chain_ptrs,
        } = follow_ray_through_cells(3, &start, &dir, &rtp).unwrap()
        else {
            panic!("expected 3D ray to cross octahedron");
        };

        assert_eq!(len_chain_ptrs, 2);
        assert_eq!(chain_cell_ids.len(), 2);
        assert!((entry_intersect_first_cell.dist - 1.5).abs() < 1e-14);
        assert!((exit_intersects[0].dist - 2.0).abs() < 1e-14);
        assert!((exit_intersects[1].dist - 2.5).abs() < 1e-14);
    }
}
