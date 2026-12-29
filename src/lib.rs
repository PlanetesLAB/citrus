#![doc(
    html_logo_url = "https://raw.githubusercontent.com/PlanetesLAB/release-workflows/refs/heads/main/rustdoc-logo.jpg"
)]
//! Excitation and radiative transfer library for 3D unstructured meshes.
//!
//! `citrus` predicts molecular/atomic spectral line and dust continuum
//! radiation from astronomical sources using 3D unstructured Delaunay/Voronoi
//! grids and accelerated Lambda iteration.
//!
//! For a detailed theoretical description, see the [book](https://books.planeteslab.org/citrus/).

#![allow(clippy::doc_markdown)]
#![allow(clippy::struct_excessive_bools)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]

pub mod collparts;
pub mod config;
pub mod constants;
pub mod engine;
pub mod grid;
pub mod io;
pub mod lines;
pub mod models;
pub mod pops;
pub mod raytrace;
pub mod solver;
pub mod source;
pub mod tree;
pub mod utils;
