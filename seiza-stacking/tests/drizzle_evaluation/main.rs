//! Drizzle evaluation through the public API: every candidate and region
//! against the single call it replaces, the limits a request is held to, the
//! comparisons a host makes between results, and the geometry analysis.

mod compare;
mod fixture;
mod frames;
mod geometry;
mod limits;
mod parity;
