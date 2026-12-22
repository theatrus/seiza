//! Star detection, PSF fitting, and sensor tilt analysis.
//!
//! Two measurement detector families, extracted from PSF Guard where they
//! graded tens of thousands of real frames:
//!
//! - [`hocus_focus_star_detection`] — a port of the HocusFocus plugin for
//!   N.I.N.A. by George Hilios: à trous wavelet structure removal, kappa-sigma
//!   noise thresholds, hot-pixel filtering, and multi-criteria validation,
//!   with optional Gaussian/Moffat PSF fitting per star.
//! - [`nina_star_detection`] — a port of N.I.N.A.'s built-in detector and
//!   the Accord.NET filters it runs ([`accord_imaging`]), kept because its
//!   star counts and HFR values are comparable with what N.I.N.A. itself
//!   recorded into an imaging catalog. It measures stars as N.I.N.A. 3.1,
//!   3.2 or 3.3 does.
//!
//! These are *measurement* detectors: they exist to produce trustworthy star
//! counts, HFR, FWHM, and eccentricity for quality grading. The fast
//! threshold detector in the `seiza` crate serves registration and solving,
//! where speed matters and photometric fidelity does not; the two are
//! different tools, not rivals.
//!
//! [`peak_star_detection`] serves a different input: a star-only image, such
//! as StarXTerminator's stars image, where a crowded cluster's halos touch.
//! It takes each star as a local peak, so crowded stars stay apart and a
//! saturated core counts once, and reports where each star is and how much
//! light it holds.
//!
//! [`tilt`] turns per-star PSF measurements into parallelogram and triangle
//! sensor-tilt diagrams plus field-curvature numbers.
//!
//! A porting note that is also a warranty: the detector reductions are
//! order-sensitive, and their numeric behavior decides star counts. The code
//! here moved verbatim from its previous home and is validated against real
//! frames, not only unit fixtures — treat any "cleanup" that reorders a
//! reduction as a behavior change and prove otherwise on a corpus.
//!
//! # Threads
//!
//! The detectors split large images across the Rayon pool of the calling
//! thread, or the global pool when that thread belongs to none. To hold them
//! to a number of cores, call them inside a pool that size with
//! `pool.install(..)`. The crate starts no threads of its own.

pub mod accord_imaging;
pub mod debug;
pub mod hocus_focus_star_detection;
mod hocus_focus_v4;
pub mod nina_star_detection;
pub mod peak_star_detection;
pub mod psf_field;
pub mod psf_fitting;
pub mod star_contours;
pub mod tilt;

pub use hocus_focus_star_detection::{
    DefocusOptions, HocusFocusDetectionResult, HocusFocusParams, MeasurementOptions,
    TelescopeClass, classify_pixel_scale, detect_stars_hocus_focus,
    detect_stars_hocus_focus_adaptive, pixel_scale_arcsec, recommend_detection_binning,
};
pub use peak_star_detection::{PeakStar, find_peak_stars, fold_core_fragments};
pub use psf_field::{
    CatalogueStar, FittedStar, PsfChannelFit, PsfField, PsfFieldError, PsfFieldOptions,
    PsfFieldWarning, PsfShape, PsfStamp, PsfStar, PsfStarRole, SparseFieldPolicy, StarFit,
    StarFitError, StarFitOptions, StarPositions,
};
pub use psf_fitting::{PSFModel, PSFType};
pub use tilt::{
    CellStats, Corner, CornerHfr, FRAME_MINIMUM_STARS_PER_REGION, FocalPlaneFit, FrameSpread,
    FrameTilt, MultiFrameCell, MultiFrameTilt, MultiFrameTiltError, MultiFrameTiltOptions,
    MultiFrameTriangleTilt, TRIANGLE_INNER_RADIUS_FRACTION, TRIANGLE_MINIMUM_STARS_PER_REGION,
    TRIANGLE_OUTER_RADIUS_FRACTION, TiltFrame, TiltStar, TiltSummary, TriangleCenterStats,
    TriangleSectorStats, TriangleTiltError, TriangleTiltSummary, analyze_cells, analyze_frames,
    analyze_triangle, tilt_summary,
};
