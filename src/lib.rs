//! Grapheme cluster boundaries (UAX #29) as bitstreams. A prototype: the
//! modules are the passes as they were measured, and [`clusters`] is the
//! first of an API over what they leave.
//!
//! ```no_run
//! let segmenter = zwj::Segmenter::load().expect("AVX-512");
//! let clusters = segmenter.clusters("e\u{301}🇨🇿!");
//! assert_eq!(clusters.count(), 3);
//! assert_eq!(clusters.get(1), Some("🇨🇿"));
//! assert_eq!(clusters.truncate(2), "e\u{301}🇨🇿");
//! ```

pub mod classify;
pub mod clusters;
pub mod deposit;
pub mod masks;
pub mod pipeline;
pub mod rules;
pub mod scout;
pub mod ucd;

pub use clusters::{Clusters, Segmenter};
