//! Grapheme cluster boundaries (UAX #29) as bitstreams. A prototype:
//! [`kernel`] finds the boundaries in one pass over the bytes, and
//! [`clusters`], [`lines`](mod@lines) and [`pieces`] are the first of an
//! API over what it leaves: a text cut into [`Pieces`] by a bitmap,
//! whatever cut it.
//!
//! ```no_run
//! let segmenter = zwj::Segmenter::load().expect("AVX-512");
//! let clusters = segmenter.clusters("e\u{301}🇨🇿!");
//! assert_eq!(clusters.count(), 3);
//! assert_eq!(clusters.get(1), Some("🇨🇿"));
//! assert_eq!(clusters.truncate(2), "e\u{301}🇨🇿");
//!
//! let lines = zwj::lines("one\r\ntwo\nthree");
//! assert_eq!((lines.count(), lines.get(1)), (3, Some("two\n")));
//! assert_eq!(lines.index(6), 1);
//! ```

pub mod classify;
pub mod clusters;
pub mod lines;
pub mod kernel;
pub mod pieces;
pub mod pipeline;
pub mod rules;
pub mod ucd;
pub mod utf8;

pub use clusters::{Clusters, Segmenter};
pub use lines::{Lines, lines};
pub use pieces::Pieces;
