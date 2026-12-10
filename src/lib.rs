//! Grapheme cluster boundaries (UAX #29) as bitstreams. A prototype:
//! the kernel finds the boundaries in one pass over the bytes, and
//! [`clusters`](mod@clusters), [`lines`](mod@lines) and [`pieces`] are the first of an
//! API over what it leaves: a text cut into [`Pieces`] by a bitmap,
//! whatever cut it.
//!
//! ```
//! let clusters = zwj::clusters("e\u{301}🇨🇿!");
//! assert_eq!(clusters.len(), 3);
//! assert_eq!(clusters.get(1), Some("🇨🇿"));
//! assert_eq!(clusters.prefix(2), "e\u{301}🇨🇿");
//! assert_eq!(clusters.iter().next_back(), Some("!"));
//!
//! let lines = zwj::lines("one\r\ntwo\nthree");
//! assert_eq!((lines.len(), lines.get(1)), (3, Some("two\n")));
//! assert_eq!(lines.index(6), 1);
//! ```

pub mod classify;
pub mod clusters;
pub mod lines;
#[cfg(target_arch = "x86_64")]
pub mod kernel;
pub mod pieces;
#[cfg(target_arch = "x86_64")]
pub mod pipeline;
pub mod rules;
pub mod ucd;
pub mod utf8;

pub use clusters::{Clusters, Segmenter, clusters};
pub use lines::{Lines, lines};
pub use pieces::{Iter, Pieces};
