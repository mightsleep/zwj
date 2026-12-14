//! Grapheme cluster boundaries (UAX #29) as bitstreams. A prototype.
//!
//! A text is cut into [`Pieces`] by a bitmap, a bit at the byte where each piece starts, and what is asked
//! of a text in clusters or in lines is asked of the bitmap: how many there are, where the fifth starts,
//! which one a byte is in, where a cursor goes next. [`clusters`] cuts a text into its clusters, [`words`]
//! into its words, [`lines`] into its lines, [`wraps`] at the places a line may wrap and [`chars`] into its code points; [`utf16`] tells an offset in bytes from one in units
//! of UTF-16 and back; [`utf8`] says whether bytes are a text, for one that comes as bytes.
//!
//! With AVX-512 (VBMI and BITALG) and BMI2 the clusters are found by a kernel that passes the bytes 64 a
//! step; on any other machine by the rules as a table, eight bytes a step where the text lets them. The
//! answers are the same.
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
//!
//! // Where a cursor is, as an editor says it: the line, and the clusters of the line before it.
//! let (text, cursor) = ("one\ne\u{301}🇨🇿!", 15);
//! let (lines, clusters) = (zwj::lines(text), zwj::clusters(text));
//! assert_eq!((lines.index(cursor), clusters.count_in(lines.floor(cursor)..cursor)), (1, 2));
//! ```
#![warn(missing_docs, missing_debug_implementations)]

// What the tests, the examples and the binary reach for and a user of the library does not: no part of its
// API, and changed without notice.
#[doc(hidden)]
pub mod classify;
#[doc(hidden)]
pub mod filter;
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub mod kernel;
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub mod pipeline;
#[doc(hidden)]
pub mod rules;
#[doc(hidden)]
pub mod uax14;
#[doc(hidden)]
pub mod ucd;

mod chars;
mod clusters;
#[cfg(target_arch = "x86_64")]
mod kinds;
mod lines;
mod pieces;
pub mod utf8;
mod words;
mod wraps;

pub use chars::{Chars, Utf16, chars, utf16};
pub use clusters::{Clusters, Segmenter, clusters};
pub use lines::{Lines, lines};
pub use pieces::{Indices, Iter, Pieces};
pub use words::{Room, TokenRanges, Tokens, Words, words, words_in};
#[doc(hidden)]
pub use words::{words_lanes, words_portable};
pub use wraps::{Wraps, wraps};
#[doc(hidden)]
pub use wraps::{wraps_lanes, wraps_portable};

/// The version of Unicode the tables are of.
pub const UNICODE_VERSION: (u8, u8, u8) = (18, 0, 0);
