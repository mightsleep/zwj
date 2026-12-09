//! Grapheme cluster boundaries (UAX #29) as bitstreams. A prototype: the
//! modules are the passes as they were measured, not an API.

pub mod classify;
pub mod deposit;
pub mod masks;
pub mod pipeline;
pub mod rules;
pub mod scout;
pub mod ucd;
