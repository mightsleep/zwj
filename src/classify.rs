//! The class of every code point, as `tables.bin` holds it: the classes by name, and a row of
//! class ids a block of 64 code points.

#[derive(Debug)]
pub struct Tables { pub block_row: Vec<u8>, pub rows: Vec<[u8; 64]>, pub bitmap: [u8; 128], pub names: Vec<String> }

/// The tables as the example `tables` wrote them from the files of the UCD, a part of the source: no file is read
/// where the library runs.
pub const BYTES: &[u8] = include_bytes!("tables.bin");

/// The classes of the word boundaries, as the example `tables` wrote them: `ucd::word_table_bytes`.
pub const WORDS: &[u8] = include_bytes!("words.bin");

/// The tables of the line breaking, as the example `tables` wrote them: `uax14::table_bytes`.
pub const WRAPS: &[u8] = include_bytes!("wraps.bin");

pub fn load() -> Tables { Tables::from_bytes(BYTES) }

impl Tables {
/// From the layout `ucd::table_bytes` writes.
pub fn from_bytes(b: &[u8]) -> Tables {
    let n = 0x110000 / 64;
    let block_row = b[..n].to_vec();
    let nr = b[n] as usize;
    let rows = (0..nr).map(|r| b[n + 1 + 64 * r..n + 1 + 64 * (r + 1)].try_into().unwrap()).collect();
    let at = n + 1 + 64 * nr;
    let bitmap = b[at..at + 128].try_into().unwrap();
    let names = String::from_utf8(b[at + 128..].to_vec()).unwrap().lines().map(str::to_string).collect();
    Tables { block_row, rows, bitmap, names }
}
}
