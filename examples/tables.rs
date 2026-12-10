//! Writes `src/tables.bin`, which the library is built with, from the files of the UCD in `ucd/`.
use zwj::classify::Tables;
use zwj::ucd::{props, table_bytes};

fn main() {
    let out = table_bytes(&props());
    let t = Tables::from_bytes(&out);
    std::fs::write("src/tables.bin", &out).unwrap();
    eprintln!("{} classes, {} distinct rows, {} of 1024 BMP blocks all Other", t.names.len(), t.rows.len(), t.bitmap.iter().map(|b| b.count_ones()).sum::<u32>());
}
