//! Writes `src/tables.bin`, `src/words.bin`, `src/wraps.bin` and `src/filter.bin`, which the library is built with, from the files of the UCD
//! in `ucd/`.
use zwj::classify::Tables;
use zwj::ucd::{props, table_bytes};

fn main() {
    let out = table_bytes(&props());
    let t = Tables::from_bytes(&out);
    std::fs::write("src/tables.bin", &out).unwrap();
    std::fs::write("src/words.bin", zwj::ucd::word_table_bytes(&zwj::ucd::word_classes())).unwrap();
    let (wraps, told) = zwj::uax14::table_bytes(&zwj::uax14::syms());
    std::fs::write("src/wraps.bin", wraps).unwrap();
    eprint!("{told}");
    // The filter's tables are the kernel's, which is of x86_64: on another machine the file stays as it is.
    #[cfg(target_arch = "x86_64")]
    std::fs::write("src/filter.bin", zwj::kernel::Tables::from_classes(&t).filter_bytes()).unwrap();
    eprintln!("{} classes, {} distinct rows, {} of 1024 BMP blocks all Other", t.names.len(), t.rows.len(), t.bitmap.iter().map(|b| b.count_ones()).sum::<u32>());
}
