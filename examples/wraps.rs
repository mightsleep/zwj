//! How fast the places where a line may wrap are found, in gigabytes a second, beside two that find them
//! by the same rules: `unicode-linebreak` and ICU4X without its dictionaries. The first megabyte of each
//! file. And how many places each finds: the others are of an older Unicode, and count the end of the
//! text, which is no piece's start here.
//!
//! ```text
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example wraps -- corpus/*.txt
//! ```
use std::hint::black_box;
use std::time::Instant;

use icu_segmenter::LineSegmenter;

fn best(f: &mut dyn FnMut() -> usize) -> (f64, usize) {
    let mut n = 0;
    let t = (0..7).map(|_| { let t = Instant::now(); n = black_box(f()); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min);
    (t, n)
}

fn main() {
    let rules = LineSegmenter::new_for_non_complex_scripts(Default::default());
    println!("| text | zwj | zwj, the way every machine goes | unicode-linebreak | ICU4X rules | places: zwj | unicode-linebreak | ICU4X rules |\n|---|---|---|---|---|---|---|---|");
    for f in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(1 << 20)];
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().into_owned();
        let ways: [&mut dyn FnMut() -> usize; 4] = [
            &mut || zwj::wraps(black_box(text)).len(),
            // The same as the first where the machine has no shorter way: every machine but one with AVX-512.
            &mut || zwj::wraps_portable(black_box(text)).len(),
            &mut || unicode_linebreak::linebreaks(black_box(text)).count(),
            // Its first is the start of the text.
            &mut || rules.segment_str(black_box(text)).count() - 1,
        ];
        let got: Vec<(f64, usize)> = ways.into_iter().map(best).collect();
        let speed: Vec<String> = got.iter().map(|g| format!("{:.2}", text.len() as f64 / g.0 / 1e9)).collect();
        println!("| {name} | {} | {} | {} | {} |", speed.join(" | "), got[0].1, got[2].1, got[3].1);
    }
}
