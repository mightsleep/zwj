//! How fast the words of a text are found, in gigabytes a second, beside two that find the same words:
//! `unicode-segmentation` and `bstr`. The first megabyte of each file; the count of words each finds is
//! printed too, which differs where a crate is of another version of Unicode.
//!
//! ```text
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example words -- corpus/*.txt
//! ```
use std::hint::black_box;
use std::time::Instant;

use bstr::ByteSlice;
use unicode_segmentation::UnicodeSegmentation;

fn best(f: &mut dyn FnMut() -> usize) -> (f64, usize) {
    let mut n = 0;
    let t = (0..7).map(|_| { let t = Instant::now(); n = black_box(f()); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min);
    (t, n)
}

fn main() {
    println!("| text | zwj | unicode-segmentation | bstr | words: zwj | unicode-segmentation | bstr |\n|---|---|---|---|---|---|---|");
    for f in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(1 << 20)];
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().into_owned();
        let ways: [&mut dyn FnMut() -> usize; 3] = [
            &mut || zwj::words(black_box(text)).len(),
            &mut || black_box(text).split_word_bounds().count(),
            &mut || black_box(text).as_bytes().words_with_breaks().count(),
        ];
        let got: Vec<(f64, usize)> = ways.into_iter().map(|w| best(w)).collect();
        let speed: Vec<String> = got.iter().map(|g| format!("{:.2}", text.len() as f64 / g.0 / 1e9)).collect();
        let count: Vec<String> = got.iter().map(|g| g.1.to_string()).collect();
        println!("| {name} | {} | {} |", speed.join(" | "), count.join(" | "));
    }
}
