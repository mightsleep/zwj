//! A few seconds of measuring, for a change to be held against: what the three ways of this machine pass of
//! every text given, what the kernel's filter passes of it alone, and what the filter says of it; then a few
//! short strings.
//!
//! ```sh
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example micro -- corpus/*.txt
//! ```
//!
//! A text is its lines in a new order, a MiB of it: what no predictor knows by heart and a cache holds. The
//! filter's columns are of chunks of 64 bytes: those it lets through, those with a lead of four bytes or a
//! ZWJ, which the kernel takes the long way whatever else they have, and of the chunks it stops how many
//! code points it stops in one and how many have two at most.
use std::hint::black_box;
use std::time::Instant;
use unicode_segmentation::UnicodeSegmentation;
use zwj::Segmenter;

/// The lines of a text, the long ones cut, in a new order for every copy, to a MiB.
fn new_text(text: &str) -> String {
    let mut pieces = Vec::new();
    for line in text.split_inclusive('\n') {
        let mut rest = line;
        while rest.len() > 400 {
            let (a, b) = rest.split_at(rest.ceil_char_boundary(200));
            pieces.push(a);
            rest = b;
        }
        pieces.push(rest);
    }
    let (mut out, mut seed) = (String::with_capacity((1 << 20) + text.len()), 0x9E37_79B9_7F4A_7C15u64);
    while out.len() < 1 << 20 {
        for i in (1..pieces.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            pieces.swap(i, seed as usize % (i + 1));
        }
        pieces.iter().for_each(|p| out.push_str(p));
    }
    out
}

/// The least seconds of nine runs of `reps` calls, a call.
fn best(reps: usize, f: &mut dyn FnMut() -> usize) -> f64 {
    (0..9)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                black_box(f());
            }
            t.elapsed().as_secs_f64() / reps as f64
        })
        .fold(f64::MAX, f64::min)
}

fn main() {
    let mut own = vec![("zwj", Segmenter::new())];
    if own[0].1.kernel() {
        own.push(("filter and table", Segmenter::new().portable().filtered()));
    }
    own.push(("table", Segmenter::new().portable()));
    #[cfg(target_arch = "x86_64")]
    let tables = own[0].1.kernel().then(|| zwj::kernel::Tables::from_classes(&zwj::classify::load()));
    eprintln!("the kernel runs here: {}", own[0].1.kernel());

    let names: Vec<&str> = own.iter().map(|w| w.0).collect();
    println!(
        "GB/s, and what the filter says of chunks of 64 bytes:\n\n| text | {} | filter alone | let through | four bytes or ZWJ | stops a stopped chunk | two at most |\n|---|{}",
        names.join(" | "),
        "---|".repeat(names.len() + 5)
    );
    for f in std::env::args().skip(1) {
        let name = std::path::Path::new(&f).file_stem().map_or_else(|| f.clone(), |s| s.to_string_lossy().into_owned());
        let text = new_text(&std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{f}: {e}")));
        let want = text.graphemes(true).count();
        let mut cells = Vec::new();
        for (way, s) in &own {
            assert_eq!(s.clusters(&text).len(), want, "{name}, {way}");
            cells.push(format!("{:.2}", text.len() as f64 / best(4, &mut || s.clusters(black_box(&text)).len()) / 1e9));
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = &tables {
            let bytes = text.as_bytes();
            let mut stops = vec![0u64; bytes.len().div_ceil(64)];
            // SAFETY: the kernel runs here, so the machine has what its filter is compiled for.
            let seconds = best(4, &mut || {
                unsafe { zwj::kernel::stops(t, black_box(bytes), &mut stops) };
                stops.len()
            });
            let emoji = bytes
                .chunks(64)
                .enumerate()
                .filter(|(c, chunk)| {
                    chunk.iter().any(|&b| b >= 0xF0) || (64 * c..64 * c + chunk.len()).any(|i| bytes[i..].starts_with(&[0xE2, 0x80, 0x8D]))
                })
                .count();
            let stopped: Vec<u32> = stops.iter().filter(|&&m| m != 0).map(|m| m.count_ones()).collect();
            let of = |n: usize, all: usize| format!("{:.1} %", 100.0 * n as f64 / all.max(1) as f64);
            cells.push(format!("{:.2}", bytes.len() as f64 / seconds / 1e9));
            cells.push(of(stops.len() - stopped.len(), stops.len()));
            cells.push(of(emoji, stops.len()));
            cells.push(format!("{:.1}", stopped.iter().sum::<u32>() as f64 / stopped.len().max(1) as f64));
            cells.push(of(stopped.iter().filter(|&&n| n <= 2).count(), stopped.len()));
        }
        println!("| {name} | {} |", cells.join(" | "));
    }

    // Short strings, where what a call costs before its first byte is most of it.
    let short = [
        ("ASCII", "hello".to_string()),
        ("ASCII", "the quick brown fox jumps over the lazy dog, and then again.".to_string()),
        ("Czech", "Příliš žluťoučký kůň".to_string()),
        ("Korean", "한국어 텍스트 짧은".to_string()),
        ("Czech", "Příliš žluťoučký kůň úpěl ďábelské ódy. ".repeat(5)),
        ("Hindi", "यह एक छोटा हिंदी वाक्य है जो परीक्षण के लिए है".to_string()),
        ("emoji with ZWJ", "👩🏽\u{200d}🚀 ok 👍🏽".to_string()),
        ("emoji with ZWJ", "👩🏽\u{200d}🚀 ok 👍🏽 fine, and 🇨🇿 too".to_string()),
        ("a flag and a mark in English", "e\u{301}🇨🇿! and a long tail of plain words that goes on for some while yet.".to_string()),
        ("a mark late in English", "a long head of plain words that goes on for some while, and then a cafe\u{301}.".to_string()),
        ("a mark late in Czech", "Příliš žluťoučký kůň úpěl ďábelské ódy, a pak ještě jednou: cafe\u{301}.".to_string()),
        ("a mark late in Japanese", "これは日本語の短い文で、最後に濁点がひとつだけあります: か\u{3099}。".to_string()),
    ];
    println!("\nns a call, short strings:\n\n| string | a count alone | {} |\n|---|---|{}", names.join(" | "), "---|".repeat(names.len()));
    for (name, text) in &short {
        let text = text.as_str();
        let want = text.graphemes(true).count();
        let mut cells = vec![format!("{:.1}", 1e9 * best(200_000, &mut || own[0].1.count(black_box(text))))];
        for (way, s) in &own {
            assert_eq!(s.clusters(text).len(), want, "{name}, {way}");
            cells.push(format!("{:.1}", 1e9 * best(200_000, &mut || s.clusters(black_box(text)).len())));
        }
        println!("| {name}, {} bytes | {} |", text.len(), cells.join(" | "));
    }
}
