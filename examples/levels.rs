//! The kernels over the byte lanes of `hakmem` at every level this machine has, side by side: a machine
//! goes by one level only, and here the others are reached by the hidden entries that take a level.
//!
//! ```sh
//! RUSTFLAGS="-C target-cpu=x86-64-v3" cargo run --release --example levels -- corpus/*.txt
//! ```
//!
//! A level that comes out many times slower than the one below it is a kernel compiled with none of the
//! features of its level: something in it was left a call.
use hakmem::isa::Level;
use std::hint::black_box;
use std::time::Instant;

fn best(f: &mut dyn FnMut() -> usize) -> f64 {
    (0..7).map(|_| { let t = Instant::now(); black_box(f()); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min)
}

fn name(level: Level) -> String { format!("{level:?}").split('(').next().unwrap().to_owned() }

type Way<'a> = (String, Box<dyn Fn(&str) -> usize + 'a>);

fn table(title: &str, files: &[(String, String)], ways: Vec<Way>) {
    println!("\n{title}, GB/s\n");
    println!("| text | {} |", ways.iter().map(|w| w.0.clone()).collect::<Vec<_>>().join(" | "));
    println!("|---|{}", "---|".repeat(ways.len()));
    for (file, text) in files {
        let cells: Vec<String> = ways.iter().map(|(_, way)| format!("{:.2}", text.len() as f64 / best(&mut || way(black_box(text))) / 1e9)).collect();
        println!("| {file} | {} |", cells.join(" | "));
    }
}

fn main() {
    let files: Vec<(String, String)> = std::env::args().skip(1).map(|f| {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = text[..text.floor_char_boundary(1 << 20)].to_owned();
        (std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().into_owned(), text)
    }).collect();
    let levels: Vec<Level> = hakmem::isa::available().collect();
    let over = |f: fn(Level, &str) -> usize| levels.iter().map(move |&l| -> Way { (name(l), Box::new(move |t| f(l, t))) });

    let mut ways: Vec<Way> = vec![("the machine's way".into(), Box::new(|t| zwj::words(t).len()))];
    ways.extend(over(|l, t| zwj::words_lanes(l, t).len()));
    table("The words", &files, ways);

    let mut ways: Vec<Way> = vec![
        ("the machine's way".into(), Box::new(|t| zwj::wraps(t).len())),
        ("with no vectors".into(), Box::new(|t| zwj::wraps_portable(t).len())),
    ];
    ways.extend(over(|l, t| zwj::wraps_lanes(l, t).len()));
    table("The wraps", &files, ways);

    let mut ways: Vec<Way> = vec![
        ("the machine's way".into(), Box::new(|t| zwj::utf8::valid(t.as_bytes()) as usize)),
        ("std".into(), Box::new(|t| core::str::from_utf8(t.as_bytes()).is_ok() as usize)),
    ];
    ways.extend(over(|l, t| zwj::utf8::valid_lanes(l, t.as_bytes()) as usize));
    table("Whether bytes are UTF-8", &files, ways);

    let mut ways: Vec<Way> = vec![
        ("the machine's way".into(), Box::new(|t| zwj::utf8::lengths(t.as_bytes()).map_or(0, |l| l.utf16))),
        ("std".into(), Box::new(|t| core::str::from_utf8(t.as_bytes()).map_or(0, |s| s.chars().count() + s.encode_utf16().count()))),
    ];
    ways.extend(over(|l, t| zwj::utf8::lengths_lanes(l, t.as_bytes()).map_or(0, |l| l.utf16)));
    table("The lengths of a text", &files, ways);
}
