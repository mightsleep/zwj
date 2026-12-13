//! What a chunk of sixty-four bytes costs the words kernel, in cycles and instructions from the core's own
//! counters, and in nanoseconds where the counters are not to be had (a Mac in a virtual machine). The
//! first megabyte of each file; the two ways taken turn about, so that what disturbs one disturbs the
//! other; the least and the middle of the rounds.
//!
//! A line a text and way, with the name in `LABEL` first: built twice against two states of what is under
//! it and run turn about, the lines say what the change between them is worth on the machine.
//!
//! ```text
//! RUSTFLAGS="-C target-cpu=native" LABEL=now cargo run --release --example cycles -- corpus/*.txt
//! ```
use std::hint::black_box;
use std::time::Instant;

/// The cycles and the instructions of this thread in user mode, where the kernel gives them.
struct Counters(Option<[std::fs::File; 2]>);

impl Counters {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn open() -> Self {
        use std::os::fd::FromRawFd;
        let one = |what: u64| {
            // perf_event_attr at its first size: the hardware kind, which counter, user mode only.
            let attr: [u64; 8] = [64 << 32, what, 0, 0, 0, 1 << 5 | 1 << 6, 0, 0];
            let fd: i64;
            // SAFETY: perf_event_open with the attributes above, this thread, any CPU, no group, no flags.
            unsafe {
                #[cfg(target_arch = "aarch64")]
                core::arch::asm!("svc 0", in("x8") 241u64, inlateout("x0") attr.as_ptr() as i64 => fd,
                    in("x1") 0u64, in("x2") -1i64, in("x3") -1i64, in("x4") 0u64);
                #[cfg(target_arch = "x86_64")]
                core::arch::asm!("syscall", inlateout("rax") 298i64 => fd, in("rdi") attr.as_ptr(), in("rsi") 0u64,
                    in("rdx") -1i64, in("r10") -1i64, in("r8") 0u64, out("rcx") _, out("r11") _);
            }
            // SAFETY: a descriptor the kernel just gave, and nobody else has.
            (fd >= 0).then(|| unsafe { std::fs::File::from_raw_fd(fd as i32) })
        };
        Self(one(0).zip(one(1)).map(|(c, i)| [c, i]))
    }

    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    fn open() -> Self {
        Self(None)
    }

    fn read(&mut self) -> [u64; 2] {
        use std::io::Read;
        let Some(files) = &mut self.0 else { return [0; 2] };
        let mut out = [0; 2];
        for (f, o) in files.iter_mut().zip(&mut out) {
            let mut b = [0; 8];
            f.read_exact(&mut b).unwrap();
            *o = u64::from_ne_bytes(b);
        }
        out
    }
}

fn main() {
    const ROUNDS: usize = 61;
    let label = std::env::var("LABEL").unwrap_or_default();
    let mut counters = Counters::open();
    if counters.0.is_none() {
        eprintln!("no counters here: nanoseconds only");
    }
    for f in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&f).unwrap();
        let text = &text[..text.floor_char_boundary(1 << 20)];
        let name = std::path::Path::new(&f).file_stem().unwrap().to_string_lossy().into_owned();
        let chunks = text.len().div_ceil(64) as f64;
        let ways: [(&str, fn(&str) -> usize); 8] = [
            ("1 loads", |t| zwj::words_cut::<1>(t) as usize),
            ("2 classes of ASCII and whole leads", |t| zwj::words_cut::<2>(t) as usize),
            ("3 classes of the rest", |t| zwj::words_cut::<3>(t) as usize),
            ("4 eight masks", |t| zwj::words_cut::<4>(t) as usize),
            ("5 lines and what is passed over", |t| zwj::words_cut::<5>(t) as usize),
            ("6 the one before and the glue", |t| zwj::words_cut::<6>(t) as usize),
            ("7 the signs between", |t| zwj::words_cut::<7>(t) as usize),
            ("8 whole", |t| zwj::words_portable(t).len()),
        ];
        let mut seen = [const { Vec::new() }; 8];
        for _ in 0..ROUNDS {
            for (k, (_, way)) in ways.iter().enumerate() {
                let (c, t) = (counters.read(), Instant::now());
                black_box(way(black_box(text)));
                let (ns, d) = (t.elapsed().as_nanos() as f64, counters.read());
                seen[k].push([(d[0] - c[0]) as f64 / chunks, (d[1] - c[1]) as f64 / chunks, ns / chunks]);
            }
        }
        for ((way, _), seen) in ways.iter().zip(&mut seen) {
            let mut col = |i: usize| {
                seen.sort_by(|a, b| a[i].total_cmp(&b[i]));
                (seen[0][i], seen[ROUNDS / 2][i])
            };
            let (cycles, instructions, ns) = (col(0), col(1), col(2));
            // label, text, way, cycles a chunk (least, middle), instructions a chunk, nanoseconds a chunk (least, middle)
            println!("{label},{name},{way},{:.1},{:.1},{:.1},{:.2},{:.2}", cycles.0, cycles.1, instructions.0, ns.0, ns.1);
        }
    }
}
