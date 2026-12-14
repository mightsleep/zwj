# zwj

Where one character ends and the next begins — found at the speed of
memory in every script, not only in ASCII. Named after the code point
(`U+200D`) that makes the question hard.

```rust
let clusters = zwj::clusters("e\u{301}🇨🇿!");
assert_eq!(clusters.len(), 3);
assert_eq!(clusters.get(1), Some("🇨🇿"));

let words = zwj::words("Don't pay 3.50, o\u{308}k?");
assert!(words.tokens().eq(["Don't", "pay", "3.50", "o\u{308}k"]));

let wraps = zwj::wraps("Is it $3.50? Well-known.\nYes");
assert!(wraps.iter().eq(["Is ", "it ", "$3.50? ", "Well-", "known.\n", "Yes"]));
```

**What this is.** An experiment in how fast Unicode text can be cut into
grapheme clusters (UAX #29), words (UAX #29), line-break opportunities
(UAX #14), lines, code points, and UTF-16 units — and how far the tricks
of JSON parsers and chess engines go when turned on Unicode 18.0.

It is not released, and its comments read like a lab notebook because
the repository is one. The answers, however, are taken seriously: held
against an oracle, two fuzzers, and bugs planted on purpose to watch
them get caught. Every machine gives the same answer, whether it has
AVX-512, AVX2, NEON, or nothing wider than a 64-bit word.

---

## One bitmap over the bytes

Every cut in `zwj` produces the same thing: `Pieces`, a text paired with
a bitmap that has a `1` at every byte where a piece begins.

No code point is decoded into a `char`, and no intermediate stream of
classes is written down. Once the bitmap exists, everything an editor or
parser asks of a text is asked of bits: how many pieces there are, where
the *k*-th starts, which piece a byte lies inside, where a cursor steps
next.

```rust
// Cursor position as an editor knows it: line number, and clusters before it on that line.
let (text, cursor) = ("one\ne\u{301}🇨🇿!", 15);
let (lines, clusters) = (zwj::lines(text), zwj::clusters(text));
assert_eq!((lines.index(cursor), clusters.count_in(lines.floor(cursor)..cursor)), (1, 2));
```

- **Nothing allocated for short text.** Strings up to 256 bytes keep
  their bitmap inline beside the slice.
- **No index built until asked.** Counting and iterating scan the bitmap
  directly; a `Rank9` rank/select directory is built lazily on the first
  random access that reaches past a few words.
- **No need to scan from byte zero.** Most Unicode classes forget what
  came before them. `Segmenter::clusters_in` and `zwj::words_in` walk
  backward a few bytes to the last forgetful boundary and start there,
  returning exact slices of a megabyte buffer in nanoseconds.
- **Sub-millisecond cold start.** The runtime tables are built once from
  the ~120 deduplicated UCD rows rather than unpacked across 1.1 million
  code points (`0.11 ms` for the AVX-512 kernel, `0.32 ms` for the
  portable black-magic tables).

---

## Four ways to cut a text

### Grapheme clusters (`zwj::clusters`, UAX #29)

Most chunks of 64 bytes have nothing to say to the rules: no combining
mark, no joiner, no flag, no Hangul jamo. In those chunks, every code
point is a cluster of its own, minus the LF of a CRLF.

1. **The filter.** Each code point forms a key from its lead byte (and
   the second byte for 3- and 4-byte leads). A 128-slot perfect hash
   gives each key a single byte-interval of danger. If nothing in 64
   bytes falls inside its slot's interval, the chunk is calm and its
   boundaries are just the UTF-8 lead bytes. The filter is exact for
   every script and carries no state.
2. **The blocks and closed forms (AVX-512).** When the filter trips, the
   slot names a 64-code-point block of properties; the two blocks last
   seen live in vector registers and answer all 64 lanes in one bit
   shuffle. The rules themselves collapse into closed-form bitmask
   algebra:
   - Combining marks clear their own boundary bits.
   - Indic conjuncts and ZWJ emoji chains are **carry-adders**: a bit
     injected at a linker or pictograph rides a carry across the ones of
     intervening marks and lands on the consonant or emoji beyond.
   - Regional indicators pair off by Z₂ parity.
   - Hangul syllables are decided from raw UTF-8 bytes without a table:
     L/V/T/LV/LVT map to three phases, neighbours are always three bytes
     apart, and `LV` vs `LVT` is a sum of bytes because `4096 ≡ 64 ≡ 8 (mod 28)`.
   - The final bitmap word is shifted, written, and popcounted in the
     same fused pass, so counting never reads memory twice.
3. **Without AVX-512 (AVX2 & NEON).** Forty-three of the 64 UTF-8 lead
   bytes are unconditionally calm. Stage 1 checks a 64-bit `DANGER`
   bitset in two shuffles; only dangerous blocks fall through to the
   128-slot filter. On AVX2, a const-verified Stage-1.5 fast pass clears
   common Hangul, kana, fullwidth, and Arabic ranges in a handful of
   compares before touching the 28-`vpshufb` table. On NEON, a 64-byte
   pure-ASCII shortcut runs first, and the out-of-line table check takes
   just seven `vqtbl4q_u8` instructions — fast enough that Stage-1.5 is
   strictly slower and left out.
4. **In a single 64-bit word (portable).** When the filter stops, or on
   a machine with no SIMD, the table walks 8 calm bytes at a time. A
   code point's class comes from one memory read using **Volker Annuss's
   black magic bitboards** (with a UTF-8 lead byte in place of a chess
   square), and the first blocker in an 8-byte run is isolated with
   Bitfoot's `x & -x`.

### Words (`zwj::words`, UAX #29)

Once two things are noticed, the whole UAX #29 word-break specification
reads as a single formula: `Extend`, `Format`, and `ZWJ` are invisible
everywhere except after a line break, and an apostrophe, full stop,
comma, or colon between two letters or digits is invisible too. Six
rules become one.

- **Carry-adders forward, Hyperbola Quintessence backward.** "The last
  non-ignored byte before me" is a carry across a mask of ones: a chunk
  of 64 bytes settles in a handful of additions with no loop over code
  points. To clear a mid-word sign (`'`, `.`, `:`) only when *both*
  sides match, we need the byte *before* a run of ignored marks as well
  as the byte after — found in one shot by **reverse Hyperbola
  Quintessence** (`rev(rev(between) << 1 + rev(pass))`), the same trick
  chess engines use to cast a rook ray backward down a file.
- **Bitplanes & classification.** The four most recently seen 64-entry
  rows stay cached in registers; flat 3-byte leads (ideographs, Hangul)
  need no row at all. With AVX-512 and GFNI, eight property bits per
  lane are transposed on their side by an 8×8 affine bit-matrix so a
  whole rule stays inside one 64-bit lane. On portable targets without
  SIMD, a 256-byte direct table (`TABLE256`) replaces the row shuffles.
- **Words only (`Words::tokens`).** Unpacks non-whitespace token runs
  into dense `u8` offsets per 64-byte chunk via `vpcompressb` (or a
  2 KiB `BITPOS` lookup table everywhere else).

### Line breaks (`zwj::wraps`, UAX #14)

Read from the left, UAX #14 is a state machine of 102 states and 62
code-point kinds. The secret hidden inside the table is that **50 of the
62 kinds leave a state that depends only on themselves**, forgetting
everything before them.

- **With AVX-512.** Ignored marks and repeated spaces are squeezed out
  with `vpcompressb` so every token sits directly behind its logical
  neighbour. The one long-range bit — whether a number is still open
  across commas and slashes — is a rook's ray up a file (one addition).
  Whether a line may break is a 102×62 boolean matrix factored into the
  OR of **19 rectangles** (17 is the SAT-proven minimum; 19 is what a
  greedy cover finds): three bytes of state bits, three bytes of kind
  bits, and an `AND`.
- **Everywhere else: five streams, zero SIMD.** A single scalar walk
  stalls on two serial dependency chains — next state from previous
  state, and next code point from previous UTF-8 length. Because 50 of
  62 kinds forget their past, `wraps::multi` cuts the text into **five
  pieces** at bitmap word boundaries, synchronizes each stream on the
  last forgetful kind before its cut, and steps all five side by side in
  one loop. UTF-8 length comes from a single shift of the lead byte,
  classes come from one black-magic read, and pure-ASCII runs shift into
  an aligned 8-byte loop. Those five scalar streams replaced 715 lines
  of synthesized AVX2 logic gates and beat them on every script.

### Lines, code points, UTF-16, and UTF-8

An editor rarely wants clusters alone. `zwj::lines`, `zwj::chars`,
`zwj::utf16`, and `zwj::utf8` share the same `Pieces` model and
single-pass SIMD / 64-bit SWAR scanners (through
[hakmem](https://github.com/mightsleep/hakmem)) for line breaks, UTF-8
validation, code-point counting, and byte ↔ UTF-16 offset conversion.

---

## What the clock says

A benchmark that feeds the same half-megabyte to a parser over and over
measures how well a branch predictor memorizes half a megabyte. The
table below times **16 MiB of shuffled, unseen Wikipedia text** (Unicode
18.0) per language, measured in GB/s of UTF-8 from raw bytes to a
counted bitmap.

### Grapheme clusters — unseen 16 MiB text (GB/s)

| Script | `zwj` AVX-512 (EPYC 9V74) | `zwj` AVX2 (EPYC 7763) | `zwj` NEON (Neoverse-V3) | `xutf` | `unicode-segmentation` | `icu4x` |
|---|---:|---:|---:|---:|---:|---:|
| English | **15.22** | 10.65 | 10.78 | 9.41 | 0.60 | 0.16 |
| Chinese | **14.17** | 3.88 | 2.53 | 0.92 | 0.29 | 0.18 |
| Russian | **13.43** | 8.09 | 4.06 | 0.44 | 0.17 | 0.19 |
| Japanese | **13.29** | 3.80 | 1.50 | 0.58 | 0.19 | 0.20 |
| Korean | **13.27** | 3.03 | 1.48 | 0.38 | 0.12 | 0.18 |
| Arabic | **6.49** | 2.73 | 1.43 | 0.54 | 0.19 | 0.18 |
| Hindi | **4.89** | 0.77 | 1.26 | 0.40 | 0.14 | 0.19 |
| Emoji test | 2.34 | 1.49 | 1.90 | **2.93** | 0.45 | 0.16 |

*Baseline crates (`xutf`, `unicode-segmentation`, `icu4x`) are from the
same EPYC 9V74 run. On a Zen 5 laptop (Ryzen AI 5 340, 1 MiB shuffled),
`zwj` reaches 26.2 GB/s on English and 22–24 GB/s on Chinese, Russian,
Japanese, and Korean (AVX2 filter: 26.3 GB/s English, 19.0 Russian,
15.3 Chinese). On short strings: a 29-byte Czech string takes 26 ns on
EPYC 9V74 and 28 ns on Neoverse-V3 (vs 77–79 ns in `xutf` and
165–201 ns in `unicode-segmentation`).*

### Words & line breaks — 1 MiB text (GB/s)

| Script | `words` AVX-512 (EPYC 9V74) | `words` portable (EPYC 9V74) | `words` NEON (Neoverse-V3) | `words` ICU4X / `u-seg` | `wraps` AVX-512 (Zen 5) | `wraps` 5-stream (Zen 5) | `wraps` `u-lb` / ICU4X |
|---|---:|---:|---:|---:|---:|---:|---:|
| English | **4.82** | 2.14 | 1.13 | 0.12 / 0.14 | **6.38** | 0.83 | 0.47 / 0.14 |
| Chinese | **4.00** | 2.15 | 0.96 | 0.12 / 0.15 | **4.89** | 0.78 | 0.63 / 0.17 |
| Russian | **3.97** | 2.07 | 0.78 | 0.20 / 0.18 | **4.57** | 0.85 | 0.59 / 0.20 |
| Arabic | **3.93** | 2.06 | 0.85 | 0.18 / 0.15 | **4.71** | 0.79 | 0.56 / 0.18 |
| Hindi | **3.92** | 2.22 | 0.86 | 0.22 / 0.17 | **4.16** | 0.95 | 0.74 / 0.24 |
| Japanese | **3.29** | 1.84 | 0.66 | 0.13 / 0.13 | **3.88** | 1.02 | 0.83 / 0.19 |
| Emoji test | **2.71** | 1.64 | 0.77 | 0.16 / 0.25 | **1.09** | 0.53 | 0.49 / 0.16 |

*On dense numeric / CSV / contraction text (`a'b,1.2,c:d`), reverse
Hyperbola Quintessence lifts `words` from 2.27 to **6.33 GB/s** on Zen 5
AVX-512+GFNI.*

### Where it loses

- **Emoji-heavy text.** The Unicode emoji test file is dense with
  4-byte code points, flags, and ZWJ chains; every chunk trips the
  kernel's slow path. `xutf` wins there (`2.93` vs `2.34 GB/s` on EPYC
  9V74, `2.53` vs `1.90` on Neoverse-V3).
- **Tiny pure-ASCII strings.** On 5 to 60 bytes of ASCII, `zwj::clusters`
  pays for runtime dispatch and building a `Pieces` bitmap (`7.6–11 ns`
  on Neoverse-V3, `22–24 ns` on EPYC), while `xutf` walks straight
  through in `5.6–7.3 ns`. Calling `count` alone cuts `zwj` to
  `4.7–8.1 ns`.
- **Cold start.** The very first call builds its runtime tables once
  (`0.11 ms` on AVX-512, `0.32 ms` for portable black-magic tables).

---

## Field notes

Most of what lives in this repository took an evening to invent and a
night to find out whether it actually helped. A few lessons that stayed:

- **The predictor learns the corpus.** Early numbers on a repeated
  500 KiB buffer looked twice as fast as reality (40 GB/s English,
  20 GB/s Chinese) because the branch predictor memorized every
  misprediction in the text. On unseen shuffled text, each mispredicted
  branch hung at the end of a long vector chain and cost 45–60 cycles.
  Every number written down before that night went in the bin.
- **A test is believed after it has caught a planted bug.** The suite
  runs every engine against the UCD conformance files, an independent
  oracle, and `cargo-fuzz`, and has a collection of planted bugs to
  prove the checks bite. A small Nushell audit (`check-calls.nu`) also
  disassembles a plain build to verify that LLVM has not quietly
  outlined a target-feature intrinsic into a function call — a silent
  20× slowdown when it happens.
- **Five scalar streams beat 255 logic gates.** The first non-AVX-512
  attempt at `wraps` bit-sliced the 6-bit kinds into 64-bit chess
  bitboards and ran 255 ABC-minimized Boolean gates over them. It took
  715 lines of code, an external gate synthesizer, and regressed 2× when
  compiled for Zen 4/5. Splitting the text into five overlapping scalar
  streams that synchronize on forgetful kinds beat it on every script
  and runs anywhere a `u64` exists.
- **Hardware disagrees with intuition.** Adding a const-verified
  Stage-1.5 range check before the table filter doubled AVX2 throughput
  on Chinese, Japanese, Korean, and Arabic (dodging 28 `vpshufb`
  instructions). Putting the exact same pass in front of NEON *slowed
  Neoverse-V3 down*: seven `vqtbl4q_u8` instructions outrun forty vector
  compares. The code keeps Stage-1.5 on AVX2 and drops it on NEON.
- **Dead ends that looked lovely on paper.** Factoring the UAX #14 break
  matrix with `XOR` over GF(2) instead of `OR` had rank 27–28 (worse
  than 19 rectangles). Replacing the 19 rectangles with a single integer
  comparison matched 98.8 % of cells, yet the 0.65 % exception rate
  added enough mispredicted branches to lose 2–8 %. And adding a
  pure-ASCII fast path inside the AVX-512 grapheme kernel slowed
  Japanese, Korean, and Russian by 4–8 % from register pressure alone.

---

## Running and verifying

```sh
nix develop                                   # toolchain, nextest, cargo-fuzz, aarch64 cross + qemu
./fetch-ucd.sh                                # Unicode 18.0 UCD files into ucd/
./fetch-corpus.sh                             # 9 Wikipedias + Unicode emoji test into corpus/
cargo nextest run                             # full test suite against UCD and oracles
nu check-calls.nu                             # audit disassembly: zero stray calls in SIMD kernels

# Benchmarks (all examples accept corpus/*.txt)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench  -- corpus/*.txt
RUSTFLAGS="-C target-cpu=native" cargo run --release --example words  -- corpus/*.txt
RUSTFLAGS="-C target-cpu=native" cargo run --release --example wraps  -- corpus/*.txt
RUSTFLAGS="-C target-cpu=native" cargo run --release --example levels -- corpus/*.txt

# Cross-architecture tests and fuzzing
cargo nextest run --target aarch64-unknown-linux-gnu
cargo fuzz run clusters
```

---

## What is missing

- A release: `zwj` currently depends on an unreleased
  [hakmem](https://github.com/mightsleep/hakmem) (`0.4`).
- Streaming state across arbitrary caller-supplied chunks or rope leaves.
- Full NEON and AVX2 cluster kernels beyond the filter (today non-AVX-512
  machines pair the SIMD filter with the 64-bit black-magic table).
- Sentence breaks (UAX #29) and reverse token iteration.
