# Friction

What hakmem did not hand over while this was written on it. A note goes
here instead of a workaround growing in this crate; what gets a second
user goes into hakmem.

## deposit

The pass is one line on a token, `cpu.pdep(window, starts)`, and costs
what the raw `_pdep_u64` did (0.8 to 1.7 ns a chunk, native or not).

- **No window on a bit stream.** `Words` reads one bit, ranks and
  selects; nothing reads the 64 bits at bit position `p` of a `[u64]`.
  Every bit reader wants it, with a decision about the word past the end.
  Here it is `deposit::window`, which reads one word too far.
- **No token for the features a function already has.** `segmented` is
  a `#[target_feature]` function, so the instructions are there, but
  the only ways to a token are `detect()` (a runtime check of what the
  attribute states) and `new_unchecked()`. Once every pass takes a
  token the attribute goes away and so does the question; until then
  the two worlds meet in an `expect`.
- **Levels are hakmem's, kernels have their own needs.** The first two
  passes want VBMI2 (`vpcompressb`) and BITALG (`vpshufbitqmb`). `X86V4`
  is v4 with VBMI and GFNI and promises neither, and a crate outside
  hakmem cannot add a level or ask for a feature by name. Ice Lake and
  Zen 4 have both, so the level could simply grow; the general question
  is what a kernel does when it needs one instruction more than a level.

## rules

The formula is written on three scans over a stream of words (`scan.rs`):
`delay`, `add` with a carry in and out, and two things an addition does
to runs, `scan_thru` and `runs_from`. They are generic over `Word` and
tested on `u8` words. The reference pass went from 18 to 16 ns a word
for it, the fast pass stayed where it was (1.6 to 4.8 ns).

- **No addition that hands its carry on.** `Word` has `wrapping_add`.
  A stream needs the carry out and the carry in, and `Word` cannot ask
  for the flag, so `scan::add` rebuilds it from the operands and the
  sum, as `find_escaped` does inside hakmem.
- **No convention for a carried scan.** `prefix_xor_carry` and
  `find_escaped` each take a `bool` and return a pair; nothing says
  what a stream operation looks like, so a third one invents a third
  shape. Here it is `&mut bool`, which reads well in a formula of ten
  delayed streams and is not obviously right.
- **No delay.** A stream read one position later is `shl(1)` and the
  last bit of the word before. The formula does it ten times.
- **Runs by addition are missing, runs by doubling are there.**
  `fill_up(propagate, 1)` is `runs_from` and most of `scan_thru` in
  six rounds of three operations and with no way across a word; the
  carry chain does it in one addition.
- **`find_escaped` is a special case.** The second of each pair in a
  run (regional indicators, GB12 and GB13) and the character after an
  odd run of backslashes are one scan: `rules::tests` checks that
  `delay(first of pair) & !run` is `find_escaped`. hakmem could have
  the general one and derive simdjson's from it.
- **A formula on `Word` does not read.** `a.and(b.not()).or(c)` is
  fine for a primitive and poor for twelve rules, so the rules stay on
  `u64` and only the scans are generic. Operators on `Word` would let
  the rules be generic too, which the test on `u8` words shows is
  worth something.

The kernel got smaller on the way: the stream "an odd run of regional
indicators ends here" was computed, delayed and carried only to be
intersected with the indicators again, which is the second of a pair
and needs neither the delay nor its carry.

## masks

The pass is generic over the token now, `I::U8x64`, and has no
intrinsic in it; it runs on every level, and the test runs it on each.
Written on lanes it also changed shape. The table of pairs was read as
`P[prev][cur]`, a byte picked by two classes and a bit picked out of it
by `vpshufbitqmb`, eight instructions. But the pairwise rules are six
rectangles, a set of classes before and a set after, so a class gets
two bytes and two classes join where the bytes meet: two lookups, a
delay of one lane and an AND. The seven scan classes are a third
lookup, a byte of memberships. BITALG is not needed by the pass.

- **`shuffle` pays for PSHUFB's contract.** A lane with its top bit
  set becomes zero, which on 64 lanes is a `vpmovb2m` and a masked
  `vpermb`. Three lookups a word made the pass 10 to 15 % slower than
  the intrinsics (1.8 against 1.6 ns on Arabic, 2.8 against 2.5 on
  Hindi) and the whole kernel 4 %. With a plain `vpermb` in a scratch
  copy of hakmem the lanes cost nothing. The class ids are below 64 and
  the caller knows it; there is no lookup that takes his word for it.
- **Bit planes of a register come one at a time.** A byte of seven
  memberships wants seven masks. `v.and(bit).cmp_eq(bit).to_bitmask()`
  costs nothing that shows on AVX-512, but it is three calls to say
  "bit 3 of every lane", and on a level without mask registers it is
  three instructions.
- **A compare returns lanes, and the pass wants bits.** Every compare
  here is followed by `to_bitmask`. On AVX-512 the round trip through a
  register does not show in the timing; the code says it twice.
- **`load` takes exactly 64 bytes.** The last word of a text is short.
  The buffers here are padded and the result is masked, which works and
  is the caller's arithmetic every time.
- **The delay again.** `left_before.concat_shift(left, 63)` is `delay`
  of `scan`, a lane wide instead of a bit, with a register as its
  carry. One name would do for both.

## classify

Not ported. The first pass is 190 lines of intrinsics and stays that
way, because what it makes is bytes in memory, and lanes cannot make
bytes: a register of lanes is read with `lane(i)` or turned into a
bitmask, and nothing stores it. The other three passes end in a word
of bits, which is why they went through.

What the pass uses, 116 calls of 26 intrinsics, against what `Lanes`
has:

| the pass does | calls | on lanes |
|---|---|---|
| load, splat, and, or, sub | 55 | there |
| compare to a bitmask, plain or under a mask | 22 | `cmp_*` then `to_bitmask`, and an AND |
| lookup in one register, `vpermb` | 5 | `shuffle`, with PSHUFB's contract |
| shifts of 16-bit lanes and `vpternlog` to merge fields | 7 | `shl`, `shr`, `ternary` |
| lookup in two registers, `vpermi2b` | 8 | missing |
| select under a bitmask, `vmovdqu8 {k}` | 12 | `blend` takes lanes; no bitmask to lanes |
| store, store under a mask | 3 | missing |
| compress under a mask, `vpcompressb` | 1 | missing, and VBMI2 is outside `X86V4` |
| a bit of a table picked by data, `vpshufbitqmb` | 1 | missing |

- **Lanes have no way out but bits.** No store, so no kernel whose
  result is bytes. Classes, a decoded column, a compacted buffer: all
  of it ends in memory.
- **No way down either.** `X86x64` does not give up its register nor
  take one. A kernel cannot be nine parts lanes and one part
  intrinsics, so a single missing operation keeps the whole of it
  out, and a port cannot go piece by piece with the oracle watching.
  This is the entry that decided the pass.
- **A table of 128.** ASCII is two rows of 64 and one `vpermi2b`, the
  commonest instruction in the pass: kana, the wide rows of the cache,
  the bitmap and the Hangul table are the same. On lanes it is two
  shuffles and a blend on bit 6, three times the work on the hottest
  path. The 16-lane world has `lut16_nibbles` for its two tables; the
  64-lane one has nothing.
- **Two kinds of mask.** A compare gives lanes, `to_bitmask` gives
  bits, and the pass thinks in bits: it shifts them, carries them
  between chunks, counts them, and then selects lanes by them. There
  is no road back from a bitmask to lanes, so `blend` cannot be told
  what the pass knows.
- **Compress.** The seam between the first pass and the second is
  bytes in code point order. That is `vpcompressb` to memory, VBMI2,
  with no cheap stand-in on AVX2, and it is half of what the first
  pass is for.
- **The cache is fine.** Eight slots of keys and rows held in
  registers across calls would be a struct of `I::U8x64`: lanes are
  `Copy`, and nothing more is asked of them.

Three passes of four went through and cost nothing once `shuffle` drops
its mask. This one wants five things first: a store, a raw register in
and out, a lookup across two registers, a bitmask as a selector, and
compress.
