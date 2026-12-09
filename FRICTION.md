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
