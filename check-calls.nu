#!/usr/bin/env nu
# What the kernels still call, in a build with no target flags.
#
# A kernel gets the features of its level from the function it is inlined into: the trampoline of a level
# of `hakmem`, or a function of ours with `#[target_feature]`. A helper, a closure or a comparison of
# lanes that is left a call is compiled with none of them, and its intrinsics become calls too: the
# kernel still answers right and runs many times slower. With `-C target-cpu` set the build hides this,
# so the examples are built here with none.
#
#   ./check-calls.nu                 builds the examples and reads them
#   ./check-calls.nu a-binary ...    reads the binaries given
#
# It fails where a function that should have been inlined is in the binary, or where a kernel calls
# anything but the table's own functions and a panic.

# Functions that are never to be in a binary by themselves.
const LEFT = 'core::core_arch::|hakmem::lanes::|SpecArrayEq|zwj::kinds::Kinds>::(chunk|keep)'
# The functions that are kernels: the trampolines of the levels, and ours for AVX-512.
const KERNEL = 'trampoline::<.*zwj::|Level>::call::<zwj::|zwj::[a-z0-9_]+::wide::|zwj::utf8::pass'
# What a kernel may call: a panic, and what of ours has no lanes in it. A function of ours with lanes in
# it that was left a call shows by the first list.
const MAY = 'panic|_fail|zwj::|_3zwj|_Unwind_Resume|^\*%'

def read [binary: path] {
    # `_xgetbv` is how the features are asked for, and is a function of its own by right.
    let left = (^nm -C $binary | lines | where $it =~ ' [tT] ' | where $it =~ $LEFT | where $it !~ '_xgetbv' | each { str replace -r '^\S+ \S ' '' })
    # The scan is awk's: a binary is a few hundred thousand lines.
    let calls = (^objdump -d -C --no-show-raw-insn $binary
        | ^awk -v kernel=$KERNEL -v may=$MAY r#'
            /^[0-9a-f]+ <.*>:$/ { fn = $0; sub(/^[0-9a-f]+ </, "", fn); sub(/>:$/, "", fn); next }
            /\tcall / && fn ~ kernel {
                to = $0; sub(/.*\tcall +/, "", to)
                if (to ~ /# [0-9a-f]+ </) sub(/.*# [0-9a-f]+ </, "", to); else sub(/^[0-9a-f]+ </, "", to)
                sub(/(\$got|@plt|\$plt)?>.*$/, "", to); sub(/\+0x[0-9a-f]+$/, "", to)
                if (to !~ may) seen[fn "\t" to]++
            }
            END { for (k in seen) print seen[k] "\t" k }'#
        | lines | parse "{times}\t{kernel}\t{calls}")
    { binary: $binary, left: $left, calls: $calls }
}

def main [...binaries: path] {
    let binaries = if ($binaries | is-empty) {
        let target = ($env.CARGO_TARGET_DIR? | default "target")
        with-env { RUSTFLAGS: "" } { ^cargo build --release --example levels --example bench }
        [levels bench] | each { |e| $"($target)/release/examples/($e)" }
    } else { $binaries }
    let found = ($binaries | each { |b| read $b })
    for f in $found {
        print $"($f.binary): ($f.left | length) left a function, ($f.calls | length) calls from a kernel"
        if ($f.left | is-not-empty) { print "  left a function by itself:"; $f.left | uniq -c | each { |r| print $"    ($r.count)  ($r.value)" } }
        if ($f.calls | is-not-empty) { print "  called from a kernel:"; $f.calls | sort-by kernel | each { |r| print $"    ($r.times)  ($r.kernel | str substring 0..110)  ->  ($r.calls | str substring 0..110)" } }
    }
    if ($found | any { |f| ($f.left | is-not-empty) or ($f.calls | is-not-empty) }) { exit 1 }
}
