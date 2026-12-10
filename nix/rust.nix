# The toolchain as a per-system option: other modules read `config.rust.*`,
# nobody touches fenix directly. Nightly, pinned through the fenix lock.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
in {
  options.perSystem = mkPerSystemOption ({system, ...}: let
    fenixPkgs = inputs.fenix.packages.${system};
  in {
    options.rust.nightlyDev = lib.mkOption {
      type = lib.types.package;
      description = "Nightly rustc, cargo, clippy, rustfmt, rust-src and rust-analyzer, with the std of the other architecture.";
    };

    config.rust.nightlyDev = fenixPkgs.combine [
      fenixPkgs.latest.rustc
      fenixPkgs.latest.cargo
      fenixPkgs.latest.clippy
      fenixPkgs.latest.rustfmt
      # cargo-fuzz builds std with the sanitizer's flags.
      fenixPkgs.latest.rust-src
      fenixPkgs.latest.rust-analyzer
      # `--target ...`: the way without the kernel is built on x86_64, and run there under qemu with the
      # linker the dev shell brings; the kernel type-checks on aarch64.
      fenixPkgs.targets.aarch64-unknown-linux-gnu.latest.rust-std
      fenixPkgs.targets.x86_64-unknown-linux-gnu.latest.rust-std
    ];
  });
}
