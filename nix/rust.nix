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
      # `cargo check --target ...`: the way without the kernel type-checks
      # on x86_64 and the kernel on aarch64. No linker: check only.
      fenixPkgs.targets.aarch64-unknown-linux-gnu.latest.rust-std
      fenixPkgs.targets.x86_64-unknown-linux-gnu.latest.rust-std
    ];
  });
}
