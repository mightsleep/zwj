# Dev shell: the nightly toolchain and the cargo tools the checks are run with.
{
  perSystem = {
    config,
    lib,
    pkgs,
    ...
  }: let
    onX86 = pkgs.stdenv.hostPlatform.isx86_64;
    cross = pkgs.pkgsCross.aarch64-multiplatform;
  in {
    devShells.default = pkgs.mkShell ({
        buildInputs = with pkgs;
          [
            config.rust.nightlyDev
            cargo-nextest
            cargo-fuzz
          ]
          ++ lib.optionals onX86 [cross.stdenv.cc qemu-user];
        shellHook = ''
          echo "zwj dev shell, $(rustc --version)"
          echo "without the kernel: cargo nextest run --target aarch64-unknown-linux-gnu"
        '';
      }
      # On x86_64 the tests of the other architecture link with a cross gcc and run under qemu: the way
      # without the kernel is run there, and not only type-checked.
      // lib.optionalAttrs onX86 {
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER = "${cross.stdenv.cc.targetPrefix}cc";
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER = "qemu-aarch64";
      });
  };
}
