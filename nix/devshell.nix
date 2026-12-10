# Dev shell: the nightly toolchain and the cargo tools the checks are run with.
{
  perSystem = {
    config,
    pkgs,
    ...
  }: {
    devShells.default = pkgs.mkShell {
      buildInputs = with pkgs; [
        config.rust.nightlyDev
        cargo-nextest
        cargo-fuzz
      ];
      shellHook = ''
        echo "zwj dev shell, $(rustc --version)"
        echo "without the kernel: cargo check --target aarch64-unknown-linux-gnu --lib --test clusters --test utf8"
      '';
    };
  };
}
