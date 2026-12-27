# Standalone dev shell for non-flake users: `nix-shell`.
# (Flake users get the same toolset via `nix develop` — see flake.nix.)
{ pkgs ? import <nixpkgs> { } }:

pkgs.mkShell {
  nativeBuildInputs = with pkgs; [
    # Rust
    rustc
    cargo
    clippy
    rustfmt
    rust-analyzer

    # Python benchmark harness — driven via `uv run --group bench …`
    python311
    python312 # the PureMagic test suite
    uv

    # Native build deps (Rust links cc; external C++ baselines need cmake)
    gcc
    pkg-config
    cmake
  ];
  # Needed only to build PureMagic's released code.
  buildInputs = [ pkgs.fontconfig ];

  RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
  UV_PYTHON_DOWNLOADS = "never";
  # Binary Python wheels (NumPy, Qiskit) link against these.
  LD_LIBRARY_PATH = pkgs.lib.optionalString pkgs.stdenv.isLinux
    (pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.fontconfig ]);

  shellHook = ''
    echo "rushhour dev shell (nix-shell)"
    echo "  rust:   $(rustc --version)"
    echo "  python: $(python3 --version)"
    echo "  uv:     $(uv --version)"
  '';
}
