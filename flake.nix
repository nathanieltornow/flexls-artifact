{
  description = "rushhour — lattice-surgery quantum circuit compiler (Rust) + Python benchmark harness";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
      in
      {
        devShells.default = pkgs.mkShell {
          # Build tooling for the Rust compiler and the (separately built) external
          # C++ baselines under external/ (liblsqecc, TopoLS).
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

          env = {
            # Let rust-analyzer / tooling find the stdlib source.
            RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
            # Use the interpreters above; a downloaded one does not run on
            # systems without a conventional dynamic loader.
            UV_PYTHON_DOWNLOADS = "never";
          } // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
            # Binary Python wheels (NumPy, Qiskit) link against these.
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.fontconfig ];
          };

          shellHook = ''
            echo "rushhour dev shell"
            echo "  rust:   $(rustc --version)"
            echo "  python: $(python3 --version)"
            echo "  uv:     $(uv --version)"
            echo ""
            echo "  build:  cargo build --release"
            echo "  test:   cargo test --release"
            echo "  bench:  uv run --group bench …"
          '';
        };
      });
}
