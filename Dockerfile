# The artifact's pinned toolchain in a container. Build output stays inside the
# image, so the commands of START_HERE.md run without further setup.
#
#   docker build -t flexls-artifact .
#   docker run -it --rm flexls-artifact ./reproduce.sh smoke
FROM nixos/nix:2.24.9
RUN echo 'experimental-features = nix-command flakes' >> /etc/nix/nix.conf
# The lock file alone determines the toolchain, so this layer is reused when
# only the sources change.
COPY flake.nix flake.lock /toolchain/
RUN nix develop /toolchain --command true
WORKDIR /artifact
COPY . .
ENTRYPOINT ["nix", "develop", "/toolchain", "--command"]
CMD ["bash"]
