#!/usr/bin/env bash
# Download the released PureMagic compiler into external/puremagic-artifact,
# apply the changes that the replay needs, and build it. The upstream
# repository specifies no license, so this package does not contain its code.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEST=external/puremagic-artifact
COMMIT=a536c25c858d968b53efa3dd10f64414121594df
if [ -e "$DEST" ]; then echo "$DEST already exists"; exit 1; fi
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/BQSKit/PureMagic "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
patch -d "$DEST" -p1 < benchmarks/puremagic-replay/puremagic.patch
cd "$DEST" && cargo build --release
