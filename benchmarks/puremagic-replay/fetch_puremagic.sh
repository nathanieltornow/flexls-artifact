#!/usr/bin/env bash
# Download the PureMagic compiler into external/puremagic-artifact and build
# it. The branch is a fork of github.com/BQSKit/PureMagic at commit a536c25
# with the changes that the replay needs (puremagic.patch). The upstream
# repository specifies no license, so this package does not contain its code.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEST=external/puremagic-artifact
COMMIT=f415512f75da8770b4c3ec255f44b7a17e42631a
if [ -e "$DEST" ]; then echo "$DEST already exists"; exit 1; fi
GIT_LFS_SKIP_SMUDGE=1 git clone --branch flexls-artifact \
    https://github.com/nathanieltornow/PureMagic-flexls "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
cd "$DEST" && cargo build --release
