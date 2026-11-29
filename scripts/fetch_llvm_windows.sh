#!/usr/bin/env bash
# @file fetch_llvm_windows.sh
# @brief Download and SHA-256 verify LLVM Windows release binaries for clang-cl wheels.
# @author Volkan Kumtepeli
# @date 08 Oct 2026

# Fetch LLVM's official Windows x64 release, unmodified, for the clang-cl builds.
#
# The Windows wheels are compiled by its clang-cl and linked by its lld-link, and they
# bundle its OpenMP runtime (bin/libomp.dll), so compiler and runtime come from one
# release: the one scripts/build_libomp_macos.sh builds the macOS libomp from.
# clang-cl and lld-link find Visual Studio's headers, libraries and Windows SDK
# themselves; no vcvars is needed.
#
# Usage:  bash scripts/fetch_llvm_windows.sh <dir>
#         then configure with CC and CXX set to <dir>/bin/clang-cl.exe.
# Needs:  curl, sha256sum, tar and xz (Git for Windows has them). Licence of
#         libomp.dll: Apache-2.0 WITH LLVM-exception (THIRD_PARTY_LICENSES.md).
set -euo pipefail

LLVM_VERSION=23.1.1
LLVM_SHA256=c54ac8146b420fe72e11e6fdd56498d6818011ad23267196b6ab37b5ac9264c3
ASSET="clang+llvm-${LLVM_VERSION}-x86_64-pc-windows-msvc.tar.xz"
LLVM_URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/${ASSET}"

if [[ $# -ne 1 ]]; then
    echo "usage: $0 <dir>" >&2
    exit 2
fi
DEST="$1"
if command -v cygpath >/dev/null 2>&1; then
    DEST="$(cygpath -u "$1")"
fi
mkdir -p "${DEST}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

curl -fsSL --retry 5 --retry-all-errors -o "${WORK}/${ASSET}" "${LLVM_URL}"
echo "${LLVM_SHA256}  ${WORK}/${ASSET}" | sha256sum -c -
# --force-local: a drive letter's colon is not a remote host.
tar --force-local -xJf "${WORK}/${ASSET}" -C "${DEST}" --strip-components=1

# What the build takes from the release; a missing one stops here.
ls -l "${DEST}/bin/clang-cl.exe" "${DEST}/bin/lld-link.exe" "${DEST}/bin/libomp.dll" "${DEST}/lib/libomp.lib"
"${DEST}/bin/clang-cl.exe" --version
