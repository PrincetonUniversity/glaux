#!/usr/bin/env bash
# Build AthenaK with one toolchain.
#
#   build_athenak.sh <setup.sh> <dest_dir> <cpu|gpu> [extra cmake args...]
#
# <setup.sh> is the machine's setup-<device>.sh (module loads and exports),
# which `glaux.py setup-file <machine> --device <device>` writes.
#
# The toolchain's ATHENAK_CPU_CMAKE_FLAGS or ATHENAK_GPU_CMAKE_FLAGS come
# first; @ATHENAK@ in them is replaced by the AthenaK source directory.
# ATHENAK_CPU_CXX_FLAGS or ATHENAK_GPU_CXX_FLAGS, if set, are passed whole
# as -DCMAKE_CXX_FLAGS (so they may contain spaces).
#
# GLAUX_GPU_ENABLED is set here (1 for gpu, 0 for cpu), overriding whatever
# the caller had, before the setup file is sourced: the setup file may load
# different modules per device.
set -eo pipefail

SETUP_FILE=$(realpath "$1"); DEST=$2; DEVICE=$3; shift 3
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$REPO/codes/athenak

case $DEVICE in
  cpu) export GLAUX_GPU_ENABLED=0 ;;
  gpu) export GLAUX_GPU_ENABLED=1 ;;
  *) echo "device must be cpu or gpu" >&2; exit 2 ;;
esac
source "$SETUP_FILE"
set -u

case $DEVICE in
  cpu) FLAGS=${ATHENAK_CPU_CMAKE_FLAGS:-}; CXX_FLAGS=${ATHENAK_CPU_CXX_FLAGS:-} ;;
  gpu) FLAGS=${ATHENAK_GPU_CMAKE_FLAGS:-}; CXX_FLAGS=${ATHENAK_GPU_CXX_FLAGS:-} ;;
  *) echo "device must be cpu or gpu" >&2; exit 2 ;;
esac
[[ -n $FLAGS ]] || { echo "No AthenaK $DEVICE flags in $SETUP_FILE" >&2; exit 2; }
FLAGS=${FLAGS//@ATHENAK@/$SRC}
# shellcheck disable=SC2206  # word splitting is intended
args=(${FLAGS})
[[ -z $CXX_FLAGS ]] || args+=("-DCMAKE_CXX_FLAGS=$CXX_FLAGS")
args+=("$@")

rm -rf "$DEST/build" "$DEST/athena" "$DEST/BUILD_OK"
mkdir -p "$DEST"

t0=$(date +%s)
echo "+ cmake -S $SRC -B $DEST/build -DCMAKE_BUILD_TYPE=Release ${args[*]}"
cmake -S "$SRC" -B "$DEST/build" -DCMAKE_BUILD_TYPE=Release "${args[@]}"
cmake --build "$DEST/build" -j "${BUILD_JOBS:-8}"
cp "$DEST/build/src/athena" "$DEST/athena"
t1=$(date +%s)

cat > "$DEST/build_info.txt" <<INFO
code=athenak
commit=$(git -C "$SRC" rev-parse HEAD)
describe=$(git -C "$SRC" describe --always --dirty)
kokkos=$(git -C "$SRC/kokkos" describe --tags --always)
setup_file=$SETUP_FILE
device=$DEVICE
gpu_enabled=$GLAUX_GPU_ENABLED
cmake_args=${args[*]}
compiler=$(grep -m1 '^CMAKE_CXX_COMPILER:' "$DEST/build/CMakeCache.txt" | cut -d= -f2)
host=$(hostname)
date=$(date -Iseconds)
build_seconds=$((t1 - t0))
INFO
touch "$DEST/BUILD_OK"
echo "Built $DEST/athena in $((t1 - t0)) s"
