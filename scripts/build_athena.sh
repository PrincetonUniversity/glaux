#!/usr/bin/env bash
# Build one Athena++ configuration with one toolchain.
#
#   build_athena.sh <setup.sh> <dest_dir> <configure.py args...>
#
# <setup.sh> is the machine's setup-cpu.sh (module loads and exports), which
# `glaux.py setup-file <machine>` writes.
#
# configure.py writes Makefile and src/defs.hpp into the source tree, so the
# source is copied into <dest_dir>/tree first; this lets several
# configurations build at the same time without clobbering each other.
# The toolchain's ATHENA_CONFIGURE_FLAGS are appended to the arguments, and
# the token @HDF5@ is replaced by ATHENA_HDF5_FLAGS.
#
# Athena++ is CPU-only: GLAUX_GPU_ENABLED is forced to 0 (overriding the
# caller's) before the setup file is sourced.
set -eo pipefail
export GLAUX_GPU_ENABLED=0

SETUP_FILE=$(realpath "$1"); DEST=$2; shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$REPO/codes/athena

source "$SETUP_FILE"
set -u

args=()
for a in "$@"; do
  if [[ $a == "@HDF5@" ]]; then
    # shellcheck disable=SC2206  # word splitting is intended
    args+=(${ATHENA_HDF5_FLAGS:?ATHENA_HDF5_FLAGS is empty in $SETUP_FILE})
  else
    args+=("$a")
  fi
done
# shellcheck disable=SC2206
args+=(${ATHENA_CONFIGURE_FLAGS})

rm -rf "$DEST/tree" "$DEST/athena" "$DEST/BUILD_OK"
mkdir -p "$DEST/tree"
tar -C "$SRC" --exclude=.git --exclude=obj --exclude=bin -cf - . | tar -C "$DEST/tree" -xf -

t0=$(date +%s)
cd "$DEST/tree"
echo "+ ${PYTHON:-python3} configure.py ${args[*]}"
"${PYTHON:-python3}" configure.py "${args[@]}"
make clean > /dev/null
make -j "${BUILD_JOBS:-8}"
cp bin/athena "$DEST/athena"
t1=$(date +%s)

cat > "$DEST/build_info.txt" <<INFO
code=athena
commit=$(git -C "$SRC" rev-parse HEAD)
describe=$(git -C "$SRC" describe --always --dirty)
setup_file=$SETUP_FILE
gpu_enabled=$GLAUX_GPU_ENABLED
configure_args=${args[*]}
compiler=$(grep -m1 '^CXX' Makefile | sed 's/^CXX *:= *//')
host=$(hostname)
date=$(date -Iseconds)
build_seconds=$((t1 - t0))
INFO
touch "$DEST/BUILD_OK"
echo "Built $DEST/athena in $((t1 - t0)) s"
