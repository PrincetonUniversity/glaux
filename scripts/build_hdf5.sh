#!/usr/bin/env bash
# Build and install parallel HDF5 (codes/hdf5 submodule) with one toolchain.
#
#   build_hdf5.sh <machine.env | setup-cpu.sh> [prefix]
#
# For toolchains with no HDF5 module (e.g. NVHPC + OpenMPI on della).  The
# file is sourced with GLAUX_GPU_ENABLED=0, so the CPU MPI is used and the
# library carries no CUDA dependency.  It is a machines/*.env file, or the
# <build_root>/<machine>/setup-cpu.sh that `glaux.py setup-file <machine>`
# writes for a machine of a cluster file's [toolchain:*] section.  The
# default prefix is <build dir>/hdf5 (builds/<machine>/hdf5 for .env files),
# which is HDF5DIR={build_dir}/hdf5 in such a toolchain.  The build is out
# of tree, so the submodule stays clean.
set -eo pipefail
export GLAUX_GPU_ENABLED=0

ENV_FILE=$(realpath "$1")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$REPO/codes/hdf5
case $(basename "$ENV_FILE") in
  setup-*.sh) MACHINE_DIR=$(dirname "$ENV_FILE") ;;
  *) MACHINE_DIR=$REPO/builds/$(basename "$ENV_FILE" .env) ;;
esac
PREFIX=${2:-$MACHINE_DIR/hdf5}
BUILD=$MACHINE_DIR/hdf5-build

source "$ENV_FILE"
set -u

[[ -x $SRC/configure ]] || { echo "missing $SRC/configure (git submodule update --init codes/hdf5)" >&2; exit 1; }

rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
export CC=mpicc
"$SRC/configure" --prefix="$PREFIX" --enable-parallel --enable-shared \
    --disable-fortran --disable-cxx --disable-hl --disable-tests \
    --disable-doxygen-doc --disable-doxygen-man --disable-doxygen-html \
    --disable-tools CFLAGS="-fPIC"
make -j"${GLAUX_BUILD_JOBS:-8}"
make install
echo "HDF5 installed in $PREFIX"
