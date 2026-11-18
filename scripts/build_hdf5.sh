#!/usr/bin/env bash
# Build and install parallel HDF5 (codes/hdf5 submodule) with one toolchain.
#
#   build_hdf5.sh <machine.env> [prefix]
#
# For toolchains with no HDF5 module (e.g. NVHPC + OpenMPI on della).  The
# env file is sourced with GLAUX_GPU_ENABLED=0, so the CPU MPI is used and the
# library carries no CUDA dependency.  The default prefix is
# builds/<machine>/hdf5; point HDF5DIR at it in the env file.  The build is
# out of tree, so the submodule stays clean.
set -eo pipefail
export GLAUX_GPU_ENABLED=0

ENV_FILE=$(realpath "$1")
NAME=$(basename "$ENV_FILE" .env)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$REPO/codes/hdf5
PREFIX=${2:-$REPO/builds/$NAME/hdf5}
BUILD=$REPO/builds/$NAME/hdf5-build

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
