#!/usr/bin/env bash
# Build and install parallel HDF5 (codes/hdf5 submodule) with one toolchain.
#
#   build_hdf5.sh <setup-cpu.sh> [prefix]
#
# For toolchains with no HDF5 module (e.g. NVHPC + OpenMPI on della).
# `glaux.py submit` and `build` run it themselves when build_hdf5 is yes (or
# is ask and you agree at the prompt).  The setup file is sourced with
# GLAUX_GPU_ENABLED=0, so the CPU MPI is used and the library carries no CUDA
# dependency.  It is the <build_root>/<machine>/setup-cpu.sh that
# `glaux.py setup-file <machine>` writes for a machine of a cluster file's
# [toolchain:*] section.  The default prefix is <build dir>/hdf5, which is
# HDF5DIR={build_dir}/hdf5 in such a toolchain.  The libraries go in
# <prefix>/lib64, where the flags the wizard writes look for them.  BUILD_OK
# in the prefix marks a finished install.  The build is out of tree, so the
# submodule stays clean.
set -eo pipefail
export GLAUX_GPU_ENABLED=0

SETUP_FILE=$(realpath "$1")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$REPO/codes/hdf5
MACHINE_DIR=$(dirname "$SETUP_FILE")
PREFIX=${2:-$MACHINE_DIR/hdf5}
BUILD=$MACHINE_DIR/hdf5-build

source "$SETUP_FILE"
set -u

[[ -x $SRC/configure ]] || { echo "missing $SRC/configure (git submodule update --init codes/hdf5)" >&2; exit 1; }

rm -f "$PREFIX/BUILD_OK"
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
export CC=mpicc
"$SRC/configure" --prefix="$PREFIX" --libdir="$PREFIX/lib64" --enable-parallel --enable-shared \
    --disable-fortran --disable-cxx --disable-hl --disable-tests \
    --disable-doxygen-doc --disable-doxygen-man --disable-doxygen-html \
    --disable-tools CFLAGS="-fPIC"
make -j"${BUILD_JOBS:-8}"
make install
touch "$PREFIX/BUILD_OK"
echo "HDF5 installed in $PREFIX"
