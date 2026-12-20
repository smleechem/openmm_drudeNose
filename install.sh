#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python}
OPENMM_DIR=${OPENMM_DIR:-${CONDA_PREFIX:-}}
if [[ -z "$OPENMM_DIR" ]]; then
  OPENMM_DIR=$($PYTHON -c 'import sys; print(sys.prefix)')
fi
BUILD_DIR=${BUILD_DIR:-build}
JOBS=${JOBS:-4}
CUDA=ON
REFERENCE=OFF
CLEAN=OFF
while [[ $# -gt 0 ]]; do
  case "$1" in
    --reference-only) CUDA=OFF; REFERENCE=ON ;;
    --cuda-only) REFERENCE=OFF ;;
    --clean) CLEAN=ON ;;
    --with-reference) REFERENCE=ON ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ "$CLEAN" == ON ]]; then
  if [[ -z "$BUILD_DIR" || "$BUILD_DIR" == / || "$BUILD_DIR" == . || "$BUILD_DIR" == .. ]]; then
    echo "Unsafe BUILD_DIR" >&2; exit 2
  fi
  rm -rf -- "$BUILD_DIR" "${BUILD_DIR}-original"
fi
"$PYTHON" -c 'import openmm; print("OpenMM", openmm.version.version)'
if [[ ! -f "$OPENMM_DIR/include/OpenMM.h" || ! -f "$OPENMM_DIR/include/swig/OpenMMSwigHeaders.i" ]]; then
  echo "Missing OpenMM development/SWIG headers at $OPENMM_DIR/include. Use a matching conda-forge development installation or OpenMM source install." >&2
  exit 1
fi
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DOPENMM_DIR="$OPENMM_DIR" -DCMAKE_INSTALL_PREFIX="$OPENMM_DIR" -DPython3_EXECUTABLE="$(command -v "$PYTHON")" -DDRUDETGNH_BUILD_CUDA_LIB="$CUDA" -DDRUDETGNH_BUILD_REFERENCE_LIB="$REFERENCE" ${CMAKE_ARGS:-}
cmake --build "$BUILD_DIR" --parallel "$JOBS"
cmake --install "$BUILD_DIR"
"$PYTHON" -c 'import openmm, drudetgnhplugin; print("TGNH import OK:", drudetgnhplugin.__file__); print("Plugin load failures:", openmm.Platform.getPluginLoadFailures())'

