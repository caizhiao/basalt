#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_TYPE="RelWithDebInfo"
VERSION=""

usage() {
  cat <<'EOF'
Usage: ./scripts/package_linux_x3_pipeline.sh [options]

Configure, build, verify, and archive the relocatable Basalt X3 pipeline.

Options:
  --build-type TYPE  RelWithDebInfo (default) or Release
  --version VERSION  Package version; defaults to git describe
  -h, --help         Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --build-type)
      if [ "$#" -lt 2 ]; then
        echo "Missing value for --build-type." >&2
        exit 2
      fi
      case "$2" in
        Release|release) BUILD_TYPE="Release" ;;
        RelWithDebInfo|relwithdebinfo) BUILD_TYPE="RelWithDebInfo" ;;
        *)
          echo "Unsupported build type '$2'; expected Release or RelWithDebInfo." >&2
          exit 2
          ;;
      esac
      shift 2
      ;;
    --version)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "Missing value for --version." >&2
        exit 2
      fi
      VERSION="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for command_name in cmake ninja tar sha256sum ldd readelf llvm-objdump python3; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "Required command '${command_name}' was not found." >&2
    exit 1
  fi
done

if [ -z "${VERSION}" ]; then
  VERSION="$(git -C "${REPO_ROOT}" describe --tags --always --dirty 2>/dev/null || true)"
  VERSION="${VERSION:-dev}"
fi

VERSION_SAFE="${VERSION//\//-}"
VERSION_SAFE="${VERSION_SAFE// /-}"
BUILD_TYPE_LOWER="${BUILD_TYPE,,}"
BUILD_DIR="${REPO_ROOT}/build/package-${BUILD_TYPE_LOWER}"
OUTPUT_DIR="${REPO_ROOT}/build/packages"
PACKAGE_NAME="basalt-x3-pipeline-${VERSION_SAFE}-linux-x86_64-${BUILD_TYPE_LOWER}"
ARCHIVE_PATH="${OUTPUT_DIR}/${PACKAGE_NAME}.tar.gz"
STAGING_DIR="$(mktemp -d)"
PACKAGE_ROOT="${STAGING_DIR}/${PACKAGE_NAME}"

cleanup() {
  rm -rf -- "${STAGING_DIR}"
}
trap cleanup EXIT

echo "Configuring Basalt ${BUILD_TYPE} package build..."
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCXX_MARCH=x86-64 \
  -DBASALT_X3_ONLY=ON \
  -DBASALT_BUILD_SHARED_LIB=ON \
  -DBASALT_BUILD_GUI=ON \
  -DBASALT_BUILD_MAPPER=ON \
  -DBASALT_BUILD_TOOLS=OFF \
  -DBASALT_BUILD_TESTS=OFF \
  -DBASALT_BUILD_X3_TESTS=OFF \
  -DBASALT_BUILD_REALSENSE=OFF \
  -DBASALT_FULLY_STATIC_BINARIES=OFF

echo "Cleaning the dedicated package build directory..."
cmake --build "${BUILD_DIR}" --target clean

echo "Building Basalt X3 pipeline executables..."
cmake --build "${BUILD_DIR}" --parallel "$(nproc)" --target \
  basalt_x3_export \
  basalt_apriltag_cache \
  basalt_vio \
  basalt_mapper \
  basalt_map_align \
  basalt_map_alignment_gui

echo "Installing the relocatable runtime component..."
cmake --install "${BUILD_DIR}" \
  --prefix "${PACKAGE_ROOT}" \
  --component basalt_x3_pipeline_runtime

REQUIRED_FILES=(
  bin/basalt_x3_export
  bin/basalt_apriltag_cache
  bin/basalt_vio
  bin/basalt_mapper
  bin/basalt_map_align
  bin/basalt_map_alignment_gui
  lib/libbasalt.so
  lib/libInsMetaDataSDK.so
  scripts/run_x3_mcap_dual_pipeline.py
  data/x3_dual_no_overlap_vio_config.json
  data/feature_mask_left_back.png
  data/feature_mask_left_front.png
  data/feature_mask_right_back.png
  data/feature_mask_right_front.png
  LICENSE
)

for relative_path in "${REQUIRED_FILES[@]}"; do
  if [ ! -f "${PACKAGE_ROOT}/${relative_path}" ]; then
    echo "Package is missing required file: ${relative_path}" >&2
    exit 1
  fi
done

ELF_FILES=(
  "${PACKAGE_ROOT}/bin/basalt_x3_export"
  "${PACKAGE_ROOT}/bin/basalt_apriltag_cache"
  "${PACKAGE_ROOT}/bin/basalt_vio"
  "${PACKAGE_ROOT}/bin/basalt_mapper"
  "${PACKAGE_ROOT}/bin/basalt_map_align"
  "${PACKAGE_ROOT}/bin/basalt_map_alignment_gui"
  "${PACKAGE_ROOT}/lib/libbasalt.so"
  "${PACKAGE_ROOT}/lib/libInsMetaDataSDK.so"
)

echo "Checking runtime dependencies and relative RUNPATH entries..."
for elf_path in "${ELF_FILES[@]}"; do
  dependency_report="$(ldd "${elf_path}")"
  if grep -q 'not found' <<<"${dependency_report}"; then
    echo "Unresolved dependency in ${elf_path}:" >&2
    echo "${dependency_report}" >&2
    exit 1
  fi
  if readelf -d "${elf_path}" 2>/dev/null | grep -Fq "${REPO_ROOT}"; then
    echo "Repository path leaked into runtime metadata: ${elf_path}" >&2
    exit 1
  fi
done

echo "Checking packaged Basalt binaries for non-baseline SIMD instructions..."
for elf_path in "${ELF_FILES[@]}"; do
  if [ "${elf_path}" = "${PACKAGE_ROOT}/lib/libInsMetaDataSDK.so" ]; then
    continue
  fi
  disassembly_path="${STAGING_DIR}/${elf_path##*/}.disassembly"
  llvm-objdump -d "${elf_path}" >"${disassembly_path}"
  if grep -Eq -- "%(ymm|zmm)[0-9]+" "${disassembly_path}"; then
    echo "Non-x86-64-baseline SIMD instruction found in ${elf_path}." >&2
    exit 1
  fi
done

if ! ldd "${PACKAGE_ROOT}/bin/basalt_vio" |
    grep -F 'libbasalt.so =>' |
    grep -Fq "${PACKAGE_ROOT}/"; then
  echo "basalt_vio does not resolve libbasalt.so from the package." >&2
  exit 1
fi
if ! ldd "${PACKAGE_ROOT}/lib/libbasalt.so" |
    grep -F 'libInsMetaDataSDK.so =>' |
    grep -Fq "${PACKAGE_ROOT}/"; then
  echo "libbasalt.so does not resolve libInsMetaDataSDK.so from the package." >&2
  exit 1
fi

for executable in \
  basalt_x3_export \
  basalt_apriltag_cache \
  basalt_vio \
  basalt_mapper \
  basalt_map_align \
  basalt_map_alignment_gui; do
  "${PACKAGE_ROOT}/bin/${executable}" --help >/dev/null
done
python3 "${PACKAGE_ROOT}/scripts/run_x3_mcap_dual_pipeline.py" --help >/dev/null

GIT_REVISION="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || printf 'unknown')"
cat >"${PACKAGE_ROOT}/BUILD_INFO.txt" <<EOF
package_version=${VERSION}
git_revision=${GIT_REVISION}
build_type=${BUILD_TYPE}
architecture=x86_64
cpu_target=x86-64
runtime=Ubuntu 22.04 Basalt development Docker image
EOF

cat >"${PACKAGE_ROOT}/PACKAGE_README.md" <<'EOF'
# Basalt X3 pipeline runtime

This package uses OpenCV, Pangolin, TBB, FFmpeg, OpenGL/X11, and other system
libraries from the Basalt Ubuntu 22.04 Docker image. It is not a standalone
Ubuntu distribution package.

Run a single INSV through export, AprilTag, VIO, and mapper:

    python3 scripts/run_x3_mcap_dual_pipeline.py \
      --dataset-path /path/to/recording.insv \
      --sensor-group left

Inspect the completed single session:

    bin/basalt_map_alignment_gui \
      --session /path/to/result/YYYYMMDD-HHMMSS/left/session.json

Run the complete dual-MCAP headless pipeline:

    python3 scripts/run_x3_mcap_dual_pipeline.py \
      --dataset-path /path/to/recording.mcap

Inspect the completed alignment independently:

    bin/basalt_map_alignment_gui \
      --alignment-dir /path/to/result/YYYYMMDD-HHMMSS/map_alignment \
      --mcap /path/to/recording.mcap

The GUI requires the container to have access to a working display and OpenGL
context, for example through the same X11/GPU mappings used by the development
container. Use --validate-only to validate data without opening a window.
EOF

(
  cd "${PACKAGE_ROOT}"
  find . -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >SHA256SUMS
)

mkdir -p "${OUTPUT_DIR}"
rm -f -- "${ARCHIVE_PATH}" "${ARCHIVE_PATH}.sha256"
tar -C "${STAGING_DIR}" -czf "${ARCHIVE_PATH}" "${PACKAGE_NAME}"
(
  cd "${OUTPUT_DIR}"
  sha256sum "$(basename "${ARCHIVE_PATH}")" \
    >"$(basename "${ARCHIVE_PATH}").sha256"
)

echo "Package created: ${ARCHIVE_PATH}"
echo "Checksum: ${ARCHIVE_PATH}.sha256"
