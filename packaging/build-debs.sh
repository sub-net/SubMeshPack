#!/usr/bin/env bash
# Build the three SubMeshPack Debian packages from already-built release artifacts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=""
BIN=""
VERSION=""
ARCH=""
MULTIARCH=""

usage() {
    cat <<'EOF'
Usage: packaging/build-debs.sh --out-dir DIR [--bin-dir DIR] [--version VER] [--arch ARCH] [--multiarch TUPLE]
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT="$2"; shift 2 ;;
        --bin-dir) BIN="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --multiarch) MULTIARCH="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${OUT}" ]]; then
    echo "error: --out-dir is required" >&2
    exit 2
fi

CARGO_VER="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${ROOT}/Cargo.toml")"
HDR_VER="$(awk -F'"' '/^#define SUB_MESHPACK_VERSION_STRING[[:space:]]+"/ { print $2; exit }' \
    "${ROOT}/crates/sub-meshpack-ffi/include/sub_meshpack.h")"
VERSION="${VERSION:-$CARGO_VER}"
VERSION="${VERSION#v}"
if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "error: invalid version ${VERSION}" >&2
    exit 2
fi
if [[ "${VERSION}" != "${CARGO_VER}" || "${VERSION}" != "${HDR_VER}" ]]; then
    echo "error: version ${VERSION} does not match Cargo.toml (${CARGO_VER}) or header (${HDR_VER})" >&2
    exit 1
fi

ARCH="${ARCH:-$(dpkg-architecture -qDEB_HOST_ARCH 2>/dev/null || dpkg --print-architecture)}"
MULTIARCH="${MULTIARCH:-$(dpkg-architecture -qDEB_HOST_MULTIARCH)}"
BIN="${BIN:-${CARGO_TARGET_DIR:-${ROOT}/target}/release}"
DEB_VER="${VERSION}-1"
SOMAJOR=0
MAINT="Sub-Net e.U. <info@sub-net.at>"
HOME_URL="https://git.exil.es/algo/SubMeshPack"

CLI="${BIN}/sub-meshpack"
SO="${BIN}/libsub_meshpack.so"
A="${BIN}/libsub_meshpack.a"
HDR="${ROOT}/crates/sub-meshpack-ffi/include/sub_meshpack.h"
PC_IN="${ROOT}/crates/sub-meshpack-ffi/sub-meshpack.pc.in"

for f in "${CLI}" "${SO}" "${A}" "${HDR}" "${PC_IN}" "${ROOT}/LICENSE" "${ROOT}/README.md"; do
    [[ -f "${f}" ]] || { echo "error: missing ${f}" >&2; exit 1; }
done

SONAME="$(readelf -d "${SO}" | awk '/\(SONAME\)/ { gsub(/^\[|\]$/, "", $NF); print $NF; exit }')"
if [[ "${SONAME}" != "libsub_meshpack.so.${SOMAJOR}" ]]; then
    echo "error: SONAME is '${SONAME}', expected libsub_meshpack.so.${SOMAJOR}" >&2
    exit 1
fi

mkdir -p "${OUT}"
OUT="$(cd "${OUT}" && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

size_kb() {
    du -sk --apparent-size --exclude=DEBIAN "$1" | awk '{ print $1 }'
}

shlib_depends() {
    local elf="$1"
    if ! command -v dpkg-shlibdeps >/dev/null 2>&1; then
        echo "error: dpkg-shlibdeps is required to compute runtime dependencies for ${elf}" >&2
        return 1
    fi
    local work="${STAGE}/shlib"
    rm -rf "${work}"
    mkdir -p "${work}/debian"
    cat > "${work}/debian/control" <<EOF
Source: sub-meshpack
Maintainer: ${MAINT}

Package: sub-meshpack
Architecture: ${ARCH}
EOF
    local line err_file
    err_file="${work}/shlibdeps.err"
    if ! line="$(cd "${work}" && dpkg-shlibdeps -O "${elf}" 2>"${err_file}")"; then
        echo "error: dpkg-shlibdeps failed for ${elf}:" >&2
        cat "${err_file}" >&2
        return 1
    fi
    local deps
    deps="$(printf '%s\n' "${line}" | awk -F'^shlibs:Depends=' 'NF==2 { print $2; exit }')"
    if [[ -z "${deps}" ]]; then
        echo "error: dpkg-shlibdeps produced empty shlibs:Depends for ${elf}" >&2
        if [[ -s "${err_file}" ]]; then
            cat "${err_file}" >&2
        fi
        return 1
    fi
    printf '%s' "${deps}"
}

write_copyright() {
    local dest="$1"
    local first_line license_short
    first_line="$(head -n 1 "${ROOT}/LICENSE")"
    case "${first_line}" in
        *"MITNC-1.1"*) license_short="LicenseRef-MITNC-1.1" ;;
        "MIT-NC"*) license_short="MIT-NC" ;;
        "MIT License"*) license_short="MIT" ;;
        *) license_short="Custom" ;;
    esac
    {
        cat <<EOF
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: SubMeshPack
Source: ${HOME_URL}

Files: *
Copyright: 2026 Sub-Net e.U. and SubMeshPack contributors
License: ${license_short}
EOF
        awk '{ if ($0 == "") print " ."; else print " " $0 }' "${ROOT}/LICENSE"
    } > "${dest}"
}

# CLI
CLI_ROOT="${STAGE}/cli"
install -d -m 0755 "${CLI_ROOT}/DEBIAN" "${CLI_ROOT}/usr/bin" "${CLI_ROOT}/usr/share/doc/sub-meshpack"
install -m 0755 "${CLI}" "${CLI_ROOT}/usr/bin/sub-meshpack"
write_copyright "${CLI_ROOT}/usr/share/doc/sub-meshpack/copyright"
install -m 0644 "${ROOT}/README.md" "${CLI_ROOT}/usr/share/doc/sub-meshpack/README.md"
CLI_DEPS="$(shlib_depends "${CLI_ROOT}/usr/bin/sub-meshpack")"
CLI_DEB="${OUT}/sub-meshpack_${DEB_VER}_${ARCH}.deb"
cat > "${CLI_ROOT}/DEBIAN/control" <<EOF
Package: sub-meshpack
Version: ${DEB_VER}
Architecture: ${ARCH}
Maintainer: ${MAINT}
Installed-Size: $(size_kb "${CLI_ROOT}")
Section: utils
Priority: optional
Homepage: ${HOME_URL}
Depends: ${CLI_DEPS}
Description: GLB mesh-attribute codec command-line tool
 SubMeshPack packs GLB mesh attributes into an SMP stream and unpacks that
 stream back to a reconstructed GLB.
 .
 This package installs /usr/bin/sub-meshpack.
EOF
dpkg-deb --root-owner-group --build "${CLI_ROOT}" "${CLI_DEB}" >/dev/null

# Runtime library
LIB_PKG="libsubmeshpack${SOMAJOR}"
LIB_ROOT="${STAGE}/lib"
install -d -m 0755 \
    "${LIB_ROOT}/DEBIAN" \
    "${LIB_ROOT}/usr/lib/${MULTIARCH}" \
    "${LIB_ROOT}/usr/share/doc/${LIB_PKG}"
install -m 0644 "${SO}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_meshpack.so.${VERSION}"
ln -s "libsub_meshpack.so.${VERSION}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_meshpack.so.${SOMAJOR}"
write_copyright "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/copyright"
printf 'activate-noawait ldconfig\n' > "${LIB_ROOT}/DEBIAN/triggers"
printf 'libsub_meshpack %s %s (>= %s)\n' "${SOMAJOR}" "${LIB_PKG}" "${VERSION}" > "${LIB_ROOT}/DEBIAN/shlibs"
LIB_DEPS="$(shlib_depends "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_meshpack.so.${VERSION}")"
LIB_DEB="${OUT}/${LIB_PKG}_${DEB_VER}_${ARCH}.deb"
cat > "${LIB_ROOT}/DEBIAN/control" <<EOF
Package: ${LIB_PKG}
Version: ${DEB_VER}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINT}
Installed-Size: $(size_kb "${LIB_ROOT}")
Section: libs
Priority: optional
Homepage: ${HOME_URL}
Depends: ${LIB_DEPS}
Description: SubMeshPack C99 runtime library
 Shared library for packing GLB mesh attributes and unpacking SMP streams
 back to GLB.
EOF
dpkg-deb --root-owner-group --build "${LIB_ROOT}" "${LIB_DEB}" >/dev/null

# Development files
DEV_ROOT="${STAGE}/dev"
install -d -m 0755 \
    "${DEV_ROOT}/DEBIAN" \
    "${DEV_ROOT}/usr/include" \
    "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig" \
    "${DEV_ROOT}/usr/share/doc/libsubmeshpack-dev"
install -m 0644 "${HDR}" "${DEV_ROOT}/usr/include/sub_meshpack.h"
install -m 0644 "${A}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_meshpack.a"
ln -s "libsub_meshpack.so.${SOMAJOR}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_meshpack.so"
sed \
    -e "s|@PREFIX@|/usr|g" \
    -e "s|@LIBDIR@|\${exec_prefix}/lib/${MULTIARCH}|g" \
    -e "s|@INCLUDEDIR@|\${prefix}/include|g" \
    -e "s|@VERSION@|${VERSION}|g" \
    "${PC_IN}" > "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-meshpack.pc"
write_copyright "${DEV_ROOT}/usr/share/doc/libsubmeshpack-dev/copyright"
DEV_DEB="${OUT}/libsubmeshpack-dev_${DEB_VER}_${ARCH}.deb"
cat > "${DEV_ROOT}/DEBIAN/control" <<EOF
Package: libsubmeshpack-dev
Version: ${DEB_VER}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINT}
Installed-Size: $(size_kb "${DEV_ROOT}")
Section: libdevel
Priority: optional
Homepage: ${HOME_URL}
Depends: ${LIB_PKG} (= ${DEB_VER})
Description: SubMeshPack C99 development files
 Header, static library, unversioned shared-library symlink, and pkg-config
 metadata for libsub_meshpack.
EOF
dpkg-deb --root-owner-group --build "${DEV_ROOT}" "${DEV_DEB}" >/dev/null

(
    cd "${OUT}"
    sha256sum "$(basename "${CLI_DEB}")" "$(basename "${LIB_DEB}")" "$(basename "${DEV_DEB}")" > SHA256SUMS
)

echo "Built:"
ls -l "${CLI_DEB}" "${LIB_DEB}" "${DEV_DEB}" "${OUT}/SHA256SUMS"
