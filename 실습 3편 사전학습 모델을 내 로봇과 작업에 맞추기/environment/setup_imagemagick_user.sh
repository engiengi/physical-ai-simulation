#!/usr/bin/env bash
set -euo pipefail

# User-space fallback for machines where sudo apt install libmagickwand-dev is
# unavailable. Debian packages are downloaded and extracted under .runtime.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEB_DIR="${PROJECT_ROOT}/.runtime/debs"
RUNTIME_ROOT="${PROJECT_ROOT}/.runtime/imagemagick"
MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"

wand_package="$(
  LC_ALL=C apt-cache search '^libmagickwand-[0-9]' |
    awk '$1 !~ /(dev|headers)$/ {print $1; exit}'
)"
if [[ -z "${wand_package}" ]]; then
  echo "Could not resolve an ImageMagick Wand runtime package with apt-cache." >&2
  exit 1
fi
core_package="${wand_package/magickwand/magickcore}"

mkdir -p "${DEB_DIR}" "${RUNTIME_ROOT}"
cd "${DEB_DIR}"
for package in imagemagick-6-common "${core_package}" "${wand_package}" liblqr-1-0 libfftw3-double3; do
  version="$(
    apt-cache madison "${package}" |
      awk -F '|' '$3 ~ /^ http/ && $3 !~ /esm/ {gsub(/^ +| +$/, "", $2); print $2; exit}'
  )"
  if [[ -z "${version}" ]]; then
    version="$(apt-cache policy "${package}" | awk '/Candidate:/ {print $2}')"
  fi
  apt download "${package}=${version}"
done

for package_file in ./*.deb; do
  dpkg-deb -x "${package_file}" "${RUNTIME_ROOT}"
done

lib_dir="${RUNTIME_ROOT}/usr/lib/${MULTIARCH}"
wand_library="$(find "${lib_dir}" -maxdepth 1 -name 'libMagickWand-*.so.*' -type f | sort | head -1)"
core_library="$(find "${lib_dir}" -maxdepth 1 -name 'libMagickCore-*.so.*' -type f | sort | head -1)"
if [[ -z "${wand_library}" || -z "${core_library}" ]]; then
  echo "Extracted packages do not contain the expected MagickWand libraries." >&2
  exit 1
fi

wand_stem="$(basename "${wand_library}" | sed -E 's/\.so\..*/.so/')"
core_stem="$(basename "${core_library}" | sed -E 's/\.so\..*/.so/')"
ln -sfn "$(basename "${wand_library}")" "${lib_dir}/${wand_stem}"
ln -sfn "$(basename "${core_library}")" "${lib_dir}/${core_stem}"
ln -sfn "${MULTIARCH}/${wand_stem}" "${RUNTIME_ROOT}/usr/lib/${wand_stem}"
ln -sfn "${MULTIARCH}/${core_stem}" "${RUNTIME_ROOT}/usr/lib/${core_stem}"

echo "ImageMagick user runtime installed under ${RUNTIME_ROOT}"
echo "Run: source environment/activate.sh"
