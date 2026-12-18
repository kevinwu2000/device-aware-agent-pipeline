#!/usr/bin/env bash
# Run in a fresh scratch directory on the Ubuntu 24.04 NUC (x86-64).
set -euo pipefail
: "${T:?Set T to an empty project-local tools directory}"
mkdir -p "$T"/{lib,tmp,config}
cd "$T"
export TMPDIR="$T/tmp" XDG_CACHE_HOME="$T/cache" HOME="$T"
python -m pip install --target "$T/lib" --no-deps pyopencl==2026.1.5 pytools==2026.1.1 \
    siphash24==1.9 platformdirs==4.15.1 typing_extensions==4.16.0
curl -fsSL --retry 2 https://apt.repos.intel.com/oneapi/pool/main/intel-oneapi-vtune-2026.7.0-46_amd64.deb -o vtune.deb
echo "b1ef359201288419036ec65a77322164bca9778b0df690cce7d74efa3ba97f84  vtune.deb" | sha256sum -c -
dpkg-deb -x vtune.deb vt
apt-get download libdrm-dev
dpkg-deb -x libdrm-dev*.deb drm
ln -s /usr/lib/x86_64-linux-gnu/libdrm.so.2 "$T/lib/libdrm.so"
export LIBRARY_PATH="$T/lib" CPLUS_INCLUDE_PATH="$T/drm/usr/include:$T/drm/usr/include/libdrm"
for project in metrics-discovery metrics-library; do
    revision=bd0a8f79afcc421833114f8cc895ff81b0629036
    if [ "$project" = metrics-library ]; then revision=1b83c3ae7fc9e8442a1da06b8e8f955c5a9b4d60; fi
    git clone "https://github.com/intel/$project.git"
    git -C "$project" checkout --detach "$revision"
    cmake -S "$project" -B "$project/build" -Dlibdrm=/usr/lib/x86_64-linux-gnu/libdrm.so.2
    cmake --build "$project/build" -j4
done
