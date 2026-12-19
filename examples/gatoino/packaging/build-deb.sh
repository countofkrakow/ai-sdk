#!/bin/sh
# Packs a finished device build into gatoino_<version>_<arch>.deb: the app,
# its NPU libraries, the model, the systemd service that starts the toy at
# boot and the reset button's service. `make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/ deb` builds
# the app for it (with NPU_RPATH=/usr/lib/gatoino, so the app finds the NPU
# libraries where the package puts them) and then runs this.
# Usage: packaging/build-deb.sh [OUT_DIR]. GATOINO_VERSION sets the version
# (default 1.0). Needs dpkg-dev (dpkg-deb, dpkg-shlibdeps) and binutils.
set -eu

app_dir=$(cd "$(dirname "$0")/.." && pwd)
out_dir=$(mkdir -p "${1:-.}" && cd "${1:-.}" && pwd)
sdk_dir=$(cd "$app_dir/../.." && pwd)
npu_lib_dir="$sdk_dir/viplite-tina/lib/aarch64-none-linux-gnu/v2.0"
model="$sdk_dir/examples/yolov5/model/v3/yolov5.nb"
version=${GATOINO_VERSION:-1.0}
arch=$(dpkg --print-architecture)

cd "$app_dir"
[ -x gatoino ] || { echo "build-deb: no ./gatoino; build it with make deb (see the top of this script)" >&2; exit 1; }
if ! readelf -d gatoino | grep -q '/usr/lib/gatoino'; then
    echo "build-deb: ./gatoino wasn't built with NPU_RPATH=/usr/lib/gatoino; rebuild it (make clean first)" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
pkg="$work/pkg"

install -D -m 0755 gatoino "$pkg/usr/bin/gatoino"
strip --strip-debug "$pkg/usr/bin/gatoino"
install -d "$pkg/usr/lib/gatoino"
install -m 0644 "$npu_lib_dir/libNBGlinker.so" "$npu_lib_dir/libVIPhal.so" "$pkg/usr/lib/gatoino/"
install -D -m 0644 "$model" "$pkg/etc/npu/gatoino/model/yolov5.nb"
install -D -m 0644 system/gatoino.service "$pkg/lib/systemd/system/gatoino.service"
install -D -m 0644 system/gatoino.default "$pkg/etc/default/gatoino"
install -d "$pkg/etc/gatoino" "$pkg/var/lib/gatoino/clips"
# The v5 hat's reset button (SW1: press to reboot, hold to power off). On a
# hat without it the line just reads "not pressed".
install -D -m 0755 system/gatoino-reset-button.py "$pkg/usr/lib/gatoino/gatoino-reset-button.py"
sed 's#/usr/local/bin/gatoino-reset-button.py#/usr/lib/gatoino/gatoino-reset-button.py#' \
    system/gatoino-reset-button.service > "$work/reset.service"
install -D -m 0644 "$work/reset.service" "$pkg/lib/systemd/system/gatoino-reset-button.service"
services="gatoino.service gatoino-reset-button.service"

# Library dependencies, as Debian names them on this release. The NPU
# libraries ship inside the package, so they have no package of their own.
mkdir -p "$work/src/debian"
printf 'Source: gatoino\n\nPackage: gatoino\nArchitecture: any\n' > "$work/src/debian/control"
shlibs=$(cd "$work/src" && dpkg-shlibdeps -O --ignore-missing-info -l"$pkg/usr/lib/gatoino" \
             "$pkg/usr/bin/gatoino" 2>/dev/null | sed -n 's/^shlibs:Depends=//p')
[ -n "$shlibs" ] || { echo "build-deb: dpkg-shlibdeps found no dependencies" >&2; exit 1; }

size_kb=$(du -sk "$pkg" | cut -f1)
# Recommends: what the CSI camera's GStreamer pipeline uses (v4l2src and
# videocrop are in -good; videoscale, videoconvert and appsink in -base).
# Radxa's images ship their own builds of both, with the camera ISP in v4l2src.
mkdir -p "$pkg/DEBIAN"
cat > "$pkg/DEBIAN/control" <<CONTROL
Package: gatoino
Version: $version
Architecture: $arch
Maintainer: Gatoino <noreply@users.noreply.github.com>
Installed-Size: $size_kb
Depends: $shlibs, python3, python3-libgpiod
Recommends: gstreamer1.0-plugins-good, gstreamer1.0-plugins-base
Section: misc
Priority: optional
Homepage: https://github.com/countofkrakow/ai-sdk/tree/main/examples/gatoino
Description: Gatoino laser cat toy for the Radxa Cubie A7Z
 Camera-guided laser toy that plays with a cat on its own: YOLOv5 on the
 A733 NPU finds cats and people, two servos on the Gatoino hat aim the
 laser, and the hat's touchscreen and knob run its menus. Starts at boot
 (systemd service gatoino); options go in /etc/default/gatoino.
CONTROL
echo /etc/default/gatoino > "$pkg/DEBIAN/conffiles"

cat > "$pkg/DEBIAN/postinst" <<POSTINST
#!/bin/sh
set -e
[ "\$1" = configure ] || exit 0
# Enabling works without a running systemd too (an image being built).
for s in $services; do systemctl enable "\$s" >/dev/null 2>&1 || true; done
if [ -d /run/systemd/system ]; then
    systemctl daemon-reload
    # An upgrade restarts a toy that was running; a first install waits for
    # the next boot, so the laser doesn't move while someone is installing.
    if [ -n "\$2" ]; then systemctl try-restart $services || true; fi
fi
if [ -z "\$2" ]; then
    echo "Gatoino starts at the next boot, or now with: sudo systemctl start gatoino"
fi
exit 0
POSTINST

cat > "$pkg/DEBIAN/prerm" <<PRERM
#!/bin/sh
set -e
if [ "\$1" = remove ]; then
    for s in $services; do
        if [ -d /run/systemd/system ]; then systemctl stop "\$s" >/dev/null 2>&1 || true; fi
        systemctl disable "\$s" >/dev/null 2>&1 || true
    done
fi
exit 0
PRERM

cat > "$pkg/DEBIAN/postrm" <<POSTRM
#!/bin/sh
set -e
if [ -d /run/systemd/system ]; then systemctl daemon-reload || true; fi
exit 0
POSTRM
chmod 0755 "$pkg/DEBIAN/postinst" "$pkg/DEBIAN/prerm" "$pkg/DEBIAN/postrm"

deb="$out_dir/gatoino_${version}_${arch}.deb"
dpkg-deb --root-owner-group --build "$pkg" "$deb" >/dev/null
echo "$deb"
