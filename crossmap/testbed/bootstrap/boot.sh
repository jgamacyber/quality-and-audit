#!/bin/sh
# roda DENTRO do container de bootstrap (links absolutos resolvem no rootfs do container, nunca no host)
set -e
export DEBIAN_FRONTEND=noninteractive DEBCONF_NONINTERACTIVE_SEEN=true LANG=C
R=$1
mkdir -p /debs && cd /debs && tar xzf /debs.tgz
for p in libc6 libcrypt1 perl-base; do f=$(ls var/cache/apt/archives/${p}_*.deb | head -1); dpkg-deb -x "$f" /; done
debootstrap --extractor=ar --arch=amd64 --foreign --variant=minbase --include="$PKGS" --unpack-tarball=/debs.tgz "$R" /target \
  http://archive.ubuntu.com/ubuntu > /tmp/log1 2>&1 || { tail -5 /tmp/log1; exit 1; }
cp /target/usr/share/base-passwd/passwd.master /target/etc/passwd
cp /target/usr/share/base-passwd/group.master /target/etc/group
echo http://archive.ubuntu.com/ubuntu > /target/debootstrap/mirror
mount -t proc proc /target/proc
chroot /target /debootstrap/debootstrap --second-stage > /tmp/log2 2>&1 || { tail -8 /tmp/log2; grep -v URL: /target/debootstrap/debootstrap.log | tail -20; exit 1; }
umount /target/proc 2>/dev/null || true
tail -2 /tmp/log2
