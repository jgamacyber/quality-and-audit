#!/bin/bash
# Reconstrói as imagens do testbed sem registro externo: pacotes do archive.ubuntu.com -> debootstrap DENTRO de um
# container busybox -> docker import -> Dockerfile.host (CIS L1 do SSG). Requer dockerd local e debootstrap no host.
set -euo pipefail
cd "$(dirname "$0")"
B=build; mkdir -p $B
PKGS=openssh-server,sudo,cron,rsyslog,procps,iproute2,login,passwd,libpam-modules,libpam-pwquality,auditd,ca-certificates,kmod,systemd-sysv
[ -f $B/busybox ] || { echo "coloque o busybox estático (pacote busybox-static) em testbed/build/busybox"; exit 1; }
cp -r /usr/share/debootstrap $B/debootstrap-share; cp /usr/sbin/debootstrap $B/debootstrap-bin
ln -sf gutsy $B/debootstrap-share/scripts/jammy; ln -sf gutsy $B/debootstrap-share/scripts/focal
cp bootstrap/Dockerfile.stage1 bootstrap/boot.sh $B/
docker build -q -f $B/Dockerfile.stage1 -t crossmap/bootstrap:1 $B
for spec in "jammy u2204" "focal u2004"; do set -- $spec
  debootstrap --variant=minbase --include=$PKGS --make-tarball=$B/$1-debs.tgz $1 $B/tmp-$1 http://archive.ubuntu.com/ubuntu
  # recomprime os .deb em xz simples (o busybox não lê zstd); ver bootstrap/rezip.sh
  rm -rf $B/x-$1 && mkdir -p $B/x-$1 && python3 -c "import tarfile,sys; t=tarfile.open(sys.argv[1]); [t.extract(m,sys.argv[2],filter='data') for m in t.getmembers() if m.isfile()]" $B/$1-debs.tgz $B/x-$1
  find $B/x-$1 -name '*.deb' -print0 | xargs -0 -n 20 bootstrap/rezip.sh
  tar czf $B/$1-debs-xz.tgz -C $B/x-$1 .
  docker rm -f boot-$1 >/dev/null 2>&1 || true
  docker run --name boot-$1 --privileged --network none -e PKGS=$PKGS -v $PWD/$B/$1-debs-xz.tgz:/debs.tgz:ro \
    -v $PWD/$B/boot.sh:/boot.sh:ro crossmap/bootstrap:1 sh /boot.sh $1
  docker commit boot-$1 crossmap/boot-$1:tmp >/dev/null
  docker run --rm --network none crossmap/boot-$1:tmp tar -C /target -cf - . | docker import -c 'CMD ["/bin/bash"]' - crossmap/$2:base
  docker rm -f boot-$1; docker rmi crossmap/boot-$1:tmp
done
for spec in "u2204 jammy ssg-ubuntu2204-ds.xml generic lnx-u2204" "u2004 focal ssg-ubuntu2004-ds.xml generic lnx-u2004" \
            "u2204 jammy ssg-ubuntu2204-ds.xml ctl hpc-ctl" "u2204 jammy ssg-ubuntu2204-ds.xml node hpc-node"; do set -- $spec
  docker build -q -f Dockerfile.host --network none --build-arg BASE=crossmap/$1:base --build-arg REL=$2 \
    --build-arg DS=$3 --build-arg ROLE=$4 -t crossmap/tb-$5:1 .
done
