#!/bin/sh
# recomprime control/data de zstd para xz dentro do .deb (só fluxos comprimidos; nada é extraído no host)
set -e
for d in "$@"; do
  w=$(mktemp -d); cp "$d" "$w/x.deb"; cd "$w"; ar x x.deb
  for part in control data; do
    if [ -f $part.tar.zst ]; then zstd -dq --stdout $part.tar.zst | xz -T2 -1 > n.xz; rm $part.tar.zst; mv n.xz $part.tar.xz; elif [ -f $part.tar.xz ]; then xz -dc $part.tar.xz | xz -T2 -1 > n.xz; mv n.xz $part.tar.xz; fi
  done
  rm x.deb; ar rc new.deb debian-binary control.tar.* data.tar.*; cd - >/dev/null; mv "$w/new.deb" "$d"; rm -rf "$w"
done
