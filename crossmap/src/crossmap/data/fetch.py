"""Baixa os guias do repositório do coautor no commit fixado e registra checksums.

Uso: python -m crossmap.data.fetch
Gera data/raw/quality-and-audit/<commit>/*.html e data/raw/CHECKSUMS.sha256.
Se os arquivos já existirem e os checksums baterem, não baixa de novo.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from crossmap.config import load_config, resolve


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_oscal(cfg) -> None:
    """Catálogo OSCAL da SP 800-53 fixado num commit do usnistgov/oscal-content."""
    import urllib.request
    raw = resolve(cfg, "raw")
    o = cfg["oscal_80053"]
    dest = raw / o["path"]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(o["url"], timeout=120) as r:
            dest.write_bytes(r.read())
    h = sha256(dest)
    if h != o.get("sha256", h):
        raise SystemExit(f"[fetch] checksum do OSCAL divergente: {h}")
    print(f"[fetch] OSCAL SP 800-53 {o['release']} ok ({h[:16]})")


def main() -> int:
    cfg = load_config()
    fetch_oscal(cfg)
    src = cfg["source"]
    raw = resolve(cfg, "raw")
    dest = raw / "quality-and-audit" / src["commit"]
    checks = raw / "CHECKSUMS.sha256"

    if dest.exists() and checks.exists():
        expected = dict(line.split("  ", 1)[::-1] for line in checks.read_text().splitlines() if line)
        ok = all(sha256(raw / rel) == h for rel, h in expected.items())
        if ok:
            print(f"[fetch] cache válido em {dest}")
            return 0
        print("[fetch] checksum divergente; baixando de novo", file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--quiet", src["repo_url"], tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "--quiet", src["commit"]], check=True)
        dest.mkdir(parents=True, exist_ok=True)
        files = sorted(Path(tmp).glob(src["guides_glob"]))
        for f in files:
            shutil.copy2(f, dest / f.name)
        shutil.copy2(Path(tmp) / "LICENSE", dest / "LICENSE")

    lines = [f"{sha256(p)}  {p.relative_to(raw)}" for p in sorted(dest.iterdir())]
    checks.write_text("\n".join(lines) + "\n")
    print(f"[fetch] {len(lines)} arquivos em {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
