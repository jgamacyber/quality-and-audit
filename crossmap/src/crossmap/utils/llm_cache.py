"""Cache determinístico de respostas de LLM em JSONL.

A chave é o SHA-256 de (modelo, revisão do checkpoint, prompt, parâmetros de geração).
Com o cache versionado, `make all` reproduz todos os resultados sem rodar os modelos.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable


def cache_key(model: str, revision: str, prompt: str, params: dict[str, Any]) -> str:
    payload = json.dumps(
        {"model": model, "revision": revision, "prompt": prompt, "params": params},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMCache:
    """Um arquivo JSONL por modelo+revisão; leitura completa na abertura, escrita em append."""

    def __init__(self, directory: str | Path, model: str, revision: str):
        if not revision:
            raise ValueError("revision é obrigatória: registre o hash exato do checkpoint")
        self.model, self.revision = model, revision
        safe = model.replace("/", "__")
        self.path = Path(directory) / f"{safe}@{revision[:12]}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._store: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    self._store[rec["key"]] = rec

    def get_or_call(
        self, prompt: str, params: dict[str, Any], call: Callable[[str, dict[str, Any]], str]
    ) -> str:
        key = cache_key(self.model, self.revision, prompt, params)
        if key in self._store:
            return self._store[key]["response"]
        response = call(prompt, params)
        rec = {"key": key, "model": self.model, "revision": self.revision,
               "params": params, "prompt": prompt, "response": response}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._store[key] = rec
        return response

    def lookup(self, prompt: str, params: dict[str, Any]) -> str | None:
        rec = self._store.get(cache_key(self.model, self.revision, prompt, params))
        return rec["response"] if rec else None

    def store_many(self, items: list[tuple[str, dict[str, Any], str]]) -> None:
        """Grava várias respostas de uma vez (um flush por lote: retomável se a sessão cair)."""
        with self.path.open("a", encoding="utf-8") as fh:
            for prompt, params, response in items:
                key = cache_key(self.model, self.revision, prompt, params)
                rec = {"key": key, "model": self.model, "revision": self.revision,
                       "params": params, "prompt": prompt, "response": response}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._store[key] = rec
            fh.flush()

    def __len__(self) -> int:
        return len(self._store)
