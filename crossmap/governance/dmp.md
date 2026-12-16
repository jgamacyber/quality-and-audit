# Plano de gestão de dados

| Conjunto | Origem | Acesso | Onde fica | Retenção |
| --- | --- | --- | --- | --- |
| Guias brutos (HTML) | quality-and-audit, commit fixado | Público | Baixados por `make data`; checksums em `data/raw/CHECKSUMS.sha256` | Permanente (commit público) |
| Requisitos e arestas extraídos | Gerados por `make data` | Público | `data/interim/` (regenerável; não versionado) | Regenerável |
| Benchmark (pares rotulados, splits) | Fase 2 | Público, sem texto ISO/COSO literal | `data/processed/`, `data/splits/` via DVC; release no Zenodo | Permanente (DOI) |
| Rótulos brutos dos auditores | Fase 2 | Restrito até a adjudicação; depois público e anonimizado | Armazenamento institucional | 5 anos (brutos) |
| Cache de respostas de LLM | Fases 3–5 | Público | `cache/llm/` via DVC; release no Zenodo | Permanente |
| Artefatos do testbed | Fase 5, ambiente sintético | Público (não há dado real) | `testbed/`, `results/` | Permanente |
| Dados do estudo com auditores | Fase 6 | Brutos restritos; anonimizados públicos | Armazenamento institucional; `study/dados_anonimizados.csv` | 5 anos (brutos), conforme TCLE |

**Regras:**
1. Nenhum dado de sistema real de qualquer organização, incluindo o Exército, entra no projeto sem autorização formal escrita.
2. Nenhuma evidência ou configuração é enviada a API externa de LLM; só modelos locais.
3. Todo arquivo público passa pela checagem de texto ISO/COSO literal antes do release.
