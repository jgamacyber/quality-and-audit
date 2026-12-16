# CrossMap: replication package

Code, data splits, prompts, cached model outputs and results for the article
*Conformal crosswalks between security standards: coverage guarantees, cost-aware deferral and evidence verification
with local language models* (submitted to *Engineering Applications of Artificial Intelligence*).

Authors: Rômulo Ferreira dos Santos, Jaime de Melo Gama da Silva, Beatriz Chieffi Failla D'Addea,
Pietro Giacomin Conte, Tarik César Oliveira e Alves (Brazilian Laboratory for Intelligent Systems, BLIS-Cyber).

This folder lives inside the `jgamacyber/quality-and-audit` repository, whose audit guides (repository root, MIT)
are the source of the 533 audit requirements. Most project notes and logs are in Portuguese; code, figures and
results are language-neutral.

## Reproduce

Requirements: `uv`, `git`, `make`, `pdftotext` (poppler-utils), or Docker. GPU stages (language-model ranking and
the evidence judge) ran on one NVIDIA T4 in Google Colab; their outputs are cached in `results/`, so every number in
the article can be recomputed on a CPU without rerunning the models.

```bash
make setup       # environment from requirements.lock
make data        # corpus, official NIST ground truth, splits (Phases 0 and 2)
make baselines   # CPU baselines and leave-one-pair-out evaluation of every cached ranking
make method      # M1 (conformal sets), M2 (cycle consistency), M3 (deferral) and the ablation, from frozen configs
make stats       # hypotheses H1-H4, Friedman/Nemenyi, error analysis, robustness and cost
make figures     # figures/*.pdf and LaTeX tables
make test        # unit and integrity tests, including the check of every number cited in the article
```

| Stage | Command | Main outputs |
| --- | --- | --- |
| Corpus (533 requirements, 14 standards) | `make data` | `data/interim/requirements.csv` |
| Official ground truth (NIST crosswalks) and splits | `make data` | `data/processed/gold_pairs*.csv`, `data/splits/*` |
| Ranking baselines B0-B7 | `make baselines`; GPU: `notebooks/phase3_colab_t4.ipynb` | `results/preds/*.csv`, `results/baselines_summary.csv` |
| M1, M2, M3 and ablation | `make method` | `results/h1.csv`, `results/h2.csv`, `results/h3.csv`, `results/ablation.csv` |
| Evidence testbed (60 instances, 1,860 checks) | `make evidence` | `data/evidence/instances.jsonl`, `results/evidence*.csv` |
| Statistics and robustness | `make stats` | `results/hypotheses.csv`, `results/stats_*.csv` |
| Temporal split and zero-shot standards (D9) | `python -m crossmap.data.temporal`; GPU: `notebooks/colab_9_shift_cell.py`; `python -m crossmap.stats.shift --stage analyze` | `results/shift_*.csv` |
| Expert assessment (materials and analysis) | `python -m crossmap.experts.kit` / `.analyze` | `annotation/kit/`; after the assessment, `results/expert_eval.csv` |
| Literature search log | - | `lit/log_buscas.csv`, `lit/protocolo_prisma.md` |

Pre-specification: `prereg/` holds the protocol and its dated addenda; `configs/**/*.frozen.json` hold the SHA-256 of
each configuration frozen before the test run. Deviations D1-D8 are listed in the
article's appendix.

## What is not redistributed

- Texts of ISO/IEC, COSO and CIS standards: requirements are referenced by identifier only. NIST publications used as
  ground truth are public and listed with checksums in `data/raw/MANIFEST_external.csv`.
- Ubuntu package archives for the testbed images (`testbed/debs/`): rebuilt by `testbed/build_images.sh`.
- The keys of the expert assessment (`annotation/kit/key.csv` and `annotation/candidates_zeroshot_key.csv`) until the assessment is complete, to keep it blind. Until then, `tests/test_gold.py::test_annotation_files_consistent` and `python -m crossmap.experts.kit` cannot run; both files will be released in v1.1.0.

## Use of generative AI

The experiment code, analyses and plotting scripts were developed with the assistance of Claude (Anthropic) under
the authors' supervision; see the article's declaration. The language models evaluated in the study are distinct
from this assistant.

## Funding

This study was financed in part by the Coordenação de Aperfeiçoamento de Pessoal de Nível Superior, Brasil (CAPES),
through a doctoral scholarship to Rômulo Ferreira dos Santos (grant 88887.397546/2026-00).

## License

Code, derived data and results: MIT, the license of the repository (`LICENSE` at the root). Third-party material keeps
its own license (NIST publications are public domain; the audit guides are MIT).
