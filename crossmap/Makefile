# Um alvo por etapa. `make all` reproduz o artigo a partir do cache versionado.
PY ?= .venv/bin/python
.PHONY: setup data inventory prereg test baselines method evidence stats figures paper all clean

setup:            ## cria o ambiente a partir do lock
	uv venv -p 3.13 .venv && uv pip sync requirements.lock && uv pip install -e . --no-deps

data:             ## Fases 0 e 2: corpus, inventário, gabarito oficial, textos oficiais, splits e candidatos
	$(PY) -m crossmap.data.fetch
	$(PY) -m crossmap.data.parse_guides
	$(PY) -m crossmap.data.graph_stats
	$(PY) -W ignore -m crossmap.data.gold
	$(PY) -m crossmap.data.gold_corpus
	$(PY) -W ignore -m crossmap.data.official_texts
	$(PY) -m crossmap.data.splits
	$(PY) -m crossmap.data.temporal

inventory: data   ## mantido por compatibilidade (o inventário agora roda dentro de `make data`)

prereg:           ## Fase 1: análise de poder do estudo com auditores (H5)
	$(PY) -m crossmap.stats.power_h5

test:             ## testes unitários e de integridade
	$(PY) -m pytest

baselines:        ## Fase 3: baselines de CPU (B0, BM25, TF-IDF) e avaliação LOPO de tudo em results/preds/
	$(PY) -m crossmap.baselines.lexical
	$(PY) -m crossmap.eval.run_eval
	$(PY) -m crossmap.eval.compare

method:           ## Fase 4: M1, M3 e M2 (validação já congelada em configs/method/*.frozen.json) + ablação
	$(PY) -m crossmap.method.run_m1 --stage test
	$(PY) -m crossmap.method.run_m3 --stage test
	$(PY) -m crossmap.method.run_m2 --stage test
	$(PY) -m crossmap.method.ablation

evidence:         ## Fase 5: imagens (testbed/bootstrap), injeção + OpenSCAP + artefatos, métricas (juiz LLM: GPU, ver notebooks/)
	bash testbed/build_images.sh
	$(PY) -m crossmap.evidence.testbed
	$(PY) -m crossmap.evidence.evaluate

stats:            ## Fase 7: hipóteses, Friedman/Nemenyi, erros, robustez e custo (só results/)
	$(PY) -m crossmap.evidence.evaluate
	$(PY) -m crossmap.stats.hypotheses
	$(PY) -m crossmap.stats.friedman
	$(PY) -m crossmap.stats.errors
	$(PY) -m crossmap.stats.robustness

figures:          ## Fase 7: figuras (figures/*.pdf) e tabelas LaTeX (paper/tables/*.tex)
	$(PY) -m crossmap.figures.make_figures
	$(PY) -m crossmap.tables.make_tables

paper:            ## Fase 8
	@echo "Fase 8 ainda não iniciada"; exit 1

all: data prereg baselines test

clean:
	rm -rf data/interim/* results/phase0_*
