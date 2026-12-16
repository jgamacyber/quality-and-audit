# Pré-registro — crossmap-eaai (formato OSF)

**Versão:** 1.1, 12/12/2026 (1.0 → 1.1: gabarito oficial sem tipo de relação; ver seção 2). **Status:** rascunho para congelar; o hash SHA-256 deste arquivo vai para o STATE.md ao congelar. Mudanças posteriores entram como desvios numerados (D1, D2...) no STATE.md e no artigo.

**Título:** Cycle-consistent conformal mapping of security standards with cost-aware human deferral and automated evidence verification.
**Autores:** Rômulo Ferreira dos Santos; Jaime (@jgamacyber).

## 1. Perguntas e hipóteses

| Id | Hipótese | Unidade de análise | Métrica primária | Teste e critério de sucesso |
| --- | --- | --- | --- | --- |
| H1 | Conjuntos conformes atingem a cobertura nominal em normas não vistas | requisito × norma de teste (leave-one-framework-out e zero-shot) | cobertura empírica e tamanho médio do conjunto, para α ∈ {0,05; 0,10; 0,20} | Sucesso se a cobertura agregada ≥ 1 − α − 0,02 e se a cobertura ≥ 1 − α − 0,02 em pelo menos 80% das normas de teste; IC 95% de Clopper–Pearson reportado por norma. Eficiência: conjunto menor que o do baseline top-k com cobertura igualada (Wilcoxon pareado por requisito). |
| H2 | A reconciliação com consistência de ciclo melhora o mapeamento em normas sem crosswalk | norma de teste × seed | F1 micro de relevância (gabarito oficial) e F1 macro por tipo de relação (zero-shot rotulado), mais MAP@10 | Wilcoxon pareado (com vs. sem M2), bilateral, Holm entre as 2 métricas, α = 0,05. Sucesso se as duas forem significativas a favor de M2. |
| H3 | A abstenção por custo reduz o custo esperado da auditoria | requisito, grade de razões de custo | custo esperado por requisito; AURC | Comparadores: limiar fixo, confiança máxima, learning-to-defer e revisão humana integral. Sucesso se M3 tiver o menor custo em pelo menos 70% das células da grade e for significativamente menor que o melhor comparador na célula central (c_FN/c_rev = 5, c_FP/c_rev = 2), por bootstrap pareado (10.000 reamostras, IC 95% da diferença excluindo zero). |
| H4 | A verificação de evidência por LLM se aproxima do OpenSCAP nos controles com regra automatizável | controle × host × prevalência | MCC | Sucesso se o MCC agregado nos controles com regra SCAP ≥ 0,80, com limite inferior do IC 95% (bootstrap por host) ≥ 0,70. Secundário: MCC por prevalência (10%, 30%, 50%); desempenho nos controles não automatizáveis é exploratório. |
| H5 | Auditores com a ferramenta são mais rápidos sem perder acurácia | participante × item | log do tempo por requisito; acurácia | Tempo: modelo de efeitos mistos (participante e item aleatórios; condição, ordem e período fixos), teste bilateral α = 0,05; critério prático: redução estimada ≥ 30%. Robustez: troca de sinal sobre médias por participante. Acurácia: não inferioridade com margem de −5 pontos percentuais (IC 95% unilateral). |

Cada hipótese é uma família separada; dentro de cada família, Holm. Os resultados exploratórios são rotulados como tais.

## 2. Dados

- **Corpus:** 533 requisitos de 14 normas do repositório quality-and-audit, commit `0180e11a`, mais textos oficiais NIST e identificadores ISO/COSO/CIS (Fase 2).
- **Gabarito oficial (revisto na Fase 2, antes do congelamento):** 6 fontes do NIST (`data/raw/MANIFEST_external.csv`), com 350 pares estritos entre requisitos do corpus em 5 pares de normas. Essas fontes indicam só a existência da ligação ("related"), sem o tipo OLIR. Por isso: (a) no gabarito oficial, H1–H3 usam relevância binária (relacionado vs. não relacionado); (b) relações tipadas (equal to, subset of, superset of, intersects with, not related to, conforme o NIST IR 8278Ar1) são avaliadas só no split temporal CSF 1.1→2.0 (equal/subset) e no conjunto zero-shot rotulado por humanos.
- **Gabarito zero-shot:** ISO/IEC 27090:2026, NIST SP 800-223 e SP 800-234, rotulados por 3 auditores com adjudicação; concordância mínima α de Krippendorff ≥ 0,67 por tipo de relação. Se não for atingida: revisar o guia e repetir; se persistir, agregar em três classes (equivalente/contém, intersecta, não relacionado) e registrar desvio.
- **Mapeamentos indicativos do repositório:** baseline B0 e fonte de candidatos. Nunca entram no gabarito.
- **Splits:** leave-one-framework-out, temporal (versões antigas → novas) e zero-shot, gerados por seed e congelados em `data/splits/` antes da Fase 3. Calibração conformal em partição separada do teste.

## 3. Variáveis manipuladas e medidas

- **Fases 3–4:** modelo de base (≥ 3 LLMs abertos de famílias distintas), presença de cada componente (M1, M2, M3), α conformal e razões de custo.
- **Fase 5:** prevalência de falhas injetadas (10%, 30%, 50%), sistema verificador (OpenSCAP, LLM, híbrido).
- **Fase 6:** condição (manual vs. ferramenta), ordem (AB/BA), conjunto de itens (A/B).

## 4. Tamanho amostral

- **Estudo com auditores (H5):** meta de 12 participantes, mínimo de 10, parada em 12. Justificativa por simulação (`make prereg`, `results/phase1_power_h5.csv`): com 20 itens por condição e variâncias supostas em log-escala (participante 0,35; item 0,30; resíduo 0,45), o teste de troca de sinal tem poder 0,95 para redução de 20% com n = 10, e 0,88 para redução de 15% com n = 12. Para o critério prático de 30%, n = 8 já dá poder de 0,996. As variâncias serão reestimadas no piloto; se o poder recalculado para 20% ficar abaixo de 0,80 com n = 12, o n é aumentado antes da coleta principal e isso é registrado como desvio.
- **Testbed (H4):** pelo menos 30 hosts por prevalência e pelo menos 40 controles com regra SCAP; ajustado após o catálogo de falhas da Fase 5, antes de rodar o teste.
- **Experimentos de ML (H1–H3):** 5 seeds por configuração.

## 5. Exclusões definidas a priori

- Participante que errar mais de 50% dos itens de checagem de atenção (itens com resposta inequívoca): excluído e substituído, até o limite de 12.
- Tempo por item acima de 3 desvios absolutos medianos em log-escala: mantido na análise principal; análise de sensibilidade sem esses itens.
- Pares de gabarito sem adjudicação: excluídos de todas as análises, com contagem reportada.
- Falha de geração do LLM (saída fora do esquema após 2 tentativas): conta como erro, não é descartada.

## 6. Regras contra ajuste no teste

1. Hiperparâmetros e configurações escolhidos só na validação; configs congeladas com hash no STATE.md antes do teste.
2. O teste roda uma vez por configuração congelada. Nova rodada só para corrigir bug, documentado como desvio, com os dois resultados relatados.
3. Prompts versionados em `prompts/`; nenhum prompt é alterado depois de ver resultados de teste.

## 7. Análises exploratórias (não confirmatórias)

Desempenho por par de idiomas (pt-BR × en), por tipo de relação, por norma; sensibilidade a paráfrases do prompt; excesso de confiança dos auditores (aceitação de sugestões erradas); custo energético por requisito; análise qualitativa de 100 erros.

## 8. Itens a resolver antes de congelar

- [ ] Confirmar com o CEP os instrumentos e o TCLE (afeta as seções 3 e 5).
- [ ] Fechar a lista de LLMs e seus checkpoints (Fase 3, sem olhar o teste).
- [ ] Busca completa em bases indexadas (se surgir trabalho que cubra parte da combinação, rever as hipóteses antes de congelar).
- [ ] Registrar no OSF (osf.io) e anotar o DOI do registro aqui.


## Desvio D4 (2026-12-13, decisão dos autores, antes de qualquer coleta com pessoas)
H5 e o estudo com auditores (Fase 6, contribuição C6) saem do escopo: sem submissão ao CEP, um estudo que mede
tempo, acurácia e confiança de participantes identificáveis não se enquadra na dispensa da Resolução CNS 510/2016.
Em seu lugar, avaliação por especialistas das saídas do sistema (annotation/avaliacao_especialistas.md), sem dados
pessoais e sem medida de desempenho humano. H1–H4 e suas análises não mudam. O artigo relata C1–C5 e a remoção da H5.
