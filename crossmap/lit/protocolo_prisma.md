# Protocolo de revisão sistemática (PRISMA 2020) — Fase 1

**Pergunta:** existe trabalho que mapeie requisitos entre normas de segurança com (a) garantia estatística sobre os conjuntos de mapeamentos, (b) consistência entre caminhos de mapeamento, (c) encaminhamento ao especialista por custo, (d) verificação de evidência técnica com gabarito objetivo e (e) avaliação com auditores?

## Situação desta versão

Esta versão é uma **revisão rápida estruturada**, feita por busca na web e leitura das fontes primárias encontradas, com 39 trabalhos extraídos (33 na Fase 1 e 6 acrescentados na auditoria pré-Fase 2). Ela não substitui a busca nas bases indexadas: este ambiente não tem acesso a Scopus nem a Web of Science. A busca completa deve ser feita com as strings de `lit/strings.txt`, pelo Portal de Periódicos da CAPES, e registrada em `lit/log_buscas.csv` antes da submissão. O fluxograma abaixo tem campos para isso.

## Critérios

| | Inclusão | Exclusão |
| --- | --- | --- |
| Tema | Mapeamento/alinhamento entre normas, controles ou ontologias com NLP/LLM; conformidade ou auditoria com LLM; incerteza/abstenção em mapeamento; consistência entre alinhamentos; verificação de evidência; viés de automação com especialistas | Ferramentas comerciais sem descrição de método; textos de opinião sem avaliação |
| Período | 2019–2026 (trabalhos fundacionais anteriores entram por snowballing, marcados como "fundacional") | — |
| Tipo | Artigos revisados, anais, preprints (marcados como tal), teses | Resumos sem texto completo |
| Idioma | Inglês ou português | Outros |

## Extração

Campos em `lit/extracao.csv`: id, referência, ano, tipo (revisado/preprint/tese/repositório), tarefa, normas/domínio, dados, avaliação, e as colunas booleanas C1–C6 (benchmark aberto de mapeamento; garantia conformal; consistência entre caminhos; abstenção por custo; verificação de evidência técnica; estudo com especialistas), mais relevância e status de verificação.

## Fluxograma PRISMA (preencher na busca completa)

| Etapa | Revisão rápida (esta versão) | Busca completa |
| --- | --- | --- |
| Registros identificados nas bases | n/a (busca na web, 14 consultas) | ___ |
| Registros de outras fontes (snowballing, anais) | 39 extraídos | ___ |
| Duplicatas removidas | — | ___ |
| Registros triados por título e resumo | 39 | ___ |
| Textos completos avaliados | 39 (25 verificados na fonte primária, 12 parcialmente, 2 só de segunda mão) | ___ |
| Incluídos na síntese | 39 | ___ |

## Ameaças à validade da revisão rápida
- Cobertura incompleta das bases pagas; risco de perder artigos de periódico sem preprint.
- Viés de recência dos mecanismos de busca.
- Dois trabalhos (R10–R11) só foram vistos de segunda mão; R09 teve os metadados confirmados, mas o texto completo ainda não foi lido (lista de trabalhos relacionados do ReCon) e estão marcados [VERIFICAR] na extração.

- A auditoria pré-Fase 2 achou 6 trabalhos relevantes que a primeira rodada não pegou (R34–R39). Isso confirma que a busca completa nas bases indexadas é necessária antes da Fase 4.


## Desvio D7 (2026-12-13)
A busca completa no Scopus foi executada (contagens em `log_buscas.csv`). Os blocos B–E, amplos demais para triagem integral, foram triados por interseções focadas (S2–S5); S3 e S4 foram refinadas uma vez por ruído lexical. O bloco F não foi triado porque a H5 foi retirada (D4).


## Fluxo PRISMA (busca completa, 2026-12-13)

| Etapa | Registros |
| --- | --- |
| Identificados — revisão rápida na web (Fase 1) | 39 incluídos |
| Identificados — Scopus (consultas focadas S1–S5, versões finais; v1 de S3/S4 parcialmente lidas) | 925 títulos lidos |
| Identificados — Web of Science (5 consultas; 332 registros) | 165 títulos lidos |
| Identificados — IEEE Xplore (S1) | 93 títulos lidos |
| Identificados — arXiv (5 consultas; 490 registros) | 253 títulos lidos |
| Não consultada — ACM DL (bloqueio anti-robô) | — |
| Títulos lidos (com duplicados entre bases) | 1.436 |
| Selecionados pelo título (únicos, "incluir" + "talvez") | 88 (52 + 36) |
| Resumos lidos ("incluir" do título + itens "talvez" do arXiv) | 55 |
| Excluídos no resumo | 5 (2 fora de escopo, 1 proposta sem resultados, 2 "talvez" sem informação suficiente) |
| Incluídos novos | 50 (1 já estava na revisão rápida) → R40–R88 |
| **Corpus final** | **88 trabalhos (R01–R88)** |

Limitações: triagem por um só revisor (Claude), sem dupla checagem independente; títulos "talvez" não incluídos no resumo não foram lidos; parte das listas longas (S3 v1, S4 v1, arXiv conformal) só teve os 200 registros mais recentes triados.
