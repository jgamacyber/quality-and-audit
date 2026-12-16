# Matriz de lacunas e teste do delta — Fase 1

**Conclusão (atualizada na auditoria pré-Fase 2):** nenhum dos 39 trabalhos extraídos cobre mais de 2 das 6 contribuições pretendidas, e nenhum combina garantia conformal, consistência entre caminhos e encaminhamento por custo (C2+C3+C4) em mapeamento entre normas de segurança. A lacuna da combinação está confirmada na revisão rápida. Duas contribuições isoladas, porém, já têm base teórica conhecida e precisam ser reposicionadas: a composição de relações tipadas (C3) vem da álgebra de alinhamentos de Euzenat (2008), e conformal com encaminhamento ao humano (C2+C4) já foi proposto de forma genérica (R26, R36), inclusive com estudos em que humanos usam conjuntos conformes (R37, R38).

## Matriz (trabalhos com pelo menos uma marca ou relevância alta)

| Id | Trabalho (ano) | C1 benchmark | C2 conformal | C3 consistência | C4 abstenção/custo | C5 evidência técnica | C6 especialistas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R01 | ReCon (2026) | — | — | — | — | — | — |
| R02 | TrustBench (2026) | — | — | — | — | parcial (evidência sintética, sem gabarito objetivo) | — |
| R05 | CSA, validação de mapeamentos (2026) | — | — | ideia, sem método | — | — | — |
| R07 | McIntosh et al. (2024) | — | — | — | — | — | sim (validação qualitativa) |
| R13 | LLMs como oráculos na OAEI (2025) | — | — | — | sim, sentido inverso, sem garantia | — | — |
| R16 | OAEI-LLM (2024) | sim (ontologias, não normas) | — | — | — | — | — |
| R17 | Conformal Risk Control (2024) | — | sim (geral) | — | — | — | — |
| R19 | Conformal em KGE (2024) | — | sim (grafos) | — | — | — | — |
| R20–R21 | Sincronização de permutações (2013, 2019) | — | — | sim (um-para-um) | — | — | — |
| R22–R23 | Álgebra e composição de alinhamentos (2006, 2008) | — | — | sim (relações tipadas, sem aprendizado nem garantia) | — | — | — |
| R25 | Learning to defer (2020) | — | — | — | sim (geral) | — | — |
| R26 | Conformal validation (2025) | — | sim | — | sim (genérico) | — | — |
| R27 | NIST OLIR (2024) | gabarito oficial, não benchmark de ML | — | — | — | — | — |
| R28 | LLM para controles CIS (2024) | — | — | — | — | sim (a verificar se há gabarito objetivo) | — |
| R34 | PROPARAG (2026): políticas vs. 1.007 controles da SP 800-53 | — | — | — | — | — | — |
| R36 | Encaminhamento por conformal sem treino (2025) | — | sim | — | sim (genérico) | — | — |
| R37–R38 | Conjuntos conformes com humanos (2022, 2024) | — | sim | — | — | — | sim (outros domínios) |
| R31–R32 | Viés de automação (2024) | — | — | — | — | — | sim (outros domínios) |
| **Este trabalho** | | **sim** | **sim** | **sim** | **sim** | **sim** | **sim** |

## Leitura por contribuição

- **C1, benchmark.** Não há benchmark aberto de mapeamento entre normas de segurança com split zero-shot para normas sem crosswalk publicado. O OLIR fornece gabarito, mas não é benchmark. A Open Security Architecture registrou que o catálogo do NIST não tinha crosswalk OWASP LLM Top 10 → SP 800-53 em 01/11/2026, o que reforça o argumento sobre normas novas.
- **C2, conformal.** Método conhecido (R17–R19, R26). A novidade está na aplicação: relações tipadas, multirrótulo e mudança de norma, que quebra a permutabilidade. Não reivindicar o método.
- **C3, consistência.** A teoria de composição de relações tipadas existe (R22–R23), e a sincronização de ciclos existe para correspondências um-para-um (R20–R21). **Reposicionamento:** C3 passa a ser "reconciliação conjunta, sobre a álgebra de relações do OLIR, de escores aprendidos por LLM, com a consistência de ciclo usada como restrição e como sinal de confiança". O inventário da Fase 0 sustenta a motivação: 15 triângulos fechados contra 172 caminhos abertos, e 39% dos mapeamentos indicativos sem a volta declarada.
- **C4, abstenção por custo.** Encaminhamento genérico existe (R25, R26) e, em alinhamento de ontologias, existe no sentido inverso (R13). A novidade está nos custos assimétricos de auditoria (mapeamento errado aceito vs. controle omitido vs. hora de auditor) e no uso combinado do conjunto conforme e da consistência de ciclo como sinais.
- **C5, evidência técnica.** TrustBench usa evidência documental sintética, sem gabarito objetivo; R28–R29 são exploratórios. Nenhum trabalho usa um testbed com injeção controlada de más configurações e OpenSCAP como gabarito, variando a prevalência.
- **C6, especialistas.** Estudos de viés de automação existem em medicina e em tarefas de lógica (R31–R32), e há evidência de que humanos decidem melhor quando veem conjuntos conformes (R37–R38). Isso fundamenta a condição B da Fase 6. Não foi encontrado estudo com auditores de segurança.

## Teste do delta

Este trabalho permite **mapear uma norma recém-publicada, sem crosswalk oficial, com garantia estatística de que os controles correspondentes estão no conjunto sugerido, encaminhar ao auditor só os casos em que errar custa mais que revisar e verificar a evidência técnica correspondente** — algo que nenhum trabalho anterior faz, nem em parte combinada.

## Riscos para o ineditismo

1. Um artigo de periódico sem preprint, fora do alcance da busca na web, pode cobrir parte da combinação. Mitigação: busca completa em Scopus e WoS antes da Fase 4.
2. A área está muito ativa: ReCon e TrustBench saíram em 2026. Mitigação: repetir os blocos A, B e E a cada 2 meses e registrar em `lit/log_buscas.csv`.
3. Revisores de ontologias podem ver C3 como reaplicação de Euzenat. Mitigação: citar e formalizar a diferença (escores aprendidos, garantia conformal, relações OLIR, avaliação empírica em normas).

## Portão de saída

- [x] Nenhum trabalho encontrado faz a combinação C2+C3+C4 com verificação de evidência (revisão rápida).
- [x] Reposicionamento de C2 e C3 registrado.
- [x] Busca completa em bases indexadas (Scopus, WoS, IEEE Xplore, arXiv; 2026-12-13). ACM DL não consultada (bloqueio anti-robô; decisão do usuário).


## Atualização após a busca completa (2026-12-13; R40–R88)

**Conclusão mantida.** Entre os 49 trabalhos novos, nenhum combina garantia conformal, consistência entre caminhos e encaminhamento por custo em mapeamento entre normas de segurança. A lacuna da combinação se confirma; o campo, porém, está mais povoado do que a revisão rápida indicava, e três trabalhos exigem comparação explícita.

| Contribuição | O que a busca acrescentou | Efeito no posicionamento |
| --- | --- | --- |
| C1 benchmark | Alaidaros (2026): ECC↔ISO 27001, P@1 0,98 por especialistas; Kailash Chandra (2026): 206 políticas × 93 controles ISO 27001, κ = 0,58; Djebbar (2026): 3 normas, F1 0,73; Song (2026): SP 800-53 → AI RMF; Hirschmeier (2025): CCM. Todos avaliam 1–3 normas, sem split por norma inédita. | C1 continua: 14 normas, 5 pares com gabarito oficial e LOPO. Mencionar que P@1 em par único com validação post hoc não é comparável ao nosso P@1 com gabarito OLIR prévio. |
| C2 conformal | Nada em normas de segurança. Mais próximo: RCASR (Wu et al., 2026), controle de risco para escolher provisões regulatórias aplicáveis em fotos de obra; CRC estratificado por papel (Rahman et al., 2026) e Mondrian em conformidade ICAO (Yildirim, 2026) mostram que a cobertura marginal sub-cobre grupos raros. | Reforça o resultado H1 por norma (α = 0,20 falha em AIRMF/ISO 42001/CSF2) e justifica discutir cobertura condicional por norma como trabalho futuro. |
| C3 consistência | Literatura de entity matching: transitividade imposta ad hoc reduz precisão (Baas et al., 2021); TransClean (2025) e GraLMatch (2024) usam consistência transitiva para achar falsos positivos; Okayama (2026) e Ito (2025) usam triângulos inconsistentes para priorizar anotação humana; juízes LLM são não transitivos (Xu et al., 2025). | Nosso achado (ILP piora −0,008; a consistência ajuda como sinal, não como restrição dura) é coerente com Baas et al. Posicionar M2 como sinal de confiança/encaminhamento, na linha de Okayama e Ito, mas com relações tipadas do OLIR. |
| C4 abstenção/custo | L2D em SOC (Jalalvand, 2027); política de deferência por custo esperado com limite conservador (Pham, 2027); encaminhamento auditável com limiares congelados (Kweon, 2026); faixas de confiança heurísticas em mapeamento ISO 27001 (Kailash Chandra, 2026). | M3 fica entre Pham (custo esperado) e Kailash Chandra (confiança sem garantia); a diferença é o custo assimétrico de auditoria e a combinação com conjunto conforme + consistência. |
| C5 evidência | NSCAT (Amjad, 2027): auditoria de firewall com LLM + mapeamento ao SP 800-53; ORACLE-REMEDIATE (CIS Oracle); RMF-GPT (OpenSCAP); Lian (ICSE 2025), CAP, ConfigChecker, MisConfDetect (código de checagem determinística); auditoria híbrida regra+RAG (Herrera Lara, 2027). | Nenhum usa testbed com injeção controlada e OpenSCAP como gabarito para medir o LLM; MisConfDetect e Herrera Lara apoiam nosso resultado de que o caminho determinístico deve conduzir e o LLM complementar. |
| C6 especialistas | Validação de especialistas aparece só como gabarito post hoc (Alaidaros). "Efeito amplificador" (Kekatos et al., 2026): propagação automática entre frameworks replica um erro humano em muitas obrigações. | Motiva a avaliação por especialistas (D4) e a consistência como freio à propagação. |

**Concorrentes a comparar no texto:** Alaidaros (2026), Kailash Chandra (2026), Song (2026), Djebbar (2026), NSCAT (2027). Nenhum tem código/dados abertos indicados no resumo [VERIFICAR no texto completo]; por isso a comparação é qualitativa, não experimental.
