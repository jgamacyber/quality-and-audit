# Datasheet — crossmap-bench v0.1 (Fase 2, 12/12/2026)

Formato baseado em Gebru et al., *Datasheets for Datasets*. Os números vêm de `make data` e estão em `results/phase2_*.json`.

## Motivação
- **Para quê:** avaliar sistemas que mapeiam requisitos entre normas de segurança, privacidade, risco e IA, inclusive normas novas sem crosswalk oficial (avaliação zero-shot).
- **Quem criou:** Rômulo Ferreira dos Santos e Jaime (@jgamacyber). O corpus de requisitos vem do repositório quality-and-audit (MIT), do coautor.
- **Financiamento:** [preencher].

## Composição
| Componente | Conteúdo | Tamanho |
| --- | --- | --- |
| Requisitos do corpus | Perguntas de auditoria, critérios e evidências esperadas (pt-BR), 14 normas | 533 |
| Textos oficiais em inglês | SP 800-53 (OSCAL 5.2.0), SP 800-234 (texto base do controle), CSF 2.0, Privacy Framework 1.0, AI RMF 1.0 | 210 itens |
| Gabarito oficial bruto | Arestas extraídas de 6 fontes do NIST, inclusive normas fora do corpus (CSF 1.1) | 3.036 arestas |
| Gabarito no corpus (estrito) | Pares não dirigidos entre requisitos do corpus com ligação oficial | 350 pares em 5 pares de normas |
| Gabarito no corpus (expandido) | Inclui ligações a seções-mãe expandidas para os filhos | 494 pares |
| Consultas com gabarito | (requisito, norma de destino) | 303, média de 2,31 positivos |
| Split temporal | CSF 1.1 → CSF 2.0 com relação tipada (equal/subset) | 154 pares |
| Consultas zero-shot | ISO 27090, SP 800-223 e SP 800-234 contra 3–4 normas cada | 345 |
| Candidatos à rotulagem | Pares zero-shot a rotular por 3 auditores | 1.478 |

**Pares de normas com gabarito oficial:** AI RMF–ISO 42001, CIS v8.1–CSF 2.0, CSF 2.0–ISO 27001, CSF 2.0–SP 800-53, Privacy Framework–SP 800-53.
**Sem gabarito oficial no corpus:** ISO 27005, ISO 31000, COSO ERM, ISO 27701, ISO 27090, SP 800-223, SP 800-234 (exceto o par trivial com a SP 800-53) e ISO 27001–SP 800-53 (crosswalk do NIST existe, mas ainda não foi obtido).

## Coleta
- Corpus: extraído do JSON embutido nos 6 guias HTML do repositório, commit `0180e11a` (05/11/2026).
- Gabarito: arquivos oficiais do NIST obtidos manualmente em 12/12/2026 (checksums em `data/raw/MANIFEST_external.csv`) e catálogo OSCAL fixado no commit `f0de6d8d` do usnistgov/oscal-content.
- Normalização de IDs: zeros à esquerda da SP 800-53 removidos; controles do Anexo A da ISO 27001 com prefixo "A."; Anexo B da FDIS da ISO 42001 mapeado para o Anexo A da versão final.

## Qualidade e problemas conhecidos
- **Relação não tipada no gabarito oficial:** a exportação do CSF 2.0 e o OLIR CSF 1.1→2.0 dizem só que existe ligação ("related"), sem o tipo OLIR. Relações tipadas existem apenas no split temporal e virão dos rótulos humanos.
- **Defeitos nas fontes do NIST** (em `data/interim/gold_quality.json`): 3 referências da SP 800-53 a famílias inteiras, 3 referências vazias e 75 marcações explícitas "None" na exportação do CSF 2.0 (ignoradas); no crosswalk AI RMF→42001, 1 erro de digitação corrigido ("7..2") e 3 pares excluídos por rótulo incompatível com o identificador.
- **Crosswalk AI RMF→42001 baseado na FDIS**, não na versão publicada.
- **Ausência de ligação oficial não prova que o par não é relacionado:** os crosswalks oficiais são incompletos. Na avaliação, pares sem ligação oficial contam como negativos, e isso deve ser declarado como limitação.
- **Mapeamentos indicativos do repositório (baseline B0):** precisão 0,656 e revocação 0,169 contra o gabarito estrito.

## Uso previsto e não previsto
- **Previsto:** pesquisa em mapeamento automático entre normas, quantificação de incerteza e apoio à auditoria.
- **Não previsto:** substituir o julgamento de um auditor certificado ou declarar conformidade de uma organização.

## Distribuição e licenças
- Código: MIT. Requisitos do corpus: MIT (repositório de origem). Textos NIST: publicações do governo dos EUA.
- **Não distribuídos:** textos e paráfrases do CIS Controls (CC BY-NC-ND 4.0) e textos da ISO e do COSO. O benchmark leva só os identificadores dessas normas.
- Release previsto no Zenodo com DOI após a rotulagem (Fase 9).

## Manutenção
- Contato: autores. Versões numeradas; mudanças registradas no STATE.md.
