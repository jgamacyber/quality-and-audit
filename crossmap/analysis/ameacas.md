# Ameaças à validade (Fase 7)

Cada item aponta o arquivo em results/ ou o desvio do STATE.md que o sustenta.

## Validade interna
- **Ajustes depois de ver dados.** Todas as emendas de método (M1 v2, M3 v2/v3, M2 v2, catálogo do testbed v2/v3)
  foram feitas só com validação ou antes de existir qualquer saída de LLM, e estão datadas no STATE.md. Duas análises
  nasceram DEPOIS do teste e são rotuladas exploratórias: o controle por percentil da ablação (results/ablation.csv)
  e o prompt v2 da Fase 5 (results/evidence.csv, `__v2`).
- **Duas execuções do teste do M3.** A primeira abortou ao gravar o CSV, antes de produzir números; a correção foi só
  no escritor (STATE.md, Fase 4c).
- **Gabarito do testbed.** É o log de injeção mais efeitos colaterais declarados (also_violates). Discordâncias
  residuais com o OpenSCAP (20 itens, todos F17) são diferença de escopo da regra SSG, não erro de injeção.
- **Desempate e sementes.** Métricas de ranking são médias de 5 seeds de desempate; o B7 tem 3 seeds de treino.

## Validade externa
- **Gabarito incompleto e assimétrico.** Os crosswalks oficiais do NIST cobrem 5 pares de normas (6 com o P1b, D2);
  ligações ausentes contam como negativas. O fold P1b tem MAP@10 muito baixo (0,15 sem M2), sinal de gabarito
  estrito. Erros classificados como "outro"/"proximidade" (results/error_summary.csv) podem ser acertos não
  creditados; a avaliação por especialistas (D4) mede isso.
- **Normas sem crosswalk (zero-shot).** Ainda sem rótulos de especialistas: H1–H3 valem para pares com crosswalk.
- **Idioma.** O corpus está em português e os textos oficiais NIST em inglês; os resultados podem não transferir
  para corpora só em inglês.
- **Testbed.** Duas releases Ubuntu (não duas distribuições) e HPC só em containers (D3); 180/156 regras SSG
  "notapplicable" em container. Prevalências fixadas por desenho (10/30/50%), não observadas em ambientes reais.
- **Modelos.** Três LLMs abertos de 3,8–8B em 4 bits; modelos maiores ou comerciais podem se comportar diferente
  (não usados por política: só modelos locais).

## Validade de construto
- **Relevância binária.** O gabarito oficial não traz o tipo de relação OLIR; H1–H3 medem "relacionado ou não".
- **Custos do M3 em unidades de revisão.** A grade r_FN × r_FP é convenção; não há custo monetário de auditoria
  medido. A economia vs revisão integral (46%–95%, results/stats_cost_ratio.csv) é relativa a essa convenção.
- **Prompt do juiz (H4).** O v1 congelado não trazia o valor esperado da regra; parte do déficit do LLM é falta de
  informação (v2 exploratório: 0,43 → 0,63 no Granite), não só limitação do modelo.

## Validade de conclusão
- **Famílias e Holm.** Cada hipótese é uma família; Holm dentro dela (results/hypotheses.csv).
- **Bootstrap da H4 por instância, não por host (D5).** Com 5 hosts, o bootstrap por host seria degenerado; o
  pré-registro previa ≥ 30 hosts por prevalência e ≥ 40 controles com regra SCAP; o testbed tem 20 instâncias por
  prevalência e 28 regras. As conclusões de H4 não dependem disso (MCC 0,25–0,43 contra o critério 0,8).
- **H2 por consulta.** O pré-registro dizia "norma de teste × seed" e F1 macro por tipo de relação (zero-shot); sem
  rótulos tipados, a análise foi por consulta (D6). Com 5 folds, o teste por fold teria poder mínimo.
- **Paráfrases do prompt (robustez).** Com 5 paráfrases do prompt zero-shot (Granite), MAP@10 varia de 0,519 a 0,584
  (dp 0,028) e P@1 de 0,476 a 0,613 entre as 6 redações; todas abaixo da original, que foi fixada antes do teste.
  A variação entre redações é maior que a maioria das diferenças entre métodos (results/stats_paraphrases.csv).
