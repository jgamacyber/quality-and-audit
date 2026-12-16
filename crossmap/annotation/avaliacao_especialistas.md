# Avaliação por especialistas (substitui o estudo com auditores da Fase 6 — desvio D4)

Os especialistas julgam SAÍDAS do sistema e itens do benchmark; o objeto medido é a ferramenta, não o desempenho
deles. Não se registra tempo, acurácia individual, carga de trabalho nem confiança na ferramenta, e nenhum dado
pessoal é coletado além de um código de avaliador (A1, A2, A3) e do perfil agregado declarado no artigo (faixa de
anos de experiência, certificações). É o mesmo papel dos 3 anotadores da Fase 2.

## Três tarefas (mesmos 3 especialistas)
1. **Rotulagem zero-shot (pendência da Fase 2).** annotation/guia.md, candidates_zeroshot_blind.csv: relação entre
   requisitos de ISO/IEC 27090, SP 800-223 e SP 800-234 e as demais normas. Alfa de Krippendorff ≥ 0,67.
2. **Validade dos conjuntos conformes (complementa H1).** Amostra estratificada de 60 requisitos de teste com o
   conjunto do M1 (α = 0,10); para cada candidato do conjunto: "relacionado / não relacionado". Mede a precisão
   percebida dos conjuntos além do gabarito oficial (que é incompleto, sobretudo no P1b).
3. **Fidelidade da justificativa (pendência da Fase 5).** Amostra de 150 itens do juiz LLM (estratificada por
   acerto/erro e por família de falha), com a linha de evidência citada: "a evidência citada existe e sustenta o
   veredito?" (sim / parcial / não).

## Protocolo
- Cegamento: os avaliadores não sabem qual método gerou cada item; ordem embaralhada com seed fixa.
- Piloto de 20 itens por tarefa, ajuste do guia, depois a rodada completa; divergências por adjudicação.
- Concordância (alfa de Krippendorff) reportada por tarefa; análise em src/crossmap/study/ (a criar), saída em
  results/expert_eval.csv.
- Planilha só com código do avaliador; nenhum nome, e-mail ou dado identificável é armazenado no repositório.

## Enquadramento ético
Não há medida de desempenho, comportamento ou opinião pessoal dos especialistas; eles atuam como avaliadores
técnicos de artefatos, como revisores de um gabarito. A declaração de ética do artigo dirá isso explicitamente.
Se a instituição exigir, um parecer de dispensa do comitê local resolve; a decisão é da instituição, não dos autores.


## Revisão de 13/12/2026 (desvio D8)
Tamanhos e escopo finais em `annotation/kit/LEIA-ME.md`: T1 com 240 dos 1.478 pares; T2 só com membros dos conjuntos fora do gabarito (240) + 60 controles; T3 reescopada para veredito técnico (as saídas do juiz guardadas são probabilidades, sem linha de evidência citada). Planilhas geradas por `crossmap.experts.kit`; análise por `crossmap.experts.analyze`.
