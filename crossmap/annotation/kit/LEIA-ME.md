# Kit da avaliação por especialistas (coordenação: Rômulo)

1. Envie a cada especialista só a sua planilha (`A1.xlsx` para Beatriz, `A2.xlsx` para Pietro, `A3.xlsx` para Tarik,
   ou outra correspondência; anote-a fora do repositório) e o guia `annotation/guia.md` (relações OLIR, usado na T1).
   **Não envie `key.csv`**: ela diz de onde vem cada item e quebraria o cegamento.
2. A aba "Instrucoes" explica as três tarefas. Piloto: 20 itens por aba, conversa sobre dúvidas de critério (sem
   trocar respostas), depois o restante. Estimativa: cerca de 10 horas por especialista.
3. Ao receber as planilhas, salve-as em `annotation/kit/returned/` com os mesmos nomes e rode:
   `PYTHONPATH=src python -m crossmap.experts.analyze`
   O script calcula o alfa de Krippendorff por tarefa e as medidas por maioria, grava `results/expert_eval.csv`,
   gera `paper/sections/experts_results.tex` e liga a chave `\expertresultstrue`; o manuscrito passa a incluir a
   subseção de resultados, a contribuição C6 completa e a remissão na Discussão.
4. Se o alfa de alguma tarefa ficar abaixo de 0,67, reporte assim mesmo e discuta; não refaça rótulos depois de ver
   os resultados.

Tamanhos: T1 240 pares zero-shot, T2 300 itens (240 membros dos conjuntos fora do gabarito oficial + 60 controles),
T3 150 vereditos técnicos (20 discordâncias registro x OpenSCAP + 65 acertos + 65 erros do juiz). Desvio D8.
