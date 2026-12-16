# Padrão visual das figuras do artigo (EAAI / Elsevier)

Toda figura sai de `make figures` (src/crossmap/figures/), nunca é editada à mão, e passa pelos testes de
tests/test_figures.py, que conferem por código: o tamanho físico, as fontes embutidas, o idioma e os números
desenhados contra results/.

| Item | Regra |
| --- | --- |
| Formato | PDF vetorial, uma figura por arquivo, sem título interno (a legenda fica no LaTeX). |
| Tamanho | A EAAI exige coluna única (elsarticle `preprint,12pt`, `\textwidth` = 390 pt). Larguras exatas: 137,1 mm (texto inteiro) ou 66,4 mm (meia largura, dois painéis lado a lado com 12 pt de espaço). Altura ≤ 240 mm. Nada é reescalado no LaTeX (`width` igual ao tamanho nativo). |
| Tipografia | Serifada STIX, compatível com o Times do corpo do texto: rótulos dos eixos com 8,5 pt, texto geral com 8 pt e marcas, legendas e anotações com 7,5 pt (7 pt no diagrama de diferença crítica), já no tamanho de impressão. Fontes TrueType embutidas (fonttype 42); nada abaixo de 6 pt. |
| Idioma | Inglês, com ponto decimal e símbolos matemáticos (α, Δ) em mathtext. |
| Cor | Paleta categórica de referência, na ordem fixa (azul #257de0, laranja #f47230, água #00b894, amarelo #f2a600), validada para daltonismo (ΔE ≥ 11,8). Divergente: azul–cinza–laranja com o neutro no zero. |
| Sem depender da cor | Cada série também se distingue por formato de marcador ou estilo de linha e tem rótulo direto, para leitura em tons de cinza e na impressão. |
| Incerteza | Toda estimativa vem com o IC 95% (barra de erro com capa de 2 pt) e o método do IC aparece na legenda do LaTeX. |
| Tinta | Texto #191919; eixos e marcas #666666; grade horizontal #e6e6e6 de 0,5 pt, só onde ajuda a ler valores; sem moldura superior e direita. |
| Linhas | Dados com 1,5 pt; referências (alvo, OpenSCAP, critério) com 0,8 pt, tracejadas e rotuladas no próprio gráfico. |
| Números | Rótulos diretos só onde o leitor precisa do valor; nunca um número em cada ponto. |
| Eixos | Começam em zero quando a grandeza é uma soma (custo, contagem); a cobertura mostra a faixa útil e marca o alvo 1 − α. |

## Legendas e rótulos (revisão 13/12/2026, a partir dos modelos do relatório PP2 enviados pelo autor)
- Legenda nunca sobre os dados: fica fora da área do gráfico (linha horizontal acima, ou abaixo quando há título de painel).
- Linhas de referência (OpenSCAP, critério H4, metas de cobertura) entram na legenda, não como texto sobre o gráfico.
- Rótulo de painel "(a) Título"/"(b) Título" acima do painel, centralizado; marcas de eixo para dentro, com marcas menores.
- Conferência automática: `style.data_overlaps` (legenda/texto sobre linhas, marcadores, barras e barras de erro) e
  `style.text_overlaps`; ambos têm de voltar vazios (teste `test_no_legend_or_text_over_data`).
