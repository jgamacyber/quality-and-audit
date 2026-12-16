# Guia de rotulagem — pares entre normas (conjunto zero-shot)

**Objetivo:** dizer, para cada par de requisitos A e B de normas diferentes, qual é a relação entre o que A exige e o que B exige. Os rótulos formam o gabarito das normas que ainda não têm crosswalk oficial: ISO/IEC 27090:2026, NIST SP 800-223 e NIST SP 800-234.

**Arquivo de trabalho:** `annotation/candidates_zeroshot_blind.csv` (1.478 pares, em ordem aleatória). Cada rotulador recebe uma cópia própria e não vê os rótulos dos outros. O motivo pelo qual cada par foi sorteado fica em `candidates_zeroshot_key.csv` e não é mostrado a quem rotula.

## 1. As cinco relações (tipos do NIST OLIR, NIST IR 8278Ar1)

Leia "A" como o requisito da coluna `uid_a` e "B" como o da coluna `uid_b`.

| Rótulo | Quando usar | Teste rápido |
| --- | --- | --- |
| `equal to` | A e B exigem essencialmente a mesma coisa, com o mesmo alcance | Cumprir A garante cumprir B, e vice-versa |
| `subset of` | Tudo o que A exige está dentro do que B exige, e B exige mais | Cumprir B garante cumprir A, mas não o contrário |
| `superset of` | A exige tudo o que B exige e mais | Cumprir A garante cumprir B, mas não o contrário |
| `intersects with` | Há sobreposição real, mas nenhum contém o outro | Parte de A ajuda a cumprir parte de B |
| `not related to` | Não há sobreposição relevante para uma auditoria | Evidência de A não serve para B |

## 2. Regras de decisão

1. **Julgue o requisito, não o título.** Leia a pergunta de auditoria inteira; títulos parecidos enganam.
2. **Escopo do auditor:** a pergunta-guia é "a evidência coletada para A serviria, total ou parcialmente, para B?".
3. **Granularidade:** se A é um controle específico e B uma cláusula geral que o abrange, use `subset of` (A ⊂ B), e não `intersects with`.
4. **Na dúvida entre `intersects with` e `not related to`:** só marque `intersects with` se conseguir apontar o trecho concreto que se sobrepõe, e registre-o na justificativa.
5. **Na dúvida entre `equal to` e `subset of`/`superset of`:** use `equal to` só se não conseguir apontar nada que um exija e o outro não.
6. **Não use conhecimento de outros crosswalks.** Julgue pelo texto apresentado e pelo seu conhecimento das normas, não por tabelas de mapeamento que você conheça.
7. **Confiança (1 a 3):** 1 = palpite; 2 = razoavelmente seguro; 3 = certeza. Confiança 1 é informação útil, não erro.
8. **Justificativa:** obrigatória para qualquer rótulo diferente de `not related to`; uma frase basta.

## 3. Exemplos comentados

Os exemplos usam requisitos do corpus e servem só para calibrar o critério; não fazem parte do conjunto a rotular. São propostas iniciais: devem ser validados (ou trocados) com o Jaime na sessão de treino, antes do piloto.

- **ISO 27001 A.8.9 (gestão de configuração) × CIS 4.1 (processo de configuração segura):** `superset of`. A.8.9 cobre o estabelecimento, a documentação, a implementação, o monitoramento e a revisão das configurações; CIS 4.1 exige o processo de configuração segura, que é uma parte disso.
- **CSF 2.0 GV.OV-01 (revisão da estratégia) × ISO 27001 9.3 (análise crítica pela direção):** `intersects with`. Ambos tratam de revisão pela liderança, mas um é sobre a estratégia de risco e o outro sobre o desempenho do SGSI.
- **SP 800-223 3.2.4 (ameaças à zona de armazenamento) × ISO 27701 A.1.3.7 (eliminação sob demanda):** `not related to`.

## 4. Protocolo

1. **Treino (30 min):** ler este guia e rotular juntos os 3 exemplos acima, discutindo divergências.
2. **Piloto:** cada rotulador rotula os mesmos 50 primeiros pares do arquivo. Calcular o alfa de Krippendorff por tipo de relação (script da Fase 2).
   - α ≥ 0,67: seguir para a rodada completa.
   - α < 0,67: reunião de calibração, revisão deste guia (versão nova com data) e novo piloto com outros 50 pares.
3. **Rodada completa:** os 1.478 pares, em blocos de no máximo 100 por sessão, para reduzir fadiga.
4. **Adjudicação:** pares com divergência vão a um adjudicador. Se o coautor Jaime atuar como adjudicador, ele não rotula, porque é autor dos mapeamentos indicativos usados como baseline.
5. **Rótulo final:** maioria simples; empate ou três rótulos diferentes vão para adjudicação.

## 5. Esforço estimado

Com cerca de 30 segundos por par, a rodada completa leva cerca de 12 horas por rotulador, mais 25 minutos de piloto. Se o esforço for alto demais, a redução pré-aprovada é tirar um dos três candidatos lexicais por consulta (cerca de 1.130 pares). Essa decisão deve ser registrada antes de começar a rotular, para não enviesar o conjunto.

## 6. Itens fora da rotulagem

- Pares SP 800-234 × SP 800-53 com o mesmo identificador: o overlay reutiliza os controles da SP 800-53, então o par é trivial e fica fora.
- Pares entre normas que já têm gabarito oficial (ex.: CSF 2.0 × ISO 27001): não entram neste arquivo.
