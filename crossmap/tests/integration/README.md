Teste de integração do classificador por próximo token (`hf_llm_scorer`) com um modelo Llama minúsculo
criado localmente (sem rede e sem GPU). Exige torch e transformers, que não entram no ambiente principal:

    CROSSMAP_DEBUG=1 python tests/integration/tiny_llm_check.py

Valida carregamento, lotes com padding à esquerda, cálculo só da última posição e o pulo do token
só-espaço. Rodado com torch 2.15.0 e transformers 5.27.1 em 12/12/2026.
