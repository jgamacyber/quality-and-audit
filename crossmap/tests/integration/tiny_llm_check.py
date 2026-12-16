"""Teste de integração de hf_llm_scorer com um modelo minúsculo local (sem rede, sem GPU)."""
import sys, types, tempfile
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
import transformers, huggingface_hub

d = tempfile.mkdtemp()
corpus = ["Responda apenas com um digito 1 ou 0", "1 0 1 0 sim nao requisito norma", " \n  \n1\n0"] * 50
tk = Tokenizer(models.BPE(unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<pad>", "<|user|>", "<|assistant|>", "<|end|>"],
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|end|>")
fast.chat_template = ("{% for m in messages %}<|user|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
                      "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
fast.save_pretrained(d)
cfg = LlamaConfig(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512, pad_token_id=1)
torch.manual_seed(0)
model = LlamaForCausalLM(cfg)
model.save_pretrained(d)

# Sem rede e sem bitsandbytes em CPU: model_info falso e quantização desligada.
huggingface_hub.HfApi.model_info = lambda self, name, revision=None: types.SimpleNamespace(sha="localsha0123456789")
transformers.BitsAndBytesConfig = lambda **k: None
pass
from crossmap.baselines import gpu

qcfg = {"load_in_4bit": False, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "float32",
        "bnb_4bit_use_double_quant": False}
score, sha, extra = gpu.hf_llm_scorer(d, None, qcfg, max_tokens=256, batch_size=3, attn_implementation="eager")
print("sha:", sha, "| ids:", extra["option_token_ids"])
prompts = ["Requisito A e B. Responda apenas com um digito 1 ou 0"] * 2 + ["curto"] + ["outro texto bem mais longo " * 5] * 2
p = score(prompts)
print("probabilidades:", [round(x, 4) for x in p], "| massas registradas:", len(extra["_masses"]))
assert len(p) == 5 and all(0 <= x <= 1 for x in p) and len(extra["_masses"]) == 5

# Força o caso "espaço primeiro": somar um bônus ao logit de um token só-espaço na 1ª chamada de cada lote.
lm = gpu  # noqa
model_obj = None
import gc
for obj in gc.get_objects():
    if isinstance(obj, LlamaForCausalLM) and obj is not model:
        model_obj = obj
ws = [i for i in range(len(fast)) if fast.decode([i]).strip() == "" and fast.decode([i]) != ""][0]
calls = {"n": 0}
def hook(mod, inp, out):
    calls["n"] += 1
    if calls["n"] % 2 == 1:
        out[..., ws] += 50.0
    return out
model_obj.lm_head.register_forward_hook(hook)
p2 = score(["teste de espaco primeiro"] * 3)
print("com espaço forçado -> chamadas ao modelo:", calls["n"], "| probabilidades:", [round(x, 4) for x in p2])
assert calls["n"] == 2, "a rede de segurança deveria fazer exatamente uma segunda passada"
assert min(extra["_masses"][-3:]) > 1e-6, "depois de pular o espaço a massa em 1/0 não deveria ser desprezível"
print("OK: carregamento, lote com padding à esquerda, logits só da última posição e pulo de espaço funcionam")
