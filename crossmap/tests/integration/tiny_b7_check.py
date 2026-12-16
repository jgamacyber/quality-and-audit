"""Integração do B7 com um bi-encoder minúsculo local (sem rede, sem GPU): treino de poucos passos + pontuação.

Uso: PYTHONPATH=src python tests/integration/tiny_b7_check.py
"""
import tempfile

from sentence_transformers import SentenceTransformer, models
from tokenizers import Tokenizer, models as tmodels, normalizers, pre_tokenizers, trainers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from crossmap.baselines import contrastive as C
from crossmap.eval.data import doc_text, load_bench, preds_dir
from crossmap.eval.run_eval import load_preds

bench = load_bench()
texts = [doc_text(r) for r in bench.reqs.values()]
d = tempfile.mkdtemp()
tk = Tokenizer(tmodels.WordPiece(unk_token="[UNK]"))
tk.normalizer = normalizers.BertNormalizer(lowercase=True)
tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tk.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                               sep_token="[SEP]", mask_token="[MASK]")
fast.save_pretrained(d)
BertModel(BertConfig(vocab_size=len(fast), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=256)).save_pretrained(d)
word = models.Transformer(d, max_seq_length=64)
st = SentenceTransformer(modules=[word, models.Pooling(word.get_word_embedding_dimension(), "cls"), models.Normalize()])
st_dir = tempfile.mkdtemp()
st.save(st_dir)

ccfg = {"base": st_dir, "base_revision": None, "epochs": 1, "lr": 2e-5, "warmup_ratio": 0.1, "batch_size": 8,
        "mini_batch_size": 4, "hard_negatives": 1, "hard_negative_pool": 10, "max_seq_length": 64,
        "optim": "adamw_torch", "gradient_checkpointing": True}
base = load_preds(preds_dir() / "B2_dense-bgem3__default.csv")[0]
fold = bench.folds[0]
rows, info = C.train_and_score(bench, fold, ccfg, seed=0, base_scores=base, limit_steps=3)
print(info)
keys = {k for k, _, _ in rows}
assert keys == set(fold["calibration"]) | set(fold["test"]), "deveria pontuar só calibração + teste do fold"
assert info["steps"] == 3 and info["n_examples"] > 0
print("OK: B7 treina (CachedMNRL, lote sem duplicatas, negativo difícil) e pontua calibração + teste do fold")
