# === Fase 5b — EXPLORATÓRIA: juiz LLM com o prompt v2 (inclui a configuração esperada da regra SSG) ===
import os, zipfile, hashlib, subprocess
D = '/content/drive/MyDrive/crossmap'
P = '/content/crossmap-eaai'
os.chdir(P)
zipfile.ZipFile(f'{D}/crossmap-fase5b.zip').extractall('/content/')
h = hashlib.sha256(open('src/crossmap/evidence/judge.py', 'rb').read()).hexdigest()
assert h == 'b16216cd8187134c21a7b4bc1210c88bdaf843dd531b0d932bfc03fcfab5b7f1', 'patch 5b não aplicado: ' + h
def sh(cmd):
    print('>>>', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=P)
    if r.returncode != 0:
        raise RuntimeError('ETAPA FALHOU: ' + cmd)
sh('CROSSMAP_DEBUG=1 python -m crossmap.evidence.judge --model granite8b --prompt-version v2 --limit 8')
for m in ['granite8b', 'qwen7b']:
    if not os.path.exists(f'results/evidence_preds/{m}__v2.csv'):
        sh(f'python -m crossmap.evidence.judge --model {m} --prompt-version v2')
        sh(f'cp results/evidence_preds/{m}__v2.* {D}/results/evidence_preds/')
sh(f'cd results && zip -qr {D}/fase5b_resultados.zip evidence_preds')
print('PRONTO: MyDrive/crossmap/fase5b_resultados.zip')
