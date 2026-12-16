# === Fase 5 — juiz LLM local sobre a evidência do testbed (Granite e Qwen, 4 bits, T4) ===
# Os artefatos já foram coletados no testbed (data/evidence/instances.jsonl); aqui só se pontua com os LLMs locais.
import os, glob, zipfile, subprocess, hashlib
from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive/crossmap'
P = '/content/crossmap-eaai'

def sh(cmd):
    print('>>>', cmd, flush=True)
    proc = subprocess.Popen(cmd, shell=True, cwd=P if os.path.isdir(P) else '/content',
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in proc.stdout:
        print(line, end='', flush=True)
        tail = (tail + [line])[-60:]
    if proc.wait() != 0:
        raise RuntimeError('ETAPA FALHOU: ' + cmd + '\n' + ''.join(tail))

assert subprocess.run('nvidia-smi -L', shell=True).returncode == 0, 'sem GPU: troque o ambiente de execução para T4'

# 1) projeto + patches, nesta ordem
if not os.path.exists(P + '/Makefile'):
    z = sorted(glob.glob(D + '/crossmap-eaai*.zip'), key=os.path.getmtime)[-1]
    print('sessão nova: extraindo', z)
    zipfile.ZipFile(z).extractall('/content/')
for patch in ['crossmap-fix-phi-3.zip', 'crossmap-fase3b-2.zip', 'crossmap-fase4b.zip', 'crossmap-fase5.zip']:
    zipfile.ZipFile(f'{D}/{patch}').extractall('/content/')
os.chdir(P)
h = hashlib.sha256(open('data/evidence/instances.jsonl', 'rb').read()).hexdigest()
assert h == '153185c4b2b368e338fa63d162ec7304203c839d0930ab2f70c6648760fd4b3d', 'patch da Fase 5 não aplicado: ' + h
print('patch da Fase 5 aplicado (instances.jsonl sha256 ok)')

# 2) ambiente
if subprocess.run("python -c 'import crossmap, bitsandbytes, accelerate, yaml'", shell=True).returncode != 0:
    sh('pip -q install -e . --no-deps')
    sh('pip -q install pyyaml scipy scikit-learn "transformers>=4.44" "accelerate>=0.33" "bitsandbytes>=0.46.1" huggingface_hub pytest')
sh('python -m pytest -q tests/test_evidence.py')

# 3) teste rápido e rodada completa (um arquivo por modelo; o que já existe no Drive é pulado)
os.makedirs('results/evidence_preds', exist_ok=True)
sh(f'mkdir -p {D}/results/evidence_preds && cp -n {D}/results/evidence_preds/* results/evidence_preds/ 2>/dev/null || true')
sh('CROSSMAP_DEBUG=1 python -m crossmap.evidence.judge --model granite8b --limit 8')
for m in ['granite8b', 'qwen7b']:
    if not os.path.exists(f'results/evidence_preds/{m}.csv'):
        sh(f'python -m crossmap.evidence.judge --model {m}')
        sh(f'cp results/evidence_preds/{m}.* {D}/results/evidence_preds/')

# 4) pacote de volta
sh(f'cd results && zip -qr {D}/fase5_resultados.zip evidence_preds')
print('PRONTO: MyDrive/crossmap/fase5_resultados.zip')
