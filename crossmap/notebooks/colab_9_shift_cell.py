# === Fase 9 (D9): split temporal CSF 1.1 -> 2.0 e normas sem gabarito (zero-shot) ===
# GPU: denso bge-m3 + Granite few-shot (B5, fonte primária) nos dois conjuntos; Granite zero-shot (B4) no temporal.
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
if not os.path.exists(P + '/Makefile'):
    z = sorted(glob.glob(D + '/crossmap-eaai*.zip'), key=os.path.getmtime)[-1]
    zipfile.ZipFile(z).extractall('/content/')
for patch in ['crossmap-fix-phi-3.zip', 'crossmap-fase3b-2.zip', 'crossmap-fase4b.zip', 'crossmap-fase5.zip',
              'crossmap-fase5b.zip', 'crossmap-fase7-para-2.zip', 'crossmap-fase9-shift.zip']:
    zipfile.ZipFile(f'{D}/{patch}').extractall('/content/')
os.chdir(P)
h = hashlib.sha256(open('src/crossmap/baselines/gpu.py', 'rb').read()).hexdigest()
assert h == '2cf02ffc4d6d3a4bcb18b27b869ccc36a2293f42ed28f430a7628f1c03b79a7f', 'patch da Fase 9 não aplicado: ' + h
if subprocess.run("python -c 'import crossmap, bitsandbytes, accelerate, yaml, codecarbon'", shell=True).returncode != 0:
    sh('pip -q install -e . --no-deps')
    sh('pip -q install pyyaml openpyxl scipy scikit-learn "transformers>=4.44" "accelerate>=0.33" "bitsandbytes>=0.46.1" "sentence-transformers>=3.0" huggingface_hub codecarbon pytest')
if not os.path.exists('data/splits/queries_gold.csv') or not glob.glob('data/**/requirements.csv', recursive=True):
    sh('apt-get -qq install -y poppler-utils > /dev/null')
    sh('make data PY=python')
if not os.path.exists('results/preds/B1b_tfidf__default.csv'):   # negativos difíceis do few-shot
    sh('python -m crossmap.baselines.lexical')
for split in ['temporal', 'zeroshot']:
    sh(f'mkdir -p results/shift/{split} {D}/results/shift/{split} && cp -rn {D}/results/shift/{split}/* results/shift/{split}/ 2>/dev/null || true')
jobs = [('temporal', 'dense', None, None), ('temporal', 'llm', 'granite8b', 'fewshot'),
        ('temporal', 'llm', 'granite8b', 'zeroshot'), ('zeroshot', 'dense', None, None),
        ('zeroshot', 'llm', 'granite8b', 'fewshot')]
for split, stage, model, mode in jobs:
    out = {'dense': 'B2_dense-bgem3__default', 'fewshot': 'B5_llm-granite8b__default',
           'zeroshot': 'B4_llm-granite8b__default'}[stage if stage == 'dense' else mode]
    if os.path.exists(f'results/shift/{split}/{out}.csv'):
        print('já feito:', split, out); continue
    cmd = f'python -m crossmap.baselines.gpu --stage {stage} --queries {split}'
    if stage == 'llm':
        cmd += f' --model {model} --mode {mode}'
    sh(cmd)
    sh(f'cp -r results/shift/{split}/* {D}/results/shift/{split}/')
sh(f'cd results && zip -qr {D}/fase9_shift.zip shift')
print('PRONTO: MyDrive/crossmap/fase9_shift.zip')
