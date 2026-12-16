# === Fase 7 — robustez: 5 paráfrases do prompt de relevância (Granite zero-shot, 303 consultas) ===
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
              'crossmap-fase5b.zip', 'crossmap-fase7-para-2.zip']:
    zipfile.ZipFile(f'{D}/{patch}').extractall('/content/')
os.chdir(P)
h = hashlib.sha256(open('src/crossmap/baselines/gpu.py', 'rb').read()).hexdigest()
assert h == '5b070e36e8dbc4096e7099bd46934eda65403b9964b1262e36ef432ee4512464', 'patch da Fase 7 não aplicado: ' + h
if subprocess.run("python -c 'import crossmap, bitsandbytes, accelerate, yaml, codecarbon'", shell=True).returncode != 0:
    sh('pip -q install -e . --no-deps')
    sh('pip -q install pyyaml openpyxl scipy scikit-learn "transformers>=4.44" "accelerate>=0.33" "bitsandbytes>=0.46.1" "sentence-transformers>=3.0" huggingface_hub codecarbon pytest')
if not os.path.exists('data/splits/queries_gold.csv') or not glob.glob('data/**/requirements.csv', recursive=True):
    sh('apt-get -qq install -y poppler-utils > /dev/null')
    sh('make data PY=python')
os.makedirs('results/robustness', exist_ok=True)
sh(f'mkdir -p {D}/results/robustness && cp -n {D}/results/robustness/* results/robustness/ 2>/dev/null || true')
sh('CROSSMAP_DEBUG=1 python -m crossmap.baselines.gpu --stage llm --model granite8b --mode zeroshot --prompt prompts/paraphrases/p1.txt --limit 2')
for i in range(1, 6):
    if not os.path.exists(f'results/robustness/B4_llm-granite8b__p{i}.csv'):
        sh(f'python -m crossmap.baselines.gpu --stage llm --model granite8b --mode zeroshot --prompt prompts/paraphrases/p{i}.txt')
        sh(f'cp results/robustness/B4_llm-granite8b__p{i}.* {D}/results/robustness/ && cp results/robustness/runs/B4_llm-granite8b__p{i}.json {D}/results/robustness/ 2>/dev/null || true')
sh(f'cd results && zip -qr {D}/fase7_paraphrases.zip robustness')
print('PRONTO: MyDrive/crossmap/fase7_paraphrases.zip')
