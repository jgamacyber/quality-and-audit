# === Fase 4b — escores no grafo de normas para o M2 (bge-m3/e5 + Granite zero-shot, 816 consultas) ===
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

# 1) projeto + patches (Fase 3b e Fase 4b, nesta ordem)
if not os.path.exists(P + '/Makefile'):
    z = sorted(glob.glob(D + '/crossmap-eaai*.zip'), key=os.path.getmtime)[-1]
    print('sessão nova: extraindo', z)
    zipfile.ZipFile(z).extractall('/content/')
for patch in ['crossmap-fix-phi-3.zip', 'crossmap-fase3b-2.zip', 'crossmap-fase4b.zip']:
    zipfile.ZipFile(f'{D}/{patch}').extractall('/content/')
os.chdir(P)
h = hashlib.sha256(open('src/crossmap/baselines/gpu.py', 'rb').read()).hexdigest()
assert h == '0250cfefd38d3cabd97990856e78831ddda631165dc52954e18f3942afe00c83', 'patch da Fase 4b não aplicado: ' + h
print('patch da Fase 4b aplicado (gpu.py sha256 ok)')

# 2) ambiente
if subprocess.run("python -c 'import crossmap, bitsandbytes, sentence_transformers, accelerate, codecarbon, yaml'", shell=True).returncode != 0:
    sh('apt-get -qq install -y poppler-utils > /dev/null')
    sh('pip -q install -e . --no-deps')
    sh('pip -q install pyyaml openpyxl scipy scikit-learn "transformers>=4.44" "accelerate>=0.33" "bitsandbytes>=0.46.1" "sentence-transformers>=3.0" datasets huggingface_hub codecarbon pytest')
if not os.path.exists('data/splits/queries_gold.csv') or not glob.glob('data/**/requirements.csv', recursive=True):
    sh('make data PY=python')
sh('python -m pytest -q tests/test_graph_keys.py tests/test_gold_p1b.py')

# 3) retomada: o que já existe do grafo no Drive
os.makedirs('results', exist_ok=True)
if os.path.isdir(f'{D}/results/graph'):
    sh(f'cp -rn {D}/results/graph results/')

def salvar():
    sh(f'mkdir -p {D}/results && cp -r results/graph {D}/results/')

# 4) teste rápido (3 consultas do grafo)
sh('python -m crossmap.baselines.gpu --stage dense --queries graph --limit 3')
sh('CROSSMAP_DEBUG=1 python -m crossmap.baselines.gpu --stage llm --model granite8b --mode zeroshot --queries graph --limit 3')

# 5) rodada completa (o cache do LLM no Drive torna tudo retomável)
if not (os.path.exists('results/graph/B2_dense-bgem3__default.csv') and os.path.exists('results/graph/B2_dense-e5L__default.csv')):
    sh('python -m crossmap.baselines.gpu --stage dense --queries graph')
    salvar()
if not os.path.exists('results/graph/B4_llm-granite8b__default.csv'):
    sh('python -m crossmap.baselines.gpu --stage llm --model granite8b --mode zeroshot --queries graph')
    salvar()

# 6) pacote de volta
sh(f'cd results && zip -qr {D}/fase4b_resultados.zip graph')
print('PRONTO: MyDrive/crossmap/fase4b_resultados.zip')
