# === Retomada após a correção do Phi-3.5 (aplica crossmap-fix-phi-3.zip: log-odds v4) ===
import os, glob, zipfile, subprocess, hashlib, json, shutil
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

# 1) projeto: extrai o zip completo só se a sessão foi reiniciada; depois aplica o patch por cima
if not os.path.exists(P + '/Makefile'):
    z = sorted(glob.glob(D + '/crossmap-eaai*.zip'), key=os.path.getmtime)[-1]
    print('sessão nova: extraindo', z)
    zipfile.ZipFile(z).extractall('/content/')
zipfile.ZipFile(D + '/crossmap-fix-phi-3.zip').extractall('/content/')
os.chdir(P)
h = hashlib.sha256(open('src/crossmap/baselines/gpu.py', 'rb').read()).hexdigest()
assert h == 'd7806e233ef381905b2793f3dc6ebe761e812dc591aa4eca155b5e20c3e9bb1c', 'patch não aplicado: ' + h
print('patch aplicado (gpu.py sha256 ok)')

# 2) ambiente e dados (só refaz o que faltar)
# sessão nova vem sem as dependências de GPU: confere todas, não só o pacote do projeto
if subprocess.run("python -c 'import crossmap, bitsandbytes, sentence_transformers, accelerate, codecarbon, yaml, openpyxl'", shell=True).returncode != 0:
    sh('apt-get -qq install -y poppler-utils > /dev/null')
    sh('pip -q install -e . --no-deps')
    sh('pip -q install pyyaml openpyxl "transformers>=4.44" "accelerate>=0.33" "bitsandbytes>=0.46.1" "sentence-transformers>=3.0" huggingface_hub codecarbon pytest')
    sh('mkdir -p results/runs && pip freeze > results/runs/pip_freeze_colab.txt')
if not os.path.exists('data/splits/queries_gold.csv') or not glob.glob('data/**/requirements.csv', recursive=True):
    sh('make data PY=python')

# 3) resultados: recupera do Drive o que já foi feito, sem sobrescrever arquivos locais
os.makedirs('results', exist_ok=True)
for sub in ['preds', 'runs']:
    if os.path.isdir(f'{D}/results/{sub}'):
        sh(f'cp -rn {D}/results/{sub} results/')

def salvar():
    sh(f'mkdir -p {D}/results && cp -r results/preds results/runs {D}/results/')

def massa(name, smoke=False):
    f = ('results/smoke/runs/' if smoke else 'results/runs/') + name + '.json'
    return json.load(open(f))['option_mass']['mean'] if os.path.exists(f) else None

# 4) teste do Phi corrigido (3 consultas) antes de gastar GPU
if not glob.glob('results/smoke/B2_dense-*__default.csv'):
    sh('python -m crossmap.baselines.gpu --stage dense --limit 3')   # embeddings vêm do cache no Drive
sh('CROSSMAP_DEBUG=1 python -m crossmap.baselines.gpu --stage llm --model phi35mini --mode zeroshot --limit 3')
m = massa('B4_llm-phi35mini__default', smoke=True)
print('Phi-3.5, massa em 1/0 no teste:', m)
assert m and m > 0.5, 'Phi ainda sem formato 1/0; ver linhas [debug] acima'

# 5) o que falta, na ordem pré-registrada (cache no Drive: rodadas interrompidas retomam do ponto)
code = {'zeroshot': 'B4', 'fewshot': 'B5', 'context': 'B6'}
todo = [('qwen7b', 'context'), ('granite8b', 'fewshot'), ('granite8b', 'context'),
        ('phi35mini', 'zeroshot'), ('phi35mini', 'fewshot'), ('phi35mini', 'context')]
for mod, mode in todo:
    name = f'{code[mode]}_llm-{mod}__default'
    done = os.path.exists(f'results/preds/{name}.csv') and (massa(name) or 0) > 0.5
    if mod == 'phi35mini' and done:
        done = json.load(open(f'results/runs/{name}.json')).get('scoring') == 'v4-logodds'
    if done:
        print('já feito:', name); continue
    sh(f'python -m crossmap.baselines.gpu --stage llm --model {mod} --mode {mode}')
    print(name, 'massa média em 1/0:', massa(name))
    salvar()

# 6) avaliação e pacote de volta
sh('python -m crossmap.eval.run_eval')
sh('python -m crossmap.eval.compare')
sh(f'zip -qr {D}/fase3_resultados.zip results/preds results/runs results/baselines_lopo.csv results/baselines_summary.csv results/phase3_paired.csv results/phase3_by_pair.csv')
print('PRONTO: MyDrive/crossmap/fase3_resultados.zip')
