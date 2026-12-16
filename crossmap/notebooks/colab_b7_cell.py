# === Fase 3b — B7: bi-encoder bge-m3 ajustado por aprendizado contrastivo (um modelo por fold, 3 seeds) ===
import os, glob, zipfile, subprocess, hashlib, json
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

# 1) projeto + patch da Fase 3b
if not os.path.exists(P + '/Makefile'):
    z = sorted(glob.glob(D + '/crossmap-eaai*.zip'), key=os.path.getmtime)[-1]
    print('sessão nova: extraindo', z)
    zipfile.ZipFile(z).extractall('/content/')
zipfile.ZipFile(D + '/crossmap-fase3b-2.zip').extractall('/content/')
os.chdir(P)
h = hashlib.sha256(open('src/crossmap/baselines/contrastive.py', 'rb').read()).hexdigest()
assert h == 'e1f02020c419aa127e00b0e40afe028120c70a8080c266767a778b4a5d54cea6', 'patch da Fase 3b não aplicado: ' + h
print('patch da Fase 3b aplicado (contrastive.py sha256 ok)')

# 2) ambiente (sessão nova vem sem as dependências de GPU)
if subprocess.run("python -c 'import crossmap, bitsandbytes, sentence_transformers, datasets, accelerate, codecarbon, yaml'", shell=True).returncode != 0:
    sh('apt-get -qq install -y poppler-utils > /dev/null')
    sh('pip -q install -e . --no-deps')
    sh('pip -q install pyyaml openpyxl "transformers>=4.44" "accelerate>=0.33" "bitsandbytes>=0.46.1" "sentence-transformers>=3.0" datasets huggingface_hub codecarbon pytest')
    sh('mkdir -p results/runs && pip freeze > results/runs/pip_freeze_colab_3b.txt')
if not os.path.exists('data/splits/queries_gold.csv') or not glob.glob('data/**/requirements.csv', recursive=True):
    sh('make data PY=python')

# 3) resultados anteriores e partes do B7 já feitas (retomada entre sessões)
os.makedirs('results', exist_ok=True)
for sub in ['preds', 'runs', 'preds_parts']:
    if os.path.isdir(f'{D}/results/{sub}'):
        sh(f'cp -rn {D}/results/{sub} results/')

def salvar():
    sh(f'mkdir -p {D}/results && cp -r results/preds results/runs {D}/results/ && '
       f'(test -d results/preds_parts && cp -r results/preds_parts {D}/results/ || true)')

# 4) teste rápido: 5 passos no fold 0, nada gravado em preds/
sh('python -m crossmap.baselines.contrastive --folds 0 --seeds 0 --limit-steps 5')

# 5) treino completo: 3 seeds x 5 folds, salvando no Drive depois de cada fold
for seed in [0, 1, 2]:
    for fold in range(5):
        if os.path.exists(f'results/preds_parts/B7_bienc-bgem3ft__s{seed}__fold{fold}.csv'):
            print(f'já feito: seed {seed} fold {fold}'); continue
        sh(f'python -m crossmap.baselines.contrastive --folds {fold} --seeds {seed}')
        salvar()
    sh(f'python -m crossmap.baselines.contrastive --seeds {seed}')   # junta os 5 folds da seed em preds/
    salvar()

# 6) avaliação e pacote de volta
sh('python -m crossmap.eval.run_eval')
sh('python -m crossmap.eval.compare')
sh(f'zip -qr {D}/fase3b_resultados.zip results/preds/B7_* results/runs/B7_* results/preds_parts results/baselines_lopo.csv results/baselines_summary.csv results/phase3_paired.csv results/phase3_by_pair.csv')
print('PRONTO: MyDrive/crossmap/fase3b_resultados.zip')
