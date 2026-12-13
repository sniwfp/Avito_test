import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

repo=Path(__file__).resolve().parents[2]
folder=Path(__file__).resolve().parent
modules=("experiment.py","inputs.py","features.py","qwen_model.py","cold_labels.py")
memory=BytesIO()
with ZipFile(memory,"w",ZIP_DEFLATED) as archive:
    for path in sorted((repo/"src/avito_i2i").iterdir()):
        if path.suffix in (".py",".cpp"):
            archive.write(path,path.relative_to(repo))
    for name in modules:
        archive.write(folder/name,name)
blob=memory.getvalue()
encoded=base64.b64encode(blob).decode()
checksum=hashlib.sha256(blob).hexdigest()


def markdown(source):
    return {"cell_type":"markdown","metadata":{},"source":source.splitlines(keepends=True)}


def code(source):
    compile(source,"avito-qwen-reranker.ipynb","exec")
    return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":source.splitlines(keepends=True)}


cells=[
    markdown("""# Avito i2i · эксперимент Qwen3-Reranker

**Цель** — измерить добавочный эффект Qwen на первых 20 кандидатах, которых уже выбрал исходный ансамбль. Контрольный CatBoost получает те же структурированные признаки и события.

- Ещё не наблюдавшиеся объявления участвуют в расширенной оценке. Для этой диагностики точный исторический статус публикации неизвестен.
- На днях −4 и −3 выбирается вариант смешивания. День −2 оценивает уже зафиксированный выбор.
- Никаких отправок в Stepik. Результат — JSON и CSV с офлайн-метриками.

Подключите приватный Kaggle Dataset с четырьмя исходными Parquet и включите GPU. Код встроен. Интернет нужен только для загрузки недостающих зависимостей и весов, если они не подключены как Input."""),
    code('''# Настройки эксперимента
DATA_DIR = ""  # автоматический поиск одной папки с четырьмя Parquet
CACHE_DIR = ""  # опционально, корень artifacts предыдущего запуска
WORK_DIR = "/kaggle/temp/avito_qwen"
RESULTS_DIR = "/kaggle/working/qwen-results"

MODEL = "Qwen/Qwen3-Reranker-0.6B"  # либо /kaggle/input/.../папка-с-весами
MODEL_REVISION = ""  # необязательный SHA ревизии для точного воспроизведения
INSTALL_MISSING = True  # нужен Internet, если образу не хватает зависимостей

QUERIES = 800  # число запросов на день; 0 = все
TOP_K = 20
FIT_GROUPS = 800  # максимум запросов на обучающий день для контрольного CatBoost
HISTORY_LENGTH = 10
BATCH_SIZE = 32
MAX_LENGTH = 512
WORKERS = 3
SEED = 42
'''),
    markdown("""## Подготовка окружения

Проверьте, что ноутбук видит GPU, а компилятор и зависимости доступны. Если нужно установить пакеты, ячейка добавит только отсутствующие или слишком старые версии. На рабочем диске должно быть около 25 ГБ свободного места для обработки без кеша."""),
    code('''from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os
import shutil
import subprocess
import sys

from packaging.version import Version
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Включите GPU в настройках Kaggle и перезапустите сессию.")
if not shutil.which("c++") and not os.environ.get("CXX"):
    raise RuntimeError("Требуется компилятор C++17.")

required = {
    "numpy": "1.26",
    "polars": "1.31",
    "pyarrow": "17",
    "catboost": "1.2",
    "lightgbm": "4.5",
    "transformers": "4.51",
}
missing = []
for name, minimum in required.items():
    try:
        good = Version(version(name)) >= Version(minimum)
    except PackageNotFoundError:
        good = False
    if not good:
        requirement = f"{name}>={minimum}"
        if name == "transformers":
            requirement += ",<5"
        missing.append(requirement)

if missing:
    if not INSTALL_MISSING:
        raise RuntimeError(f"Установите зависимости или включите INSTALL_MISSING: {missing}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

print("Python", sys.version.split()[0])
print("GPU", torch.cuda.get_device_name(0))
for name in required:
    print(name, version(name))
'''),
    code(f'''# Найти данные и распаковать встроенный код.
import base64
import hashlib
import io
import zipfile

input_root = Path("/kaggle/input")
files = ("catalog.parquet", "history.parquet", "requests.parquet", "requests_extra.parquet")
if DATA_DIR:
    source = Path(DATA_DIR).resolve()
else:
    matches = sorted({{p.parent for p in input_root.rglob("history.parquet") 
                      if all((p.parent / name).is_file() for name in files)}})
    if len(matches) != 1:
        raise ValueError(f"Укажите DATA_DIR. Найдено папок с полным набором: {{len(matches)}}")
    source = matches[0]
if not all((source / name).is_file() for name in files):
    raise ValueError(f"В {{source}} должны быть все четыре исходных Parquet.")

workspace = Path(WORK_DIR)
workspace.mkdir(exist_ok=True, parents=True)
free_gb = shutil.disk_usage(workspace).free / 1e9
print("Данные:", source, "| Рабочий диск, ГБ:", round(free_gb, 1))

embedded = {encoded!r}
archive = base64.b64decode(embedded)
assert hashlib.sha256(archive).hexdigest() == {checksum!r}
with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
    bundle.extractall(workspace)

if CACHE_DIR and not Path(CACHE_DIR).is_dir():
    raise FileNotFoundError(CACHE_DIR)
if MODEL.startswith("/") and not (Path(MODEL) / "config.json").is_file():
    raise FileNotFoundError("MODEL должен указывать на папку с config.json и весами Qwen.")
'''),
    markdown("""## Запуск

Сначала готовятся временные кандидаты и расширенные цели, затем обучаются исходный ансамбль и контрольный CatBoost. Qwen независимо оценивает пары «запрос — кандидат» в перемешанном порядке. Метки будущих контактов используются только для обучения на ранних днях и офлайн-оценки поздних дней. Qwen получает только допороговые признаки."""),
    code('''env = {
    **os.environ,
    "PYTHONPATH": str(workspace / "src"),
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "6",
    "POLARS_MAX_THREADS": "6",
    "TOKENIZERS_PARALLELISM": "false",
    "MPLCONFIGDIR": str(workspace / "artifacts" / "mpl"),
}
args = [
    sys.executable, "-u", "experiment.py",
    "--data", str(source), "--model", MODEL,
    "--queries", str(QUERIES), "--top-k", str(TOP_K), "--fit-groups", str(FIT_GROUPS),
    "--history-length", str(HISTORY_LENGTH), "--batch-size", str(BATCH_SIZE),
    "--max-length", str(MAX_LENGTH), "--workers", str(WORKERS), "--seed", str(SEED),
]
if CACHE_DIR:
    args += ["--cache", CACHE_DIR]
if MODEL_REVISION:
    args += ["--revision", MODEL_REVISION]
destination = Path(RESULTS_DIR)
destination.mkdir(exist_ok=True, parents=True)
from time import time_ns
started = time_ns()
try:
    subprocess.run(args, cwd=workspace, env=env, check=True)
finally:
    for name in ("qwen-report.json", "qwen-metrics.csv"):
        report = workspace / "artifacts" / name
        if report.is_file() and report.stat().st_mtime_ns >= started:
            shutil.copy2(report, destination / name)
'''),
    markdown("""## Результат

Смотрите **expanded_ndcg10**. `oracle_topK` показывает потолок при идеальной сортировке выбранных кандидатов и не участвует в выборе. `candidate_recall100` одинаков для всех ранжировщиков. Отдельно показаны число запросов с одними холодными целями и интервал парной разницы для выбранной смеси.

Из отчёта на дне −2 особенно важны две вещи. Проходит ли выбранный вариант сравнение с исходным ансамблем и добавляет ли Qwen качество поверх CatBoost на тех же входах."""),
    code('''import json
import polars as pl

metrics_path = destination / "qwen-metrics.csv"
report_path = destination / "qwen-report.json"
report = json.loads(report_path.read_text())
print("Выбор по дням −4 и −3", report["selected_on_days_minus_4_minus_3"])
print("Ревизия Qwen", report["qwen_revision"])
with pl.Config(tbl_rows=30, tbl_cols=10):
    print(pl.read_csv(metrics_path).sort(["day", "expanded_ndcg10"], descending=[False, True]))
for day, values in report["days"].items():
    print(day, "запросов", values["sampled_queries"], "только холодных", values["cold_only_queries"],
          "полнота", round(values["candidate_recall100"], 5),
          "дельта и 95% ДИ", values.get("selected_delta_bootstrap95"))
print("Файлы", metrics_path, report_path)
'''),
]
notebook={"cells":cells,"metadata":{
    "kernelspec":{"display_name":"Python 3", "language":"python", "name":"python3"},
    "language_info":{"name":"python"},
},"nbformat":4,"nbformat_minor":4}
target=folder/"avito-qwen-reranker.ipynb"
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
with ZipFile(BytesIO(blob)) as archive:
    assert archive.testzip() is None
    assert all(name.endswith((".py",".cpp")) and "access_token" not in name for name in archive.namelist())
print(target, target.stat().st_size, "bytes")
