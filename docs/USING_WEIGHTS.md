# Запуск готовых весов из Google Диска

Веса: **[папка Google Диска](https://drive.google.com/drive/folders/1qgigOf7bAB33MkxIkfMRhQL7CZxXp9Wc?usp=drive_link)** → файл **`model-weights-only.zip`** (около 153 МиБ). Скачайте именно ZIP-файл внутри папки, а не дополнительный архив всей папки, создаваемый Google Диском.

В ZIP только веса. Метаданные адаптеров и настройки находятся в этом репозитории. Следующие команды проверяют архив, добавляют метаданные и запускают инференс **без повторного обучения**. Для генерации из шума и предсказания на своей фотографии исходный датасет проекта не нужен.

## 1. Код, окружение и распаковка

Команды рассчитаны на Linux и Python 3.12; выполняйте их из корня репозитория. Для генератора рекомендуется NVIDIA GPU с поддержкой BF16, как в исходном запуске на A100. Размер доступной видеопамяти влияет на возможность запуска. Для CPU-проверки детектора GPU не нужен.

```bash
git clone https://github.com/daniinco/gen_proj_draft.git
cd gen_proj_draft
python3.12 -m venv .venv
source .venv/bin/activate

# Для NVIDIA с драйвером, совместимым с CUDA 12.8:
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

# Замените путь на расположение скачанного ZIP:
python tools/prepare_downloaded_weights.py \
  --archive /path/to/model-weights-only.zip \
  --out artifacts/downloaded_weights
```

Для CPU вместо CUDA-строки установите PyTorch из `https://download.pytorch.org/whl/cpu`; на macOS — из обычного PyPI. Ниже CPU поддержан в примере детектора. Конфигурации генерации сохраняют настройки BF16 исходного GPU-эксперимента, поэтому простая замена `cuda:0` на `cpu` не является готовым рецептом запуска генератора.

Скрипт подготовки использует только стандартную библиотеку Python. Он проверяет SHA-256 ZIP и каждого из 28 файлов, затем копирует три `metadata.json` из `configs/weights/`. Существующую выходную папку не перезаписывает. Если архив уже распакован вручную, проще выполнить команду в новую папку. При ошибке контрольной суммы скачайте исходный ZIP заново, не меняйте реестр для обхода проверки.

Проверяемый SHA-256 архива `model-weights-only.zip`:

```text
5a1cd2ec9c5cee89b534e0e78f092d748b049baa482012f755e1d66f0d553aa2
```

Размеры и хеши отдельных файлов находятся в [`configs/weights/manifest.json`](../configs/weights/manifest.json).

## 2. Что находится в папках

После подготовки структура такая:

```text
artifacts/downloaded_weights/
  adapters/
    lora/{pytorch_lora_weights.safetensors,metadata.json}
    dora/{pytorch_lora_weights.safetensors,metadata.json}
    locon/{pytorch_lora_weights.safetensors,metadata.json}
  detectors/
    A/{42,137,2026}/weights/best.pt
    B/{42,137,2026}/weights/best.pt
    C_img/{42,137,2026}/weights/best.pt
    D_img/{42,137,2026}/weights/best.pt
    C_text/{42,137,2026}/weights/best.pt
    D_text/{42,137,2026}/weights/best.pt
    C_control/{42,137,2026}/weights/best.pt
    D_control/{42,137,2026}/weights/best.pt
  initial/yolo11n.pt
```

Фигурные скобки в схеме сокращают список отдельных файлов/папок.

| Папка | Значение |
|---|---|
| `adapters/locon` | Основной адаптер удачной повторной генерации; с него стоит начать |
| `adapters/lora`, `adapters/dora` | Другие финальные адаптеры исходного сравнения |
| `detectors/A` | Детектор, обученный только на реальных данных; лучший средний mAP среди исследованных условий |
| `detectors/B` | Реальные данные + процедурные вставки |
| `detectors/C_*` | Реальные данные + генерации без нашего адаптера |
| `detectors/D_*` | Реальные данные + генерации с LoCon |
| `img`, `text`, `control` | img2img, генерация из шума, генерация с ControlNet |
| `42`, `137`, `2026` | Отдельные seed обучения детектора; это не ансамбль |
| `initial/yolo11n.pt` | Начальная предобученная YOLO11n, не наш дообученный детектор номеров |

## 3. Найти номер на своей фотографии

Самый простой старт — детектор A, seed 42. Этот seed выбран для примера, а не как лучший по test.

```bash
yolo predict \
  model=artifacts/downloaded_weights/detectors/A/42/weights/best.pt \
  source=/path/to/car.jpg \
  device=cpu imgsz=640 conf=0.25 \
  project=runs/weights_demo name=detector
```

Для NVIDIA замените `device=cpu` на `device=0`. В `source` можно указать папку фотографий. Результат с рамками появится в `runs/weights_demo/detector/`; если имя уже занято, Ultralytics может добавить числовой суффикс.

Python-эквивалент:

```python
from ultralytics import YOLO

model = YOLO("artifacts/downloaded_weights/detectors/A/42/weights/best.pt")
results = model.predict("/path/to/car.jpg", device="cpu", imgsz=640, conf=0.25)
print(results[0].boxes.xyxy)  # координаты рамок в пикселях
print(results[0].boxes.conf)  # confidence
```

`conf=0.25` — демонстрационный порог, не зафиксированный оптимум из отчёта. В исследовании порог выбирался отдельно на validation. Детектор выдаёт рамки, **не распознаёт текст номера**. Для других вариантов замените путь `A/42` на нужную папку.

## 4. Сгенерировать четыре номера из шума

Основной рецепт — `configs/reproduction/text.json` с `adapters/locon`. В этом режиме изображение создаётся из шума; значение номера заранее не задаётся.

Существующий интерфейс генератора принимает CSV с ID и PNG. Для text2img PNG задаёт только размер, его пиксели не являются условием генерации. Поэтому для первого запуска можно создать четыре служебные белые картинки; это не обучающие данные и не шаблоны для ControlNet:

```bash
python - <<'PY'
import csv
from pathlib import Path
from PIL import Image

root = Path("runs/weights_demo/input")
root.mkdir(parents=True, exist_ok=True)
with (root / "templates.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["template_id", "pool", "path"])
    writer.writeheader()
    for i in range(4):
        name = f"demo_{i:04d}"
        Image.new("RGB", (512, 128), "white").save(root / f"{name}.png")
        writer.writerow({"template_id": name, "pool": "train", "path": f"{name}.png"})
PY

python generator/run.py generate \
  --templates runs/weights_demo/input/templates.csv \
  --pool train --modes D \
  --adapter artifacts/downloaded_weights/adapters/locon \
  --config configs/reproduction/text.json \
  --out runs/weights_demo/text --device cuda:0
```

Четыре PNG появятся в `runs/weights_demo/text/train/D/`. Для сравнения с базовой SD используйте `--modes C D`: C будет без адаптера, D — с LoCon. ID влияет на воспроизводимый seed, поэтому новые ID дают новые случаи генерации. Не меняйте конфигурацию завершённого запуска в той же папке `--out`; создайте новую.

При первом запуске код скачает базовую **Stable Diffusion 1.5**, commit `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`, с Hugging Face. Нужны интернет и место для кеша модели. В ZIP находится адаптер, а не полная SD; один `.safetensors` без базовой модели не работает.

Для проверки LoRA или DoRA можно заменить путь `adapters/locon`. Настройки этого примера выбраны для LoCon; это не повтор полного сравнения адаптеров исходного исследования.

## 5. Генерация по контурам нарисованного номера

Для ControlNet нужен настоящий рисованный шаблон 512×128, а не белые PNG предыдущего примера. Если получен и импортирован пакет исходных данных проекта:

```bash
python generator/run.py generate \
  --templates data/templates/templates.csv \
  --pool train --limit 4 --modes C D \
  --adapter artifacts/downloaded_weights/adapters/locon \
  --config configs/reproduction/control.json \
  --out runs/weights_demo/control --device cuda:0
```

PNG появятся в `runs/weights_demo/control/train/C/` и `D/`. `--limit 4` — только демонстрация; для полноценного эксперимента используйте все шаблоны и отдельный выходной каталог. Дополнительно скачивается замороженный `lllyasviel/control_v11p_sd15_canny`, commit `115a470d547982438f70198e353a921996e2e819`. В обоих вариантах C/D присутствует ControlNet; только D использует LoCon. Точное совпадение текста не гарантируется.

## 6. Что этот ZIP не заменяет

Для инференса выше достаточно весов, кода и своей картинки (детектор) либо служебного CSV (text2img). Для полного воспроизведения метрик нужны те же данные, разбиения, готовые генерации и протоколы — см. [REPRODUCE.md](REPRODUCE.md). `model-weights-only.zip` нельзя импортировать командой `data_bundle.py`: это другой формат и состав, не полный reproduction-пакет.

Метаданные восстановлены из финальных сохранённых адаптеров, а не подобраны заново. Архив не содержит состояния оптимизатора/RNG адаптера для точного продолжения обучения. Условия исходных моделей и данных сохраняются независимо от отсутствия текстовых лицензий внутри ZIP: [ETHICS.md](ETHICS.md), [DATA_AND_WEIGHTS.md](../DATA_AND_WEIGHTS.md).
