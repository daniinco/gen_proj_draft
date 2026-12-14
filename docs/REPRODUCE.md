# Воспроизведение итогового эксперимента

Если скачан `model-weights-only.zip` с Google Диска, начните с [инструкции использования готовых весов](USING_WEIGHTS.md). Это отдельный путь для инференса, не импорт полного reproduction-пакета.

Рабочий корень — каталог репозитория `united`. Проверенный стек: Python 3.12, PyTorch 2.8.0, Diffusers 0.35.1, PEFT 0.17.1, Ultralytics 8.3.228. Для генерации/обучения использовалась одна A100; побитовое совпадение между разными GPU/библиотеками не гарантируется. Окружение реального запуска: `report/final_v2_20261213/evidence/final_environment.json`.

## 1. Получить код и два отдельных пакета

Даниил передаёт проверяющему вместе с кодом:

| Пакет | Содержимое | Реестр в Git |
|---|---|---|
| `project-data-20261214.tar.gz` | 870 реальных кадров и разметка, 207 исходных кропов (145 выбраны флагом `for_lora`), 450 шаблонов, B, слоты и протоколы | `docs/data_inventory.json` |
| `project-reproduction-20261214.tar.gz` | 3 финальных адаптера, 24 лучших детектора (8 условий × 3 seed), начальный YOLO, новые dev/H1-входы, сохранённые production C/D всех трёх рецептов, все 500 новых H1-кропов и оценки | `docs/reproduction_inventory.json` |

**Клонирование GitHub не скачивает эти пакеты. Публичного URL для них пока нет.** Без передачи пакетов инструкции не обеспечивают доступ к точным данным/весам. Источники и условия использования: [ETHICS.md](ETHICS.md). Архивы исключены из Git, но являются частью сдаваемого комплекта. Контрольные суммы полных архивов: `docs/submission_packages.json`; каждый файл дополнительно проверяется по реестру.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# CUDA-сборка для A100; CPU/macOS установка описана в README.
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -r requirements-test.txt
python tools/data_bundle.py import --archive /path/project-data-20261214.tar.gz
python tools/data_bundle.py import --inventory docs/reproduction_inventory.json --archive /path/project-reproduction-20261214.tar.gz
python tools/data_bundle.py verify
python tools/data_bundle.py verify --inventory docs/reproduction_inventory.json
python tools/check_project.py --require-complete
python tools/audit_submission.py
```

Базовая SD 1.5 и ControlNet не дублируются в архиве. Их исходники закреплены в `configs/reproduction/{img,text,control}.json`: SD commit `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`, ControlNet commit `115a470d547982438f70198e353a921996e2e819`. При первой генерации нужен интернет для Hugging Face или заранее заполненный кеш. Это не обучение новых весов.

### Подготовка данных из исходного COCO

Для подготовки с нуля скачайте исходный экспорт **Russian License Plates Detector v2 в формате COCO JSON** с фотографиями и разметкой. Экспорт будет доступен в общей папке Google Диска. Для повторения разбиения из отчёта сверьте SHA-256 исходного ZIP с полем `archive_sha256`. [Сырые данные](https://drive.google.com/drive/folders/1qgigOf7bAB33MkxIkfMRhQL7CZxXp9Wc) · [Контрольная сумма и параметры разбиения](../report/data_split_v2.json)

1. Распакуйте копию экспорта в каталог `Russian_License_Plates_Detector_v2_accurate_polygon_annotation_coco/` в корне проекта. Внутри должны быть папки `train/`, `valid/` и `test/` с фотографиями и файлом `_annotations.coco.json` в каждой. Для другого пути укажите `coco_root` в копии `compositor/config.yaml`.
2. Передайте исходный ZIP конвертеру, чтобы собрать базовую выборку A в новом каталоге.

   ```bash
   python detector/prepare_roboflow.py /path/to/roboflow-v2.zip runs/from_coco/detector
   ```

3. В копии конфига композитора задайте `detector_data: runs/from_coco/detector` и `manifest: runs/from_coco/detector/split_manifest.csv`. Продолжите с извлечения кропов, подготовки шаблонов и вставок B в новых выходных каталогах. [Инструкция композитора](../compositor/README.md#пересоздание-с-нуля)

Готовый `project-data-20261214.tar.gz` уже содержит отобранные кропы и исправленную обучающую разметку эксперимента. Для повторения метрик с сохранёнными весами используйте этот пакет и архив воспроизведения из таблицы выше.

## 2. Проверить готовые результаты без GPU

```bash
python tools/build_demo.py --out artifacts/submission_demo
```

Откройте `artifacts/submission_demo/index.html`: все 500 H1-кропов доступны без сервера и сети, с фильтром по режиму, ID и отказам. Оценки сохранённые, не генерируются заново. `tools/audit_submission.py` пересчитывает сводные H1 и mAP/SD H2 из исходных таблиц; это проверка арифметики, а не новый инференс.

## 3. Повторить H2 на сохранённых генерациях

Пример для text2img; для других рецептов замените `text` на `img` или `control`. Для каждого рецепта используется отдельный каталог. `init` не перезаписывает существующий запуск, `restore-generations` не перезаписывает генерацию.

```bash
python tools/reproduce.py init --recipe text
python tools/reproduce.py restore-generations --recipe text
python tools/reproduce.py insert --recipe text
python tools/reproduce.py prepare --recipe text
# Выберите одну ветку: повторить инференс готовых весов…
python tools/reproduce.py restore-weights --recipe text
python tools/reproduce.py evaluate --recipe text --device cuda:0
```

Либо в **новом** каталоге после `prepare` вместо `restore-weights` запустите:

```bash
python tools/reproduce.py train --recipe text --device cuda:0
python tools/reproduce.py evaluate --recipe text --device cuda:0
```

Бюджет отчёта составляет 10 эпох по 1000 предъявлений, batch 8 и 1250 обновлений на запуск. Используются seed 42, 137 и 2026. A/B общие для рецептов, поэтому их повторы не считаются независимыми наблюдениями.

`restore-weights` сверяет параметры и SHA-256 начальных весов YOLO11n с [протоколом H2](h2_run_20261213.json). Для каждой из 12 моделей команда проверяет `trained.json` по [реестру](reproduction_inventory.json), контрольную сумму `best.pt` и соответствие подготовленным данным. После успешной проверки и копирования весов она создаёт `detector/protocol.json` в каталоге запуска.

**Если старая версия остановилась с `Train before evaluating.` после восстановления весов**, повторите только две команды из корня проекта. Укажите прежние `--recipe` и `--out`. Для стандартного каталога `text` на CPU команды выглядят так.

```bash
python tools/reproduce.py restore-weights --recipe text --out runs/reproduction/text
python tools/reproduce.py evaluate --recipe text --out runs/reproduction/text --device cpu
```

Если все 12 папок с весами и `trained.json` уже на месте, повторно распаковывать архив и обучать детектор не нужно. При несовпадении протокола, данных или весов восстановление остановится и сохранит существующие файлы. Для чистого запуска используйте отдельный `--out` с этапа `init`.

`evaluate` выбирает порог уверенности на validation и вычисляет метрики на test. Если в каталоге уже есть согласованные результаты, команда их пропускает. Для нового инференса используйте новый `--out`.

## 4. Повторить генерацию с готовым LoCon

В новом каталоге вместо `restore-generations`:

```bash
python tools/reproduce.py init --recipe text --out runs/reproduction/text_new
python tools/reproduce.py generate --recipe text --out runs/reproduction/text_new --device cuda:0
python tools/reproduce.py h1 --recipe text --out runs/reproduction/text_new --device cuda:0
python tools/reproduce.py insert --recipe text --out runs/reproduction/text_new
python tools/reproduce.py prepare --recipe text --out runs/reproduction/text_new
```

Новые PNG могут иметь другие хеши на другом стеке: в этом случае старые веса H2 не прикрепляются к новым данным через `restore-weights`; обучите новый детектор. Для H1-оценок других изображений нужна новая оценка: копировать старый CSV на новые PNG нельзя. `img` в новой H1 генерирует только D-baseline, остальные рецепты — C/D.

## 5. Повторить обучение адаптера

```bash
python generator/run.py prepare --crops data/crops --splits report/split_ids_v2.csv --out runs/refit/data
python generator/run.py train --data runs/refit/data --config configs/reproduction/text.json --out runs/refit/locon --device cuda:0
```

Это финальное обучение LoCon на 145 кропах с уже выбранными параметрами, **не повтор скрининга и CV**. Полный выбор LoRA/DoRA/LoCon описан в `generator/COMPARISON.md`; он требует новых dev-оценок и отдельных каталогов. Скрининг не является nested CV. Нельзя выдавать новую оптимизацию на прежнем test за независимое подтверждение.

## 6. Проверки реализации

```bash
python -m pytest compositor/tests -q
python -m pytest detector/tests -q
python -m pytest generator/tests -q
python -m pytest tools/tests -q
```

Запускать отдельно: у модулей есть одноимённые `data.py`. Успешные технические тесты не заменяют метрики реального эксперимента.
