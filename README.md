# Синтетические российские номера для обучения детектора

Объединённый проект трёх участников: подготовка данных, генерация номеров через Stable Diffusion 1.5 + LoRA и оценка влияния синтетики на YOLO11n.

Мы проверяем две гипотезы: **H1** — LoRA увеличивает долю пригодных генераций; **H2** — добавление этих изображений улучшает детекцию на реальных фотографиях. Генерируются изображения табличек, которые затем вставляются в существующие train-кадры. [Идея](docs/idea.md) · [План экспериментов](PLAN.md) · [Текущий статус](docs/STATUS.md).

## Структура

```text
united/
├── compositor/       # Участник 1: кропы, шаблоны, вставки — исходный код
├── generator/        # Участник 2: LoRA, CV, C/D, H1 и PDF-раздел
├── detector/         # Участник 3: YOLO и оценка — исходный код
├── data/
│   ├── crops/        # 207 реальных кропов для LoRA + манифест
│   ├── templates/    # 350 train + 100 h1 + CSV
│   ├── insertions/   # Общие слоты B/C/D
│   └── detector/
│       ├── B.yaml
│       ├── synthetic_B/  # 350 кадров и разметка
│       └── real/         # Переданная часть реальных данных
├── weights/          # Начальные веса YOLO11n
├── runs/             # Сохранённые пилоты; новые эксперименты — отдельно
├── report/           # Метрики пилотов, разбиение и текст раздела детекции
├── docs/             # Статус, ограничения, происхождение файлов
├── archive/handoffs/ # Прежние data 2 и data 3, исключены из обучения
├── licenses/
└── tools/check_project.py
```

Папка самостоятельна: код и рабочие данные скопированы внутрь, ссылок на соседние каталоги для запуска нет. Исходные передачи за пределами `united/` сохранены. `compositor/` и `detector/`, включая их конфигурации и README, перенесены **без изменения байтов**. Актуальные команды и пути приведены здесь; старое название рабочего каталога в исходных README оставлено как у авторов.

## Что доступно сейчас

| Часть | Состояние |
|---|---|
| Обучение LoRA | Все 207 кропов и манифест на месте; нужен запуск на A100 |
| Входы img2img и H1 | Все 450 шаблонов на месте, известные дефекты сохранены |
| Процедурный набор B | 350 кадров, 391 рамка; передан без изменений |
| Реальная выборка | **Неполная:** train 118/500, val 0/120, test 250/250 |
| Конфигурация A и исходный COCO | Не переданы; также отсутствует полный `split_manifest.csv` |
| C/D, обученная LoRA, итоговый H1/H2 | Ещё не получены |

Известные ошибки шаблонов и композитинга **намеренно не исправлены** при объединении. Их список и ограничения запуска — в [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md). Организационная сборка не означает завершённый эксперимент или готовность полного цикла A–D.

## Окружения

Все команды выполняются из этой папки. Используйте Python 3.12 и **отдельное окружение каждой роли**: версии NumPy, Pillow и других библиотек в исходных requirements различаются. Общий requirements не создавался, чтобы не менять зависимости участников 1 и 3.

| Роль | Окружение | Зависимости и инструкции |
|---|---|---|
| 1 | `.venv-role1` | [compositor/requirements.txt](compositor/requirements.txt), [исходный README](compositor/README.md) |
| 2 | `.venv-role2` | [generator/requirements.txt](generator/requirements.txt), [подробный запуск](generator/README.md) |
| 3 | `.venv-role3` | [detector/requirements.txt](detector/requirements.txt), [исходный README](detector/README.md) |

Пример для участника 2 на A100 с подходящим драйвером CUDA 12.6:

```bash
python3.12 -m venv .venv-role2
source .venv-role2/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r generator/requirements-report.txt
```

## Проверка сборки

Без ML-зависимостей и GPU:

```bash
python3 tools/check_project.py
python3 tools/check_project.py --json
```

Проверяются контрольные суммы всех скопированных файлов, неизменность модулей участников 1/3 и состав данных. Обычная проверка успешна при корректной сборке, но отдельно сообщает о неполноте данных. `--require-complete` дополнительно возвращает ненулевой код при отсутствии входов полного конвейера — **сейчас это ожидаемый результат**.

## Рабочий процесс участника 2

Полная последовательность — в [generator/README.md](generator/README.md). Для исследования добавлены внутренние CV-разбиения по исходным кадрам, выбор чекпоинта, подбор силы img2img на dev, отдельный финальный H1 и сборка PDF-раздела. Исходные splits детектора не меняются.

```bash
python generator/run.py prepare --crops data/crops \
  --splits report/split_ids_v2.csv --out runs/role2/data

# Сначала короткий технический пилот на A100:
python generator/run.py train --data runs/role2/data \
  --config generator/pilot.yaml --out runs/role2/pilot --device cuda:0

python generator/run.py study-init --data runs/role2/data \
  --templates data/templates/templates.csv --out runs/role2/study
python generator/run.py study-run --study runs/role2/study --device cuda:0
```

Далее два человека независимо оценивают все dev-пакеты; `h1-report` сохраняет оценки в `trials/<id>/report`. Только после их согласования:

```bash
python generator/run.py study-select --study runs/role2/study
python generator/run.py study-final --study runs/role2/study --device cuda:0
```

Результаты для вставки: `runs/role2/study/final/production/train/C/` и `D/`, файлы называются по `template_id`. Группа H1 не используется для обучения детектора. После независимой оценки всех финальных H1-пакетов и создания `final/h1/seed_<seed>/report`:

```bash
python generator/run.py study-report --study runs/role2/study \
  --out runs/role2/study-report --pdf
```

Отчёт строится по завершённым запускам и реальным оценкам. Это раздел генератора: его нужно объединить с H2 и остальными разделами команды. CPU-тесты кода пройдены, реальные A100-эксперименты ещё предстоят.

## Передача между ролями

**После пополнения исходных данных роли 1**, в её отдельном окружении, к существующему интерфейсу можно передать результаты генератора:

```bash
python compositor/insert_plates.py --mode C --generations runs/role2/study/final/production/train/C
python compositor/insert_plates.py --mode D --generations runs/role2/study/final/production/train/D
```

Скрипт использует `data/insertions/insertion_protocol.csv` и создаёт `data/detector/C.yaml`, `D.yaml` и соответствующие `synthetic_C/D`. Извлечение кропов и рендер шаблонов при сборке не запускались: существующие изображения и B сохранены как получены.

**После получения полного A и соответствующих режимов**, в окружении участника 3:

```bash
python detector/run.py prepare --data data/detector --out runs/detector --modes A B
python detector/run.py train --data data/detector --out runs/detector --modes A B --device 0
```

Сейчас эти команды блокируются неполнотой A; конфигурации или данные вместо недостающих не выдумывались. Детектор принимает `--device 0`, генератор — `--device cuda:0`. Возможные проблемы совместимости участников 1/3 оставлены для отдельной работы.

## Проверки и происхождение

```bash
# В окружении участника 2:
python -m pip install -r generator/requirements-test.txt
python -m pytest generator/tests -q
```

Сведения о переносе и отличиях нашей части — в [INTEGRATION.md](docs/INTEGRATION.md), полный реестр с хешами — в [provenance.json](docs/provenance.json). Сохранённые пилоты — исторические результаты; содержащиеся в их логах абсолютные пути исходных машин не переписывались. Новые эксперименты запускаются в новых каталогах.

Источники и условия использования данных/весов: [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md). В локальной сборке данные и архив присутствуют, но исключены из Git через `.gitignore`; обычный git clone сам по себе их не переносит.
