# Генерация российских номеров для обучения детектора

Исследуем, помогает ли синтетика находить номера на фотографиях автомобилей. **H1:** сравнение пригодности img2img без LoRA (C) и с LoRA (D). **H2:** сравнение YOLO11n на реальных данных (A), с процедурными вставками (B), с диффузионными вставками (C/D).

Рабочий конвейер: `compositor/` → `generator/` → `compositor/` → `detector/`. Дублирующий `generator_synthetic_data/` объединён с `compositor/`: используются один прямоугольный формат и одни ID. [Текущий статус](docs/STATUS.md) · [Ограничения](docs/KNOWN_ISSUES.md) · [Данные и лицензии](DATA_AND_WEIGHTS.md).

## Что подготовлено

| Вход | Текущая версия |
|---|---|
| Реальные фотографии + YOLO | 500 train / 120 validation / 250 test |
| Кропы LoRA | 145 отобранных PNG 512×128 из 145 train-кадров |
| Шаблоны | 350 train + 100 независимых H1, PNG 512×128 |
| Слоты вставки | 350 фиксированных train-кадров |
| B | 350 пересозданных кадров и 391 рамка |
| Начальные веса детектора | `weights/yolo11n.pt` |

Разбиение и исходные фотографии сохранены. Исправлена одна пропущенная рамка только в train. Вырезки проверены визуально ассистентом, решения записаны в `docs/crop_quality_review.csv`; это не человеческая оценка H1. В архиве сохранена исходная передача. Данные не включены в Git.

**Реальные обучения и итоговые H1/H2 ещё не выполнены.** Готовность к запуску не означает готовность результатов к защите.

## Установка

Все команды — из корня репозитория. Python 3.12. Зависимости трёх частей согласованы; достаточно одного окружения.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# На A100 с совместимым драйвером CUDA 12.6:
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Для CPU-проверок используйте CPU-сборку PyTorch (`--index-url https://download.pytorch.org/whl/cpu`). На macOS установите PyTorch из обычного PyPI. На виртуалке нужна одна A100 на процесс. Распределённое обучение не используется. Базовая Stable Diffusion 1.5 скачивается при первом запуске; для офлайн-работы заранее заполните кеш (см. [инструкцию генератора](generator/README.md)).

## Перенос данных на виртуалку

В текущей локальной папке данные уже собраны. Из неё:

```bash
python tools/data_bundle.py verify
python tools/data_bundle.py export --archive artifacts/project-data.tar.gz
```

Передайте архив вместе с кодом. После клонирования той же версии репозитория:

```bash
python tools/data_bundle.py import --archive /path/to/project-data.tar.gz
python tools/check_project.py --require-complete
```

Импорт проверяет состав и SHA-256 по версионируемому `docs/data_inventory.json`, не перезаписывает отличающиеся данные и не извлекает посторонние пути. Обычный `git clone` не содержит фотографий. `data_bundle.py index` нужен разработчику только при намеренном выпуске новой версии данных.

Исходный COCO-архив для запуска на **готовом пакете** не нужен. Он требуется лишь для повторного извлечения полигонов/кропов с нуля. Инструкция — в [compositor/README.md](compositor/README.md).

## Генератор и H1

```bash
python generator/run.py prepare --crops data/crops --splits report/split_ids_v2.csv --out runs/role2/data
python generator/run.py train --data runs/role2/data --config generator/pilot.yaml --out runs/role2/pilot --device cuda:0
python generator/run.py study-init --data runs/role2/data --templates data/templates/templates.csv --out runs/role2/study
python generator/run.py study-run --study runs/role2/study --device cuda:0
```

После `study-run` два человека независимо оценивают dev-пакеты. Для каждого trial выполняется `h1-report`; после согласования всех оценок:

```bash
python generator/run.py study-select --study runs/role2/study
python generator/run.py study-final --study runs/role2/study --device cuda:0
```

Это запускает финальное обучение и создаёт `final/production/train/C/`, `D/`, а также H1-пакеты. После независимой оценки H1:

```bash
python generator/run.py study-report --study runs/role2/study --out runs/role2/study-report --pdf
```

Пошаговое описание оценок, восстановления после прерывания и параметров — в [generator/README.md](generator/README.md). Нельзя использовать H1 для подбора параметров. Все генерации, включая брак, сохраняются в знаменателе.

## Вставки и детектор

B уже подготовлен. После получения production-генераций:

```bash
python compositor/insert_plates.py --mode C --generations runs/role2/study/final/production/train/C
python compositor/insert_plates.py --mode D --generations runs/role2/study/final/production/train/D
python detector/run.py prepare --data data/detector --out runs/detector --modes A B C D
python detector/run.py train --data data/detector --out runs/detector --modes A B C D --device 0
python detector/run.py evaluate --out runs/detector --modes A B C D --device 0
```

До готовности C/D можно запускать A/B с `--modes A B`. Во всех режимах одинаковый бюджет обучения; H2 использует все 350 фиксированных вставок **без визуального отбора**, чтобы не подбирать обучающую синтетику по результату. Ручная оценка качества проводится отдельно на H1. Если потребуется исследовать фильтрацию, это отдельный протокол с общим списком ID для B/C/D.

Геометрия, фоны, шаблоны, настройки композитинга и код фиксируются в `data/insertions/compositing_protocol.json`. У C/D дополнительно проверяется единый протокол генерации. Изменение условий требует новой согласованной версии B/C/D. Код не объединяет результаты несовместимых версий.

## Итоговый PDF

После реальных H1 и завершения всех режимов детектора:

```bash
python tools/build_report.py --generator runs/role2/study-report --detector runs/detector \
  --out report/final --authors 'Имя участника 1' 'Имя участника 2' 'Имя участника 3'
```

Сборщик требует реальные сохранённые результаты, одинаковые тестовые данные/бюджеты и минимум два общих seed; по умолчанию ожидаются 42, 137, 2026. Получаются `report.pdf`, `report.md`, график H2 и реестр источников. Перед сдачей авторы дополняют персональный вклад, интерпретацию результатов, проверяют весь PDF и ограничения. Отсутствующие результаты не заменяются заглушками.

## Проверки

```bash
python -m pip install -r requirements-test.txt
python -m pytest compositor/tests -q
python -m pytest detector/tests -q
python -m pytest generator/tests -q
python -m pytest tools/tests -q
python tools/check_project.py --require-complete
```

Наборы тестов запускаются отдельными командами: старые модули разных участников используют одноимённые `data.py`. Проверяются геометрия, края вставки, фиксация протоколов, расчёт метрик, LoRA/resume, сквозная передача Diffusers → вставки → YOLO, отчёты и перенос данных. Маленькая случайная модель и искусственные оценки в тестах не являются экспериментальными результатами.
