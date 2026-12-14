# Генерация российских номеров для обучения детектора

Исследуем, помогает ли синтетика находить номера на фотографиях автомобилей. **H1:** сравнение пригодности и реалистичности генерации без адаптера (C) и с адаптером (D): img2img, text2img и ControlNet. **H2:** сравнение YOLO11n на реальных данных (A), с процедурными вставками (B), с диффузионными вставками (C/D).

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

**Обе серии экспериментов завершены.** Сравнены LoRA, DoRA и LoCon; после диагностики добавлены text2img и ControlNet с исходным LoCon. В новой H1 одновременно пригодны и реалистичны 99/100 text2img и 95/100 ControlNet изображений по оценке одного AI-ассистента. Независимой человеческой H1-валидации нет. Улучшение внешнего вида не дало преимущества детектору: средний mAP@50–95 — 0,7417 у реальных данных, 0,7125 у text2img + LoCon и 0,7036 у ControlNet + LoCon. Повторный test носит исследовательский характер.

**[Итоговый отчёт с иллюстрациями](report/final_v2_20261213/otchet.md)** · [Базовая модель и LoCon: примеры](report/final_v2_20261213/base_vs_locon.png) · [Исходная серия](report/experiments_20261213/README.md) · [Диагностика](report/revision_20261213/diagnostika.md). Персональный вклад авторов нужно уточнить перед сдачей.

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

Основной эксперимент теперь сравнивает **LoRA, DoRA и LoCon**. Для каждого проверяются rank 8/16 и learning rate 5e-5/1e-4 короткими запусками; лучший рецепт проходит 3 folds и подбор strength на dev. H1 остаётся отдельной итоговой оценкой.

```bash
python generator/run.py prepare --crops data/crops --splits report/split_ids_v2.csv --out runs/role2/data
python generator/run.py comparison-init --data runs/role2/data --templates data/templates/templates.csv --out runs/role2/comparison
CUDA_VISIBLE_DEVICES=0 python generator/run.py comparison-run --comparison runs/role2/comparison --device cuda:0 --deadline 2026-12-13T10:30:00+03:00
```

Если нужно завершить всё обучение до ручной оценки, запустите `comparison-refit` с теми же `--comparison`, `--device` и `--deadline`: финальные веса всех трёх методов обучатся по бюджету CV и будут переиспользованы позже. Этот этап не открывает H1.

После независимых dev-оценок и `h1-report` для каждого trial:

```bash
python generator/run.py comparison-select --comparison runs/role2/comparison
CUDA_VISIBLE_DEVICES=0 python generator/run.py comparison-final --comparison runs/role2/comparison --device cuda:0 --deadline 2026-12-13T10:30:00+03:00
```

После H1-оценок всех методов:

```bash
python generator/run.py comparison-report --comparison runs/role2/comparison --out runs/role2/comparison-report --pdf
```

**До первого запуска:** измерьте скорость коротким пилотом и зафиксируйте посильный бюджет. Полная сетка — до 15 000 шагов и 27 dev-пакетов, которые требуют двух оценщиков. Автоматическая остановка по сроку сохраняет возможность продолжения, но не гарантирует завершение всего эксперимента. Дата в примере относится к завершённому запуску; для новых запусков замените её.

Подробные правила отбора, оценки, продолжения и ограничения сравнения — [generator/COMPARISON.md](generator/COMPARISON.md). Прежний эксперимент с одним методом поддерживается командами `study-*`, описанными в [generator/README.md](generator/README.md). При новых полях конфигурации создайте новый study; старые протоколы не изменяйте.

## Вставки и детектор

B уже подготовлен. `runs/role2/comparison/handoff.json` указывает выбранный по dev метод и пути C/D относительно comparison. В командах ниже замените `SELECTED_VARIANT` на него:

```bash
python compositor/insert_plates.py --mode C --generations runs/role2/comparison/studies/SELECTED_VARIANT/final/production/train/C
python compositor/insert_plates.py --mode D --generations runs/role2/comparison/studies/SELECTED_VARIANT/final/production/train/D
python detector/run.py prepare --data data/detector --out runs/detector --modes A B C D
python detector/run.py train --data data/detector --out runs/detector --modes A B C D --device 0
python detector/run.py evaluate --out runs/detector --modes A B C D --device 0
```

До готовности C/D можно запускать A/B с `--modes A B`. Во всех режимах одинаковый бюджет обучения; H2 использует все 350 фиксированных вставок **без визуального отбора**, чтобы не подбирать обучающую синтетику по результату. Ручная оценка качества проводится отдельно на H1. Если потребуется исследовать фильтрацию, это отдельный протокол с общим списком ID для B/C/D.

Геометрия, фоны, шаблоны, настройки композитинга и код фиксируются в `data/insertions/compositing_protocol.json`. У C/D дополнительно проверяется единый протокол генерации. Изменение условий требует новой согласованной версии B/C/D. Код не объединяет результаты несовместимых версий.

## Итоговый PDF

После реальных H1 и завершения всех режимов детектора:

```bash
python tools/build_report.py --generator runs/role2/comparison-report --detector runs/detector \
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

## Повторная серия после диагностики генерации

Добавлены генерация из шума и ControlNet по контурам, проверка согласованности разрешения адаптера и протоколы новой оценки. Первоначальные результаты остаются отдельным завершённым экспериментом. [Описание новой серии](docs/REVISION_20261213.md) · [Настройки и команды](generator/README.md#повторная-серия-генерация-из-шума-и-по-контурам).
