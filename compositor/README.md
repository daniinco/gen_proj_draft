# Данные и композитинг (Роль 1)

Модуль готовит вырезки для LoRA, процедурные шаблоны номеров РФ и YOLO-наборы со вставками для режимов `B` / `C` / `D`.

Запускайте команды **из корня проекта** `CV/final_project/`.

## Окружение

```bash
source .venv/bin/activate
python -m pip install -r compositor/requirements.txt
```

Если `.venv` ещё нет:

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r compositor/requirements.txt
```

## Конфигурация по умолчанию

Файл `compositor/config.yaml`:

| Параметр | Значение |
|---|---|
| Размер вырезок и шаблонов | `512 × 128` |
| Число вставок для `B/C/D` | `350` |
| Шаблоны для H1 | `100` |
| Отбор кадров для вставки | сначала полноразмерные сцены, затем добор крупными планами |
| Seed | `42` |

## Пайплайн

```bash
# 1. Выпрямленные кропы реальных номеров из train + отбор для LoRA
python compositor/extract_crops.py

# 2. Процедурные шаблоны РФ (train + отдельный пул H1)
python compositor/render_templates.py

# 3. Зафиксировать протокол вставок и собрать режим B (шаблонные номера)
python compositor/insert_plates.py --mode B
```

После генераций от Роли 2:

```bash
python compositor/insert_plates.py --mode C --generations data/generations/C
python compositor/insert_plates.py --mode D --generations data/generations/D
```

Файлы в `--generations` должны называться по `template_id` из протокола, например `tpl_0007.png`.

## Что куда отдавать

### Роли 2 (диффузия / LoRA)

| Артефакт | Путь | Назначение |
|---|---|---|
| Кропы для LoRA | `data/crops/lora/*.png` | дообучение SD 1.5 |
| Манифест кропов | `data/crops/crops_manifest.csv` | фильтры и метаданные |
| Шаблоны для генерации | `data/templates/train/*.png` | вход `img2img` для режимов C/D |
| Шаблоны для H1 | `data/templates/h1/*.png` | слепая оценка 100 пар |
| Список шаблонов | `data/templates/templates.csv` | `template_id`, текст, регион |

### Роли 3 (детектор)

| Артефакт | Путь | Назначение |
|---|---|---|
| Протокол вставок | `data/insertions/insertion_protocol.csv` | общие слоты для B/C/D |
| Режим A | `data/detector/A.yaml` | уже готов |
| Режим B | `data/detector/B.yaml` + `data/detector/synthetic_B/` | шаблонные вставки |
| Режимы C/D | появятся после генераций Роли 2 | диффузия без/с LoRA |

`B.yaml` / `C.yaml` / `D.yaml` устроены так, как ожидает `detector/data.py`: `train` = реальные кадры A + синтетические вставки, `val`/`test` = те же, что у A.

## Важные правила

1. Протокол `insertion_protocol.csv` замораживается один раз. Режимы `B`, `C` и `D` должны использовать **одни и те же** `frame_id`, полигоны и `template_id`.
2. В каждом синтетическом кадре заменяется один номер. Его рамка YOLO вычисляется по полигону вставки, а рамки остальных номеров копируются из исходной разметки `real/labels/train/`. Каждый `frame_id` встречается в протоколе один раз.
3. Полигоны читаются из исходного COCO JSON; замкнутая 5-я точка Roboflow отбрасывается автоматически.
4. Сырые фото и генерации остаются локально (`/data/` в `.gitignore`).
