# Подготовка данных и вставка номеров

Ответственная роль: **Адильханова Роза — данные и композитинг**. Интеграция и запуски выполнены с AI-помощью; [распределение вклада](../docs/CONTRIBUTIONS.md).

Канонический формат: PNG 512×128; ID `tpl_XXXX` для 350 train-шаблонов и `h1_XXXX` для 100 H1-шаблонов. Все команды — из корня проекта, зависимости — `requirements.txt`.

В готовом пакете уже есть реальные фотографии, проверенные кропы, шаблоны, слоты вставки и B. Для обучения повторно готовить их не нужно.

```bash
python compositor/insert_plates.py --mode C --generations runs/role2/study/final/production/train/C
python compositor/insert_plates.py --mode D --generations runs/role2/study/final/production/train/D
```

Принимаются полные production-выходы генератора: PNG, `protocol.json` и `records/`. Проверяются ID, хеши изображений и исходных шаблонов, группа train и одинаковые параметры C/D. H1-вставки запрещены. Фоны и YOLO-разметка берутся из `data/detector/real/train` через фактические подпапки `images/train` и `labels/train`.

В `data/insertions/compositing_protocol.json` фиксируются слоты, фоны, исходная разметка, шаблоны, настройки и контрольные суммы кода вставки. При изменении условий нужно пересоздать B/C/D в новой версии данных. Исходная версия до исправления хранится локально в `archive/handoffs/pre_readiness_fix/`.

## Пересоздание с нуля

Для извлечения кропов нужен исходный COCO-экспорт по `coco_root` в `config.yaml`. Его нет в готовом пакете; это не мешает вставке по сохранённому протоколу. Чтобы исключить перезапись подготовленного исследования, используйте копию конфигурации с новыми `crops_dir`, `templates_dir`, `insertions_dir`, `detector_data`.

```bash
python compositor/extract_crops.py --config /path/to/new-config.yaml
python compositor/render_templates.py --config /path/to/new-config.yaml
python compositor/insert_plates.py --config /path/to/new-config.yaml --mode protocol
python compositor/insert_plates.py --config /path/to/new-config.yaml --mode B
```

После автоматического отбора кропы нужно просмотреть. Текущий `docs/crop_quality_review.csv` относится только к хешам имеющихся 207 файлов и оставляет 145. Воспроизвести его применение: `python tools/apply_crop_review.py`. Новый набор требует новой проверки.

Рендерер использует поставляемый с Matplotlib DejaVu Sans, белое поле региона, чёрные символы, правильный порядок полос флага и допустимые буквы/регионы. Это приближённая процедурная графика, а не сертифицированный шрифт ГОСТ. Цвета по краям при перспективном преобразовании продолжаются за границу изображения: размытие маски больше не подмешивает чёрный фон.

Альтернативный квадратный препроцессор объединён с этим модулем: перенесены отрисовка символов и устойчивое упорядочивание углов. Отдельный квадратный формат 512×512 и `cases.jsonl` больше не являются входами рабочего конвейера.
