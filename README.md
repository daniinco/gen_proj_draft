# Генерация российских номеров для обучения детектора

Исследуем, помогает ли синтетика находить номера на фотографиях автомобилей. Генерируем кропы номерных табличек, вставляем их в реальные кадры и обучаем YOLO11n. **H1** оценивает пригодность и реалистичность генерации; **H2** — пользу для детектора на реальных данных.

Конвейер: `compositor/` → `generator/` → `compositor/` → `detector/`. Роза отвечает за данные и композитинг, Даниил — за генератор, Елизавета — за детектор. [Вклад и AI-помощь](docs/CONTRIBUTIONS.md).

## Результаты и материалы

**[Актуальный отчёт с изображениями](report/final_v2_20261213/otchet.md)** · [Протокол технической проверки](docs/submission_verification.json) · [Сценарий защиты](docs/DEFENSE.md).

Сравнены LoRA, DoRA и LoCon. После диагностики добавлены генерация из шума и ControlNet с исходным LoCon. В новой H1 одновременно пригодны и реалистичны 99/100 text2img и 95/100 ControlNet изображений по оценке AI-ассистента Астры. Команда дополнительно проверила согласованность оценок глазами; отдельная независимая человеческая разметка и численное согласие не фиксировались.

Улучшение внешнего вида не дало преимущества детектору. Средний mAP@50–95 составил **0,7417 у реальных данных**, 0,7125 у text2img + LoCon и 0,7036 у ControlNet + LoCon. Причину снижения mAP установить не удалось. Обе серии H2 оценивали на одних и тех же 250 фотографиях, поэтому для независимой проверки выводов нужен новый набор данных.

[Примеры базовой модели и LoCon](report/final_v2_20261213/base_vs_locon.png) · [Отказы генератора](report/final_v2_20261213/images/failures.png) · [Исходная серия](report/experiments_20261213/README.md) · [Диагностика](report/revision_20261213/diagnostika.md).

Актуален Markdown-отчёт. Старый PDF относится к исходной серии; перед сдачей требуется экспорт утверждённой актуальной версии.

## Готовые веса: быстрый запуск

[Скачать ZIP с Google Диска](https://drive.google.com/drive/folders/1qgigOf7bAB33MkxIkfMRhQL7CZxXp9Wc?usp=drive_link) · **[Как распаковать веса и запустить генератор или детектор](docs/USING_WEIGHTS.md)**. Для первого text2img-примера и детекции на своей фотографии датасет проекта не нужен. Метаданные адаптеров восстанавливаются из репозитория.

## Воспроизведение

Для запуска на подготовленных данных нужны два архива из таблицы. Их передаёт Даниил. [Пошаговая инструкция](docs/REPRODUCE.md)

| Пакет | Содержимое |
|---|---|
| `project-data-20261214.tar.gz` | 500/120/250 реальных кадров; 207 кропов, из них 145 отобранных; 350 train + 100 H1-шаблонов; 350 вставок B; таблицы и протоколы |
| `project-reproduction-20261214.tar.gz` | 3 адаптера, 24 детектора, новые dev/H1-входы, сохранённые production C/D и полная H1-галерея |

Для **подготовки данных с нуля** нужны исходные фотографии и разметка **COCO JSON** из Russian License Plates Detector v2. Исходный экспорт будет доступен в папке Google Диска. Распакуйте его в `Russian_License_Plates_Detector_v2_accurate_polygon_annotation_coco/` в корне проекта для извлечения кропов. [Папка с сырыми данными](https://drive.google.com/drive/folders/1qgigOf7bAB33MkxIkfMRhQL7CZxXp9Wc) · [Подготовка из COCO](docs/REPRODUCE.md#подготовка-данных-из-исходного-coco)

Реестры и контрольные суммы: [data](docs/data_inventory.json), [assets](docs/reproduction_inventory.json), [архивы](docs/submission_packages.json). Источники и условия использования: [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md), [риски и этика](docs/ETHICS.md).

Чтобы импортировать готовые пакеты после установки зависимостей, выполните команды из корня проекта.

```bash
python tools/data_bundle.py import --archive /path/project-data-20261214.tar.gz
python tools/data_bundle.py import --inventory docs/reproduction_inventory.json --archive /path/project-reproduction-20261214.tar.gz
python tools/check_project.py --require-complete
python tools/audit_submission.py
python tools/build_demo.py --out artifacts/submission_demo
```

Откройте `artifacts/submission_demo/index.html`: все 500 примеров доступны офлайн с фильтром по режиму, ID и отказам. Это просмотр сохранённых результатов, не новый инференс.

`tools/reproduce.py` запускает сохранённые рецепты `img`, `text`, `control` в отдельных каталогах. Поддерживаются повторная генерация, восстановление сохранённых кропов, вставки, обучение детектора и переоценка его весов. Реальные конфигурации закреплены в `configs/reproduction/`, включая **10 эпох** H2 и точную ревизию SD 1.5. Команды — в [REPRODUCE.md](docs/REPRODUCE.md).

## Код и проверки

- [Композитор](compositor/README.md): данные, геометрия, общий протокол B/C/D.
- [Генератор](generator/README.md), [сравнение адаптеров](generator/COMPARISON.md): обучение, CV, H1, альтернативные рецепты.
- [Детектор](detector/README.md): train/validation/test, mAP, пороговые метрики.
- [Ограничения](docs/KNOWN_ISSUES.md), [статус](docs/STATUS.md).

```bash
python -m pytest compositor/tests -q
python -m pytest detector/tests -q
python -m pytest generator/tests -q
python -m pytest tools/tests -q
```

Наборы запускаются отдельными командами из корня: старые модули используют одноимённые `data.py`. Успешные технические тесты не подменяют эксперимент. Исходные данные и результаты сохраняются; новые запуски не должны перезаписывать завершённые.
