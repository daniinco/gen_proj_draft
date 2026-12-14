# Источники данных и весов

Готовый ZIP только с весами опубликован в [Google Диске](https://drive.google.com/drive/folders/1qgigOf7bAB33MkxIkfMRhQL7CZxXp9Wc?usp=drive_link). [Инструкция инференса и восстановления метаданных](docs/USING_WEIGHTS.md). Этот ZIP не заменяет полные пакеты данных и результатов для воспроизведения метрик.

Основной набор — [Russian License Plates Detector v2, RU ANRP](https://universe.roboflow.com/ru-anrp/russian-license-plates-detector/dataset/2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Чтобы получить данные, скачайте оригинальный экспорт COCO JSON и подготовьте его по [инструкции детектора](detector/README.md).

В отчёте доступны ID кадров по выборкам и контрольная сумма исходного архива. Для запуска на зафиксированных данных используйте готовый пакет. Для подготовки с нуля исходный COCO ZIP будет доступен в папке Google Диска. [ID кадров](report/split_ids_v2.csv) · [Параметры разбиения и SHA-256](report/data_split_v2.json) · [Исходный экспорт](https://drive.google.com/drive/folders/1qgigOf7bAB33MkxIkfMRhQL7CZxXp9Wc) · [Подготовка данных](docs/REPRODUCE.md#подготовка-данных-из-исходного-coco)

Для отдельного технического пилота использован [Car_plate_detecting_dataset, AY000554](https://huggingface.co/datasets/AY000554/Car_plate_detecting_dataset) на основе AUTO.RIA Numberplate Dataset, © 2018–2024 ARS Online OU, [CC BY 4.0](https://huggingface.co/datasets/AY000554/Car_plate_detecting_dataset/blob/main/license.txt). Метрики пилотов приведены в [разделе отчета](report/detection.md).

Начальный `weights/yolo11n.pt` получен из [релиза Ultralytics YOLO11](https://github.com/ultralytics/assets/releases/tag/v8.3.0). `best.pt` и `last.pt` получены дообучением этих весов на реальных кадрах v2. Для модели и контрольных точек применяются условия [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11#what-license-does-yolo11-use), копия [AGPL-3.0](licenses/ULTRALYTICS-AGPL-3.0.txt) прилагается. Код и конфигурация обучения находятся в `detector`.

Рабочая версия после проверки: 145 отобранных реальных вырезок, 450 шаблонов, 350 процедурных вставок, 870 реальных кадров. Исходные фотографии и splits не менялись; одна train-рамка исправлена по видимому номеру. Реестр исправления — `docs/annotation_corrections.json`, визуальный отбор — `docs/crop_quality_review.csv`. Исторические результаты относятся к прежней версии данных.

Входы Stable Diffusion: предобученная `stable-diffusion-v1-5/stable-diffusion-v1-5` из Hugging Face, конкретная ревизия фиксируется в протоколах. Условия весов — CreativeML Open RAIL-M на странице модели. LoRA обучается отдельно; публикуемые примеры и веса следует проверить на воспроизведение обучающих идентификаторов.

Для обмена внутри команды используйте `tools/data_bundle.py export/import`. В Git находятся код и контрольные суммы; фотографии передаются отдельным архивом той же версии. Архив старых передач не нужен для запуска и не входит в рабочий пакет.

Для повторной серии используется замороженный [ControlNet v1.1 Canny](https://huggingface.co/lllyasviel/control_v11p_sd15_canny/tree/115a470d547982438f70198e353a921996e2e819), commit `115a470d547982438f70198e353a921996e2e819`. В карточке этой версии указана лицензия `openrail`; перед распространением весов сверяйтесь с условиями источника. ControlNet не дообучается и скачивается отдельно. Его вклад отделяется сравнением C/D с одинаковым ControlNet и разным наличием адаптера LoCon.

Подробный состав двух пакетов, их проверка и команды запуска: [REPRODUCE.md](docs/REPRODUCE.md). Риски идентификации и маркировка синтетики: [ETHICS.md](docs/ETHICS.md).
