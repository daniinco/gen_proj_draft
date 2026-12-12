# Источники данных и весов

Основной набор — [Russian License Plates Detector v2, RU ANRP](https://universe.roboflow.com/ru-anrp/russian-license-plates-detector/dataset/2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Чтобы получить данные, скачайте оригинальный экспорт COCO JSON и подготовьте его по [инструкции детектора](detector/README.md).

В отчете доступны [ID кадров по выборкам](report/split_ids_v2.csv) и [параметры разбиения с контрольной суммой архива](report/data_split_v2.json). Рабочие изображения, разметка и оригинальный ZIP хранятся локально.

Для отдельного технического пилота использован [Car_plate_detecting_dataset, AY000554](https://huggingface.co/datasets/AY000554/Car_plate_detecting_dataset) на основе AUTO.RIA Numberplate Dataset, © 2018–2024 ARS Online OU, [CC BY 4.0](https://huggingface.co/datasets/AY000554/Car_plate_detecting_dataset/blob/main/license.txt). Метрики пилотов приведены в [разделе отчета](report/detection.md).

Начальный `weights/yolo11n.pt` получен из [релиза Ultralytics YOLO11](https://github.com/ultralytics/assets/releases/tag/v8.3.0). `best.pt` и `last.pt` получены дообучением этих весов на реальных кадрах v2. Для модели и контрольных точек применяются условия [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11#what-license-does-yolo11-use), копия [AGPL-3.0](licenses/ULTRALYTICS-AGPL-3.0.txt) прилагается. Код и конфигурация обучения находятся в `detector`.
