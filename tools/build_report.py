#!/usr/bin/env python3
"""Assemble the team PDF only from completed H1 and paired A/B/C/D experiments."""
import argparse
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'generator'))
from common import read_json, sha256, write_json
from reporting import write_markdown, write_pdf


def build(generator, detector, output, authors, seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    h1 = read_json(generator / 'summary.json')
    provenance = read_json(generator / 'report_provenance.json')
    if h1.get('status') != 'complete' or provenance['summary_sha256'] != sha256(generator / 'summary.json'):
        raise ValueError('H1 must be completed and its report unchanged')
    for relative, expected in provenance['artifacts'].items():
        path = (generator / relative).resolve()
        if not path.is_relative_to(generator.resolve()) or sha256(path) != expected:
            raise ValueError('A generator report artifact changed')
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('At least two distinct, paired detector seeds are required')
    evidence = {'generator_pdf': sha256(generator / 'report.pdf'), 'h1_summary': sha256(generator / 'summary.json')}
    settings = read_json(detector / 'protocol.json')
    evidence['detector_protocol'] = sha256(detector / 'protocol.json')
    rows = []
    for mode in 'ABCD':
        for seed in seeds:
            path = detector / 'evaluation' / mode / str(seed) / 'metrics.json'
            row = read_json(path)
            if row['mode'] != mode or row['seed'] != seed:
                raise ValueError('Metric file is assigned to the wrong experiment')
            info = read_json(detector / 'train' / mode / str(seed) / 'trained.json')
            weights = detector / 'train' / mode / str(seed) / 'weights/best.pt'
            if info['checkpoint_sha256'] != sha256(weights):
                raise ValueError('A detector checkpoint changed')
            if (row['checkpoint_sha256'] != info['checkpoint_sha256'] or
                    row['inventory_sha256'] != info['inventory_sha256'] or
                    row['optimizer_steps'] != info['optimizer_steps']):
                raise ValueError('Metrics do not match the trained detector')
            rows.append(row)
            evidence[str(path.relative_to(detector))] = sha256(path)
    if len({r['test_sha256'] for r in rows}) != 1 or len({r['optimizer_steps'] for r in rows}) != 1:
        raise ValueError('Detector runs need identical test data and optimizer budgets')
    if rows[0]['optimizer_steps'] != settings['epochs'] * settings['samples_per_epoch'] // settings['batch']:
        raise ValueError('Detector optimizer budget differs from its protocol')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'figures').mkdir(exist_ok=True)
    means = [statistics.mean(r['ap50_95'] for r in rows if r['mode'] == mode) for mode in 'ABCD']
    deviations = [statistics.stdev(r['ap50_95'] for r in rows if r['mode'] == mode) for mode in 'ABCD']
    fig, axis = plt.subplots(figsize=(7, 3.2))
    axis.bar(list('ABCD'), means, yerr=deviations, capsize=5, color=['#8594a8', '#64a39b', '#e3b15b', '#487bc4'])
    axis.set(ylabel='mAP@50-95', xlabel='Режим', title='H2: среднее и SD по seed обучения')
    axis.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(output / 'figures/h2.png', dpi=180); plt.close(fig)
    heading = lambda text: dict(kind='heading', text=text)
    paragraph = lambda text: dict(kind='text', text=text)
    table = lambda rows: dict(kind='table', rows=rows)
    intro = [heading('Синтетические российские номера для обучения детектора'),
             paragraph('Авторы: ' + '; '.join(authors)),
             paragraph('Проект по курсу «Генеративные модели компьютерного зрения». Репозиторий: https://github.com/daniinco/gen_proj_draft'),
             heading('Мотивация и постановка задачи'),
             paragraph('Детекция номера позволяет находить область для скрытия персональных идентификаторов на фотографиях объявлений о продаже автомобиля. Исследуется, улучшает ли синтетическая добавка детектор при ограниченной реальной выборке.'),
             paragraph('H1 проверяет пригодность изображений табличек после адаптации Stable Diffusion через LoRA. H2 проверяет влияние синтетики на YOLO11n: A — реальные кадры, B — процедурные вставки, C — диффузия, D — диффузия с LoRA.'),
             heading('Данные и ограничения'),
             paragraph('Источник: Russian License Plates Detector v2, RU ANRP, CC BY 4.0: https://universe.roboflow.com/ru-anrp/russian-license-plates-detector/dataset/2. Фиксированное разбиение: 500 train, 120 validation и 250 test. В наборе есть полные сцены и крупные планы; результат не следует автоматически переносить на все фотографии объявлений.'),
             paragraph('Вырезки для LoRA и фоны синтетики происходят только из train. Контрольные суммы, визуальный отбор кропов и исправление одной пропущенной train-рамки зафиксированы в docs/data_inventory.json, docs/crop_quality_review.csv и docs/annotation_corrections.json. Исходные фотографии и разбиение не менялись.'),
             paragraph('В B/C/D используются общие слоты вставки и одинаковый способ композитинга. Полноценная независимость автомобилей между splits не доказана: группировка по кадрам и визуальным дублям не исключает разные ракурсы одной машины.')]
    h2 = [heading('H2: обучение и оценка детектора'),
          paragraph('Начальные веса YOLO11n, гиперпараметры, число обработанных примеров и шагов оптимизатора фиксируются в протоколе запуска. Для каждого режима используются одинаковые seed. Порог уверенности выбирается только на validation по F1; итоговые метрики считаются на test.'),
          paragraph('Seed обучения: ' + ', '.join(map(str, seeds)) + '. Шагов оптимизатора на запуск: ' + str(rows[0]['optimizer_steps']) + '.'),
          paragraph('При одинаковом числе показов A чаще повторяет реальные кадры, а B/C/D расходуют часть бюджета на синтетику. '
                    'Эксперимент проверяет замену части реальных показов синтетическими при фиксированном бюджете. '
                    'Он не оценивает дополнительное обучение с сохранением всех показов реальных данных.'),
          table([['Параметр детектора', 'Значение']] +
                [[key, settings[key]] for key in ('model', 'imgsz', 'batch', 'epochs', 'samples_per_epoch', 'lr0', 'small_area')]),
          table([['Режим', 'mAP@50-95: среднее', 'SD', 'Train кадров']] +
                [[m, f'{means[i]:.4f}', f'{deviations[i]:.4f}', next(r['unique_train'] for r in rows if r['mode'] == m)] for i, m in enumerate('ABCD')]),
          table([['Режим', 'AP@50', 'Precision', 'Recall', 'Recall мелких']] +
                [[mode] + [f'{statistics.mean(values):.4f}' if (values := [r[key] for r in rows if r['mode'] == mode and r[key] is not None]) else 'Нет объектов'
                            for key in ('ap50', 'precision', 'recall', 'small_recall')] for mode in 'ABCD']),
          dict(kind='image', path='figures/h2.png', text='Одинаковые тестовые изображения и бюджеты обучения; SD не является доверительным интервалом. Дополнительные метрики в таблице усреднены по seed.'),
          heading('Парные различия и обсуждение')]
    for mode in 'ABC':
        deltas = [next(r['ap50_95'] for r in rows if r['mode'] == 'D' and r['seed'] == seed) -
                  next(r['ap50_95'] for r in rows if r['mode'] == mode and r['seed'] == seed) for seed in seeds]
        h2.append(paragraph(f'D − {mode}: средняя разница {100 * statistics.mean(deltas):.2f} п.п., SD парных различий {100 * statistics.stdev(deltas):.2f} п.п.'))
    best_mode = 'ABCD'[max(range(4), key=means.__getitem__)]
    h2.append(paragraph(f'Наибольший средний mAP@50-95 в этом запуске у режима {best_mode}. '
                        f'Разница D относительно A: {100 * (means[3] - means[0]):.2f} п.п. '
                        'Это результат ограниченного бюджета обучения на одном фиксированном разбиении; '
                        'он не доказывает превосходство метода при других данных или длительности обучения.'))
    examples = sorted((detector / 'evaluation' / 'D' / str(seeds[0]) / 'examples').glob('*.jpg'))[:2]
    for index, source in enumerate(examples, 1):
        destination = output / 'figures' / f'h2_error_{index}.jpg'
        shutil.copyfile(source, destination)
        h2.append(dict(kind='image', path=destination.relative_to(output).as_posix(),
                       text=f'Ошибка режима D, seed {seeds[0]}. Голубая рамка — пропуск (FN), красная — ложное срабатывание (FP). '
                            'Реальные номера закрыты после подсчёта метрик. Примеры выбраны по числу ошибок в кадре.'))
    h2.extend([paragraph('Положительная средняя разница сама по себе не доказывает статистическую значимость. Следует рассмотреть вариацию по seed, полноту на мелких номерах и ошибки. Исходные false positive/false negative примеры сохранены в evaluation/<mode>/<seed>/examples; реальные номера в этих превью закрыты.'),
               heading('Заключение и дальнейшие исследования'),
               paragraph(f'Для выбранного по dev адаптера средняя пригодность D на H1 составляет '
                         f'{100 * statistics.mean(r["D_usable"] for r in h1["per_seed"]):.1f}%, '
                         f'а фотореализм — {100 * statistics.mean(r["D_realistic"] for r in h1["per_seed"]):.1f}%. '
                         f'В H2 разница D–A по mAP@50–95 равна {100 * (means[3] - means[0]):.2f} п.п. '
                         'Сохранение формы номера само по себе не доказывает полезность синтетики для детекции.'),
               paragraph('Таблицы H1/H2 показывают измеренные результаты данного протокола. Ограничения: небольшой набор, повторное использование фонов, приблизительный процедурный шрифт, субъективность оценки генераций, малое число seed и отсутствие отдельного теста на фото без номеров. Следующие шаги — новые фоны, группировка по автомобилям и внешний тест.'),
               heading('Вклад и благодарности'),
               paragraph('Распределение работы: подготовка данных и композитинг; генератор и H1; детектор и H2. Фактический персональный вклад авторы должны уточнить перед сдачей. Благодарности авторам исходного датасета и открытых реализаций Diffusers, PEFT и Ultralytics.'),
               paragraph('YOLO11 и лицензия: https://docs.ultralytics.com/models/yolo11/ ; код/веса Ultralytics распространяются на условиях AGPL-3.0. Литература по диффузии и LoRA приведена в разделе генератора.')])
    generator_blocks = read_json(generator / 'report_blocks.json')
    for block in generator_blocks:
        if block['kind'] == 'image':
            source = (generator / block['path']).resolve()
            if not source.is_relative_to(generator.resolve()):
                raise ValueError('Report image escapes the generator report')
            destination = output / 'generator' / block['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            block['path'] = destination.relative_to(output).as_posix()
    blocks = intro + generator_blocks + h2
    write_markdown(blocks, output)
    write_pdf(blocks, output, title='Синтетические российские номера для обучения детектора')
    write_json(output / 'provenance.json', dict(seeds=seeds, authors=authors, evidence=evidence))
    return output / 'report.pdf'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generator', type=Path, required=True)
    parser.add_argument('--detector', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--authors', nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 137, 2026])
    args = parser.parse_args()
    print(build(args.generator, args.detector, args.out, args.authors, args.seeds))
