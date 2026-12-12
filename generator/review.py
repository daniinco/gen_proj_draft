"""One blinded, deduplicated development review for a human volunteer."""
from __future__ import annotations

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

from common import atomic_bytes, fingerprint, lock, read_json, sha256, write_csv, write_json
from comparison import load_comparison
from h1 import CRITERIA, RATING_FIELDS, read_ratings, report, verify_pack
from study import load_study


def sources(root):
    plan, _ = load_comparison(root)
    rows, evidence = [], {}
    for variant in plan['grid']['variants']:
        directory = root / 'studies' / variant
        study = load_study(directory)
        for trial in study['trials']:
            pack = directory / 'trials' / trial['id'] / 'pack'
            mapping, metadata = verify_pack(pack)
            if metadata['pool'] != 'dev':
                raise ValueError('Volunteer selection uses development images only')
            relative = str(pack.relative_to(root))
            evidence[relative] = fingerprint(metadata)
            for row in mapping:
                rows.append(dict(pack=relative, sample_id=row['sample_id'],
                                 output_sha256=row['output_sha256']))
    return plan, rows, evidence


def build(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    plan, rows, evidence = sources(root)
    hashes = sorted({row['output_sha256'] for row in rows})
    random.Random(2026).shuffle(hashes)
    ids = {value: f'image_{index:04d}' for index, value in enumerate(hashes, 1)}
    key = [{**row, 'review_id': ids[row['output_sha256']]} for row in rows]
    identity = dict(schema=1, comparison_sha256=plan['sha256'], source_packs=evidence,
                    key_sha256=fingerprint(key), total_occurrences=len(rows), unique_images=len(hashes),
                    evaluation='single_human_dev', criteria=CRITERIA, rater_count=1)
    identity['sha256'] = fingerprint(identity)
    with lock(output):
        if (output / 'review.json').exists():
            if read_json(output / 'review.json') != identity:
                raise ValueError('Review inputs changed; use a new directory')
            verify(root, output)
        blind = output / 'blind'
        (blind / 'images').mkdir(parents=True, exist_ok=True)
        copied = set()
        for row in key:
            if row['review_id'] in copied:
                continue
            copied.add(row['review_id'])
            source = root / row['pack'] / 'blind/images' / f"{row['sample_id']}.png"
            shutil.copyfile(source, blind / 'images' / f"{row['review_id']}.png")
        write_json(output / 'private/key.json', key)
        write_json(output / 'review.json', identity)
        samples = sorted(copied)
        template = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
        payload = json.dumps(dict(id=identity['sha256'], samples=samples), ensure_ascii=False)
        atomic_bytes(blind / 'index.html', template.replace('__REVIEW_DATA__', payload).encode())
        write_csv(blind / 'ratings_blank.csv', [dict(sample_id=s) for s in samples], RATING_FIELDS)
        instructions = f'''ОЦЕНКА НОМЕРОВ — ИНСТРУКЦИЯ

1. Скопируйте volunteer_dev.zip на свой компьютер и распакуйте целиком.
2. Откройте index.html в Chrome, Edge или Firefox. Интернет не нужен.
3. Здесь {len(samples)} уникальных изображений. Совпадающие картинки показаны один раз.
   Названия методов скрыты. Оценивайте картинку саму по себе, одинаково строго во всём наборе.
4. Для каждой картинки ответьте Да/Нет на четыре вопроса:
   - Табличка целая: один целый прямоугольный номер, без обрезанных частей и лишних табличек.
   - Компоновка узнаваема: основной ряд символов и область региона расположены правдоподобно.
   - Нет крупных артефактов: нет расплавленных символов, сильных разрывов, лишних элементов.
   - Правдоподобный вид: текстура, освещение и общее впечатление похожи на фото реального номера.
   Не проверяйте точное совпадение текста с шаблоном, исходных текстов здесь нет.
5. Можно нажать «Все четыре — Да», только если согласны со всеми четырьмя утверждениями.
   Клавиши 1–4 переключают отдельные ответы; Enter — дальше; стрелки — назад/вперёд.
6. Ответы сохраняются в браузере, если он разрешает localStorage для локальных файлов.
   При перерывах обязательно скачивайте резервную копию JSON. Её можно загрузить обратно.
7. Закончив, нажмите «Скачать CSV» и передайте файл ratings.csv организатору.
   Если не успеваете, верните частичный CSV и напишите об этом. Пропуски не заполняйте наугад.

Не открывайте другие папки эксперимента до окончания оценки. Не обсуждайте отдельные
картинки с организатором, чтобы его мнение не повлияло на ваши ответы.
Это dev-оценка одного человека для выбора настроек; она не заменяет итоговый H1.
Ориентир времени: 3–5 секунд на картинку, с возможностью перерывов.
'''
        atomic_bytes(blind / 'README.txt', instructions.encode('utf-8'))
        with zipfile.ZipFile(output / 'volunteer_dev.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
            for path in sorted(blind.rglob('*')):
                if path.is_file():
                    archive.write(path, str(path.relative_to(blind)))
    return dict(status='ready', unique_images=len(samples), total_occurrences=len(rows),
                archive=str(output / 'volunteer_dev.zip'))


def verify(root, output):
    identity = read_json(output / 'review.json')
    if identity['sha256'] != fingerprint({k: v for k, v in identity.items() if k != 'sha256'}):
        raise ValueError('Review metadata changed')
    key = read_json(output / 'private/key.json')
    plan, rows, evidence = sources(root)
    if (fingerprint(key) != identity['key_sha256'] or plan['sha256'] != identity['comparison_sha256'] or
            evidence != identity['source_packs'] or [{k: r[k] for k in ('pack', 'sample_id', 'output_sha256')} for r in key] != rows):
        raise ValueError('Review sources changed')
    seen = {}
    for row in key:
        if row['review_id'] in seen and seen[row['review_id']] != row['output_sha256']:
            raise ValueError('Review ID has conflicting images')
        seen[row['review_id']] = row['output_sha256']
    for sample, expected in seen.items():
        if sha256(output / 'blind/images' / f'{sample}.png') != expected:
            raise ValueError('Review image changed')
    return key, identity


def import_ratings(root, output, ratings):
    root, output, ratings = Path(root).resolve(), Path(output).resolve(), Path(ratings).resolve()
    with lock(root):
        if (root / 'selection.json').exists():
            raise ValueError('Selection is already frozen')
        key, identity = verify(root, output)
        values = read_ratings(ratings, {row['review_id'] for row in key})
        evidence = dict(review_sha256=identity['sha256'], ratings_sha256=sha256(ratings),
                        evaluation='single_human_dev', rater_count=1)
        previous = output / 'import.json'
        if previous.exists() and read_json(previous) != evidence:
            raise ValueError('Imported human ratings changed')
        atomic_bytes(output / 'private/ratings.csv', ratings.read_bytes())
        for pack in sorted({row['pack'] for row in key}):
            rows = [dict(sample_id=row['sample_id'], **values[row['review_id']]) for row in key if row['pack'] == pack]
            target = output / 'private/expanded' / (fingerprint(pack) + '.csv')
            write_csv(target, rows, RATING_FIELDS)
            report(root / pack, target, None, (root / pack).parent / 'report')
        write_json(previous, evidence)
    return dict(status='imported', reviewed_images=len(values), evaluation='single_human_dev')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'import'])
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ratings', type=Path)
    args = parser.parse_args()
    if args.command == 'import' and args.ratings is None:
        parser.error('import requires --ratings')
    result = build(args.comparison, args.out) if args.command == 'build' else import_ratings(args.comparison, args.out, args.ratings)
    print(json.dumps(result, ensure_ascii=False, indent=2))
