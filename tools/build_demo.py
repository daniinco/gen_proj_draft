#!/usr/bin/env python3
"""Build an offline gallery of all 500 saved H1 images, including failures.

Daniil Klochkov: generator/demo responsibility. Uses existing ratings; never rerates images.
"""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def build(source, out):
    rows = json.loads((source / 'samples.json').read_text())
    if len(rows) != 500 or len({r['sample_id'] for r in rows}) != 500:
        raise ValueError('Expected the complete 500-image review, not a selected subset')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'images').mkdir(exist_ok=True)
    cards = []
    for r in sorted(rows, key=lambda x: (x['original_id'], x['group'])):
        src = source / r['path']
        if hashlib.sha256(src.read_bytes()).hexdigest() != r['sha256']:
            raise ValueError(f"Changed source image: {r['sample_id']}")
        dst = out / 'images' / f"{r['sample_id']}.png"
        shutil.copy2(src, dst)
        good = all(int(r[k]) for k in ['whole_plate', 'layout', 'no_artifacts', 'realistic'])
        label = f"{r['original_id']} · {r['group']} · {r['sample_id']}"
        scores = ', '.join(f'{k}: {r[k]}' for k in ['whole_plate', 'layout', 'no_artifacts', 'realistic'])
        cards.append(f'<article data-group="{html.escape(r["group"])}" data-good="{int(good)}" '
                     f'data-id="{html.escape(r["original_id"])}"><h2>{html.escape(label)}</h2>'
                     f'<img loading="lazy" src="images/{r["sample_id"]}.png" alt="{html.escape(label)}">'
                     f'<p>{html.escape(scores)}</p><p>{html.escape(r.get("notes", ""))}</p></article>')
    options = ''.join(f'<option>{g}</option>' for g in sorted({r['group'] for r in rows}))
    page = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Номера: полная оценка H1</title><style>
body{font:16px system-ui;margin:24px;background:#f3f5f7;color:#152435}header{max-width:1000px}label{display:inline-block;margin:8px}select,input{font:inherit;padding:8px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}article{background:white;padding:12px;border-radius:10px}img{width:100%;height:auto}h2{font-size:15px}p{line-height:1.5}article[hidden]{display:none}
</style><header><h1>Генерация номеров: все 500 примеров H1</h1>
<p>Синтетические изображения, не документы реальных автомобилей. C — без LoCon, D — с LoCon; text — из шума, control — с контурами. baseline_D — исходный img2img с LoCon.</p>
<p>Критерии: целая табличка, компоновка, отсутствие крупных артефактов, реализм (1/0). Оценил AI-ассистент Астра, участвовавший в разработке. Затем команда визуально проверила согласованность оценок с изображениями; отдельный протокол и доля совпадений не фиксировались. Это не независимая человеческая экспертиза и не проверка точного текста.</p>
<p>Пригодны и реалистичны: baseline_D 0/100; text_C 0/100; text_D 99/100; control_C 0/100; control_D 95/100. Лучший средний mAP детектора — у реальных данных A (0,7417), а не у синтетики.</p>
<label>Режим <select id="group"><option value="">Все</option>OPTIONS</select></label>
<label><input type="checkbox" id="bad">Только не прошедшие совместный критерий</label>
<label>ID шаблона <input id="query" placeholder="h1_0000"></label><p id="count"></p></header><main>CARDS</main>
<script>
const cards=[...document.querySelectorAll('article')];
function filter(){let n=0;for(const c of cards){const show=(!group.value||c.dataset.group===group.value)&&(!bad.checked||c.dataset.good==='0')&&c.dataset.id.includes(query.value.trim());c.hidden=!show;n+=show;}document.getElementById('count').textContent=`Показано ${n} из ${cards.length}.`;}
const group=document.getElementById('group'),bad=document.getElementById('bad'),query=document.getElementById('query');for(const e of [group,bad,query])e.addEventListener('input',filter);filter();
</script></html>'''
    (out / 'index.html').write_text(page.replace('OPTIONS', options).replace('CARDS', '\n'.join(cards)))
    shutil.copy2(source / 'samples.json', out / 'samples.json')
    print(f'Gallery: {out / "index.html"}; {len(rows)} verified images')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT / 'artifacts/reproduction_assets/h1_review')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    build(a.source, a.out)
