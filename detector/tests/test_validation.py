from pathlib import Path

import pytest
from PIL import Image

from data import load_modes
from evaluation import evaluate_at, select_threshold, summarize


def test_metrics_count_duplicate_predictions_and_negative_frames():
    box = (0.1, 0.1, 0.2, 0.2)
    records = [(Path('one.jpg'), [box], [(0.9, box), (0.8, box)]),
               (Path('negative.jpg'), [], [(0.7, box)]),
               (Path('miss.jpg'), [box], [])]
    result, errors = evaluate_at(records, 0.5, 0.011)
    assert (result['tp'], result['fp'], result['fn']) == (1, 2, 1)
    assert result['small_count'] == 2
    assert result['small_recall'] == 0.5
    assert len(errors) == 3
    assert 0 < select_threshold(records, 0.011) < 1


def test_unrequested_broken_mode_does_not_block_a_b(tmp_path):
    for i, split in enumerate(['train', 'val', 'test']):
        images = tmp_path / 'real/images' / split
        labels = tmp_path / 'real/labels' / split
        images.mkdir(parents=True); labels.mkdir(parents=True)
        Image.new('RGB', (32, 32), (i * 50, 50, 100)).save(images / 'frame.png')
        (labels / 'frame.txt').write_text('0 0.5 0.5 0.4 0.4\n')
    (tmp_path / 'synthetic_B/images').mkdir(parents=True)
    (tmp_path / 'synthetic_B/labels').mkdir(parents=True)
    Image.new('RGB', (32, 32), (200, 200, 0)).save(tmp_path / 'synthetic_B/images/new.png')
    (tmp_path / 'synthetic_B/labels/new.txt').write_text('0 0.5 0.5 0.4 0.4\n')
    (tmp_path / 'A.yaml').write_text('path: real\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [license_plate]\n')
    (tmp_path / 'B.yaml').write_text('path: .\ntrain: [real/images/train, synthetic_B/images]\nnames: [license_plate]\n')
    (tmp_path / 'C.yaml').write_text('invalid: [')
    modes = load_modes(tmp_path, ['A', 'B'])
    assert set(modes) == {'A', 'B'}
    assert len(modes['B']['train']) == 2
    # macOS archive sidecars are not samples, but a damaged ordinary image is an error.
    (tmp_path / 'real/images/train/._frame.png').write_bytes(b'AppleDouble metadata')
    metadata = tmp_path / 'real/images/train/__MACOSX'
    metadata.mkdir()
    (metadata / 'frame.png').write_bytes(b'archive metadata')
    assert len(load_modes(tmp_path, ['A', 'B'])['A']['train']) == 1
    (tmp_path / 'real/images/train/broken.png').write_bytes(b'not an image')
    with pytest.raises(Image.UnidentifiedImageError):
        load_modes(tmp_path, ['A', 'B'])


def test_summary_pairs_equal_seeds_only(tmp_path):
    rows = []
    for mode, seed, value in [('A', 42, .5), ('A', 137, .4), ('D', 42, .6)]:
        rows.append(dict(mode=mode, seed=seed, ap50_95=value, ap50=value,
                         precision=value, recall=value, small_recall=None))
    summarize(tmp_path, rows)
    import csv
    with (tmp_path / 'paired_deltas.csv').open() as f:
        row = next(csv.DictReader(f))
    assert row['paired_seeds'] == '1'
    assert float(row['ap50_95_delta_pp_mean']) == pytest.approx(10)


def test_evaluation_rejects_metrics_from_another_checkpoint(tmp_path):
    import json
    from types import SimpleNamespace
    from data import sha256
    from run import evaluate

    trained = tmp_path / 'train/A/42'
    (trained / 'weights').mkdir(parents=True)
    checkpoint = trained / 'weights/best.pt'
    checkpoint.write_bytes(b'test checkpoint')
    info = dict(inventory_sha256='dataset', checkpoint_sha256=sha256(checkpoint))
    (trained / 'trained.json').write_text(json.dumps(info))
    data = tmp_path / 'data/A'
    data.mkdir(parents=True)
    (data / 'manifest.json').write_text(json.dumps(dict(inventory_sha256='dataset')))
    target = tmp_path / 'evaluation/A/42'
    target.mkdir(parents=True)
    (target / 'metrics.json').write_text(json.dumps(dict(info, checkpoint_sha256='stale')))
    with pytest.raises(ValueError, match='saved evaluation'):
        evaluate(None, {}, SimpleNamespace(out=tmp_path), data, 'A', 42)
