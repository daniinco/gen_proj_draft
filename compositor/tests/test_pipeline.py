import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from insert_plates import export_mode, plate_sources_for_mode, select_insertions
from render_templates import render_plate
from utils import composite_plate, ordered_quad, parse_polygon, resolve_font, write_csv


def test_feathering_preserves_uniform_colour_without_black_halo():
    background = np.full((90, 150, 3), 180, dtype=np.uint8)
    plate = np.full((20, 80, 3), 180, dtype=np.uint8)
    quad = np.float32([[21, 21], [125, 25], [120, 65], [19, 61]])
    output = composite_plate(background, plate, quad, feather_px=3, brightness_match=True)
    assert np.abs(output.astype(int) - 180).max() <= 1


def test_polygon_corner_ties_and_malformed_input():
    quad = ordered_quad(np.float32([[10, 0], [20, 10], [10, 20], [0, 10]]))
    assert len(np.unique(quad, axis=0)) == 4
    assert cv2.isContourConvex(quad)
    assert parse_polygon([[0, 0, 10, 0, 10, 10, 0]]) is None
    assert parse_polygon([[0, 0, 10, 0, 10, float('nan'), 0, 10]]) is None
    assert parse_polygon([[0, 0, 10, 0, 10, 10, 0, 10, 0, 0]]) is not None


def test_renderer_has_white_region_and_portable_font():
    im = render_plate(512, 128, 'А123ВС', '777', resolve_font(False))
    assert im.size == (512, 128)
    region = np.asarray(im)[10:77, 387:472]
    assert (region.min(axis=2) > 240).mean() > 0.4
    # The upper region must not contain the previous blue panel.
    assert not ((region[:, :, 2].astype(int) - region[:, :, 0]) > 50).any()


def fixture_dataset(root):
    root.mkdir(parents=True, exist_ok=True)
    config = dict(detector_data=root / 'detector', templates_dir=root / 'templates',
                  insertions_dir=root / 'insertions', manifest=root / 'manifest.csv',
                  n_insertions=2, seed=42, plate_width=512, plate_height=128,
                  feather_px=2, brightness_match=True, coco_root=root / 'absent-coco')
    protocol, manifest, templates = [], [], []
    for i in range(2):
        image = root / f'frame_{i}.jpg'
        Image.new('RGB', (160, 90), (100 + i * 10, 120, 140)).save(image)
        frame = hashlib.sha256(image.read_bytes()).hexdigest()
        for split in ['train']:
            folder = config['detector_data'] / 'real/images' / split
            folder.mkdir(parents=True, exist_ok=True)
            image.rename(folder / f'{frame}.jpg')
            labels = config['detector_data'] / 'real/labels' / split
            labels.mkdir(parents=True, exist_ok=True)
            (labels / f'{frame}.txt').write_text('0 0.5 0.5 0.5 0.222222\n')
        path = config['templates_dir'] / 'train' / f'tpl_{i:04d}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        render_plate(512, 128, 'А123ВС', '77', resolve_font(False)).save(path)
        row = dict(insertion_id=f'ins_{i:04d}', template_id=f'tpl_{i:04d}',
                   template_path=f'train/tpl_{i:04d}.png', instance_id=f'{frame}_00', frame_id=frame,
                   plate_index='0', is_scene='1', coco_member=f'train/{frame}.jpg',
                   image_width='160', image_height='90', quad_tl_x='40', quad_tl_y='35',
                   quad_tr_x='120', quad_tr_y='35', quad_br_x='120', quad_br_y='55',
                   quad_bl_x='40', quad_bl_y='55')
        protocol.append(row)
        manifest.append(dict(frame_id=frame, split='train'))
        templates.append(dict(template_id=row['template_id'], pool='train', path=row['template_path']))
    write_csv(config['manifest'], manifest)
    write_csv(config['templates_dir'] / 'templates.csv', templates)
    return config, protocol


def test_deduplication_during_top_up(tmp_path):
    config, rows = fixture_dataset(tmp_path)
    config['n_insertions'] = 2
    # Many annotations for the same frame may be shuffled into the first slots.
    selected = select_insertions([rows[0]] * 20 + [rows[1]],
                                 [{'template_id': r['template_id'], 'path': r['template_path']} for r in rows], config)
    assert len({r['frame_id'] for r in selected}) == 2


def test_compositing_freezes_source_files_and_settings(tmp_path):
    config, rows = fixture_dataset(tmp_path)
    lookup = plate_sources_for_mode('B', rows, config, None)
    result = export_mode('B', rows, lookup, config)
    directory = Path(result['synthetic_dir'])
    assert len(list((directory / 'images').glob('*.jpg'))) == 2
    assert len(list((directory / 'labels').glob('*.txt'))) == 2
    assert (directory / 'protocol.json').is_file()
    export_mode('B', rows, lookup, config)  # reproducible rerun
    config['feather_px'] = 4
    with pytest.raises(ValueError, match='changed'):
        export_mode('B', rows, lookup, config)


def test_generated_ids_and_hashes_match_compositor_contract(tmp_path):
    config, rows = fixture_dataset(tmp_path)
    generation = tmp_path / 'generation'
    (generation / 'records').mkdir(parents=True)
    template_rows = []
    for row in rows:
        source = config['templates_dir'] / row['template_path']
        target = generation / f"{row['template_id']}.png"
        target.write_bytes(source.read_bytes())
        template_rows.append(dict(template_id=row['template_id'], pool='train',
                                  sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    protocol = dict(mode='C', parent_sha256='fixture', base_model='fixture', generation={'seed':42}, templates=template_rows)
    (generation / 'protocol.json').write_text(json.dumps(protocol))
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    for row in rows:
        (generation / 'records' / f"{row['template_id']}.json").write_text(json.dumps(dict(
            status='complete', template_id=row['template_id'], mode='C', protocol_sha256=fingerprint,
            output_sha256=hashlib.sha256((generation / f"{row['template_id']}.png").read_bytes()).hexdigest())))
    lookup = plate_sources_for_mode('C', rows, config, generation)
    assert len(lookup) == 2
    export_mode('C', rows, lookup, config)
    (generation / 'tpl_0000.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        plate_sources_for_mode('C', rows, config, generation)
