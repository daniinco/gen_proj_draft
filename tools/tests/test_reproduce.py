import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import reproduce


@pytest.fixture
def restore(tmp_path, monkeypatch):
    """A prepared detector run with tiny, non-executable checkpoint fixtures."""
    assets = tmp_path / 'artifacts/reproduction_assets'
    out = tmp_path / 'run'
    out.mkdir()
    monkeypatch.setattr(reproduce, 'ROOT', tmp_path)
    monkeypatch.setattr(reproduce, 'ASSETS', assets)
    for path in ('docs/h2_run_20261213.json', 'weights/yolo11n.pt'):
        (tmp_path / path).parent.mkdir()
        shutil.copyfile(ROOT / path, tmp_path / path)

    def invoke(recipe='text'):
        monkeypatch.setattr(sys, 'argv', ['reproduce.py', 'restore-weights',
                                         '--recipe', recipe, '--out', str(out)])
        reproduce.main()

    def prepare(recipe='text'):
        (out / 'recipe.json').write_text(json.dumps({'recipe': recipe}))
        configs = tmp_path / 'configs/reproduction'
        configs.mkdir(parents=True)
        for src, dst in [('detector.yaml', 'detector.yaml'), (f'{recipe}.json', 'generator.json')]:
            shutil.copyfile(ROOT / 'configs/reproduction' / src, configs / src)
            shutil.copyfile(configs / src, out / dst)
        files = []
        for mode in 'ABCD':
            arm = mode if mode in 'AB' else f'{mode}_{recipe}'
            data = out / 'detector/data' / mode
            data.mkdir(parents=True)
            (data / 'manifest.json').write_text(json.dumps({'inventory_sha256': arm}))
            for seed in [42, 137, 2026]:
                source = assets / 'detectors' / arm / str(seed)
                (source / 'weights').mkdir(parents=True)
                payload = f'fixture-{arm}-{seed}'.encode()
                (source / 'weights/best.pt').write_bytes(payload)
                metadata = source / 'trained.json'
                metadata.write_text(json.dumps({
                    'mode': mode, 'seed': seed, 'inventory_sha256': arm,
                    'checkpoint_sha256': hashlib.sha256(payload).hexdigest(),
                }))
                files.append({'path': metadata.relative_to(tmp_path).as_posix(),
                              'sha256': hashlib.sha256(metadata.read_bytes()).hexdigest()})
        (tmp_path / 'docs/reproduction_inventory.json').write_text(json.dumps({'files': files}))

    return out, assets, prepare, invoke


@pytest.mark.parametrize('recipe,report', [
    ('img', 'experiments_20261213/detector'),
    ('text', 'revision_20261213/evidence/h2/detector'),
    ('control', 'revision_20261213/evidence/h2/control_detector'),
])
def test_restore_matches_recorded_protocol_and_repairs_old_run(restore, recipe, report):
    out, assets, prepare, invoke = restore
    prepare(recipe)
    invoke(recipe)
    path = out / 'detector/protocol.json'
    expected = json.loads((ROOT / 'report' / report / 'protocol.json').read_text())
    assert json.loads(path.read_text()) == expected
    checkpoints = list((out / 'detector/train').glob('*/*/weights/best.pt'))
    assert len(checkpoints) == 12
    before = {p: p.stat().st_ino for p in checkpoints}
    path.unlink()  # State left by the old restore-weights command.
    assets.rename(assets.with_name('offline'))
    invoke(recipe)
    assert json.loads(path.read_text()) == expected
    assert {p: p.stat().st_ino for p in checkpoints} == before


@pytest.mark.parametrize('problem', ['protocol', 'dataset', 'metadata', 'checkpoint', 'initial'])
def test_restore_checks_all_inputs_before_copying(restore, problem):
    out, assets, prepare, invoke = restore
    prepare()
    detector = out / 'detector'
    protocol = detector / 'protocol.json'
    if problem == 'protocol':
        protocol.write_text('{"epochs": 20}')
    elif problem == 'dataset':
        (detector / 'data/D/manifest.json').write_text('{"inventory_sha256": "wrong"}')
    elif problem == 'metadata':
        (assets / 'detectors/D_text/2026/trained.json').write_text('{}')
    elif problem == 'checkpoint':
        (assets / 'detectors/D_text/2026/weights/best.pt').write_bytes(b'changed')
    else:
        (reproduce.ROOT / 'weights/yolo11n.pt').write_bytes(b'wrong initial weights')
    with pytest.raises(ValueError):
        invoke()
    assert not (detector / 'train').exists()
    if problem == 'protocol':
        assert protocol.read_text() == '{"epochs": 20}'
    else:
        assert not protocol.exists()


def test_restore_never_replaces_existing_checkpoint(restore):
    out, _, prepare, invoke = restore
    prepare()
    invoke()
    protocol = out / 'detector/protocol.json'
    protocol.unlink()
    checkpoint = out / 'detector/train/D/2026/weights/best.pt'
    checkpoint.write_bytes(b'local experiment')
    with pytest.raises(ValueError):
        invoke()
    assert checkpoint.read_bytes() == b'local experiment'
    assert not protocol.exists()
