import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_bundle


def test_data_bundle_round_trip_and_checksum_rejection(tmp_path, monkeypatch):
    (tmp_path / 'data/crops').mkdir(parents=True)
    (tmp_path / 'docs').mkdir()
    source = tmp_path / 'data/crops/example.bin'
    source.write_bytes(b'fixture')
    monkeypatch.setattr(data_bundle, 'ROOT', tmp_path)
    monkeypatch.setattr(data_bundle, 'INVENTORY', tmp_path / 'docs/data_inventory.json')
    assert data_bundle.index() == 1
    archive = tmp_path / 'bundle.tar.gz'
    assert data_bundle.export(archive) == 1
    shutil.rmtree(tmp_path / 'data')
    assert data_bundle.restore(archive) == 1
    assert source.read_bytes() == b'fixture'
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        data_bundle.verify(tmp_path, data_bundle.records())
    with pytest.raises(ValueError, match='differs'):
        data_bundle.restore(archive)


@pytest.mark.parametrize('names', [['../outside.bin'], ['/tmp/outside.bin'], ['data/a', 'data/a']])
def test_inventory_rejects_escape_and_duplicates(tmp_path, monkeypatch, names):
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'files': [{'path': name} for name in names]}))
    monkeypatch.setattr(data_bundle, 'INVENTORY', inventory)
    with pytest.raises(ValueError, match='unique relative'):
        data_bundle.records()


def test_restore_rejects_existing_directory_symlink(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    (project / 'data').mkdir()
    (project / 'docs').mkdir()
    (project / 'data/example.bin').write_bytes(b'fixture')
    monkeypatch.setattr(data_bundle, 'ROOT', project)
    monkeypatch.setattr(data_bundle, 'INVENTORY', project / 'docs/inventory.json')
    data_bundle.index()
    archive = tmp_path / 'bundle.tar.gz'
    data_bundle.export(archive)
    shutil.rmtree(project / 'data')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (project / 'data').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='escapes'):
        data_bundle.restore(archive)
    assert list(outside.iterdir()) == []
