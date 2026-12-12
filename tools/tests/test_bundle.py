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
