import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_downloaded_weights as downloaded


def bundle(tmp_path, monkeypatch):
    config = tmp_path / 'config'
    archive = tmp_path / 'weights.zip'
    rows = []
    with zipfile.ZipFile(archive, 'w') as z:
        for variant in ['lora', 'dora', 'locon']:
            data = variant.encode()
            sha = hashlib.sha256(data).hexdigest()
            name = f'adapters/{variant}/pytorch_lora_weights.safetensors'
            z.writestr(name, data)
            rows.append({'path': name, 'bytes': len(data), 'sha256': sha})
            target = config / variant
            target.mkdir(parents=True)
            (target / 'metadata.json').write_text(json.dumps({'weights_sha256': sha}))
    (config / 'manifest.json').write_text(json.dumps({
        'archive_sha256': downloaded.digest(archive), 'files': rows,
    }))
    monkeypatch.setattr(downloaded, 'CONFIG', config)
    return archive


def test_prepare_restores_metadata_and_preserves_existing_output(tmp_path, monkeypatch):
    archive = bundle(tmp_path, monkeypatch)
    out = tmp_path / 'output'
    assert downloaded.prepare(archive, out) == 3
    assert (out / 'adapters/locon/metadata.json').exists()
    weight = out / 'adapters/locon/pytorch_lora_weights.safetensors'
    weight.write_bytes(b'local-change')
    with pytest.raises(ValueError, match='already exists'):
        downloaded.prepare(archive, out)
    assert weight.read_bytes() == b'local-change'


def test_corrupt_archive_never_creates_output(tmp_path, monkeypatch):
    archive = bundle(tmp_path, monkeypatch)
    with archive.open('ab') as stream:
        stream.write(b'changed')
    out = tmp_path / 'output'
    with pytest.raises(ValueError, match='checksum'):
        downloaded.prepare(archive, out)
    assert not out.exists()
