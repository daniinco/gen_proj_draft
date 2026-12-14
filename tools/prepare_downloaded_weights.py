#!/usr/bin/env python3
"""Verify the published weights-only ZIP and restore adapter metadata from the repository."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from data_bundle import digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/weights'


def prepare(archive, output):
    manifest = json.loads((CONFIG / 'manifest.json').read_text())
    if digest(archive) != manifest['archive_sha256']:
        raise ValueError('ZIP checksum differs. Download model-weights-only.zip from the documented Drive folder.')
    output = output.resolve()
    if output.exists():
        raise ValueError(f'Output already exists: {output}. Choose a new --out; existing weights are not replaced.')
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = {r['path']: r for r in manifest['files']}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'weights'
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            if set(z.namelist()) != set(expected) or len(z.namelist()) != len(expected):
                raise ValueError('Unexpected or duplicate archive entries')
            for name, row in expected.items():
                target = stage / name
                if not target.resolve().is_relative_to(stage.resolve()):
                    raise ValueError('Archive path escapes output')
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as source, target.open('wb') as dest:
                    shutil.copyfileobj(source, dest)
                if target.stat().st_size != row['bytes'] or digest(target) != row['sha256']:
                    raise ValueError(f'Weight checksum differs: {name}')
        for variant in ['lora', 'dora', 'locon']:
            source = CONFIG / variant / 'metadata.json'
            metadata = json.loads(source.read_text())
            if digest(stage / f'adapters/{variant}/pytorch_lora_weights.safetensors') != metadata['weights_sha256']:
                raise ValueError(f'Metadata does not match {variant} weights')
            shutil.copy2(source, stage / 'adapters' / variant / 'metadata.json')
        stage.rename(output)
    return len(expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/downloaded_weights')
    args = parser.parse_args()
    count = prepare(args.archive, args.out)
    print(f'Ready: {args.out.resolve()}; {count} verified weights, 3 restored adapter metadata files')
