#!/usr/bin/env python3
"""Index, verify and transfer the versioned working dataset without Git images."""
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / 'docs/data_inventory.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def records():
    rows = json.loads(INVENTORY.read_text(encoding='utf-8'))['files']
    names = [row['path'] for row in rows]
    if len(set(names)) != len(names) or any(
        Path(name).is_absolute() or '..' in Path(name).parts for name in names
    ):
        raise ValueError('Inventory must contain unique relative paths inside the project')
    return rows


def verify(root, rows):
    for row in rows:
        path = root / row['path']
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Path escapes the project: {row['path']}")
        if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError(f"Missing or changed data: {row['path']}")


def index():
    files = [p for p in (ROOT / 'data').rglob('*') if p.is_file() and p.name != '.DS_Store']
    rows = [dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(files)]
    if not rows:
        raise ValueError('No working data to index')
    INVENTORY.write_text(json.dumps({'schema': 1, 'files': rows}, indent=2) + '\n')
    return len(rows)


def export(target):
    rows = records()
    verify(ROOT, rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, 'w:gz') as archive:
        archive.add(INVENTORY, arcname='data_inventory.json')
        for row in rows:
            archive.add(ROOT / row['path'], arcname=row['path'], recursive=False)
    return len(rows)


def restore(source):
    rows = records()
    expected = {row['path'] for row in rows} | {'data_inventory.json'}
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        with tarfile.open(source, 'r:gz') as archive:
            members = archive.getmembers()
            names = [item.name for item in members]
            if set(names) != expected or len(names) != len(expected):
                raise ValueError('Bundle does not match the repository data version')
            if any(not item.isfile() or not (stage / item.name).resolve().is_relative_to(stage) for item in members):
                raise ValueError('Only regular files inside the dataset are allowed')
            archive.extractall(stage, filter='data')
        if (stage / 'data_inventory.json').read_bytes() != INVENTORY.read_bytes():
            raise ValueError('Bundle inventory differs from the checked-out repository')
        verify(stage, rows)
        for row in rows:
            target = ROOT / row['path']
            if not target.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(f"Path escapes the project: {row['path']}")
            if target.exists() and digest(target) != row['sha256']:
                raise ValueError(f'Existing data differs; move the old dataset aside: {target}')
        for row in rows:
            target = ROOT / row['path']
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(stage / row['path'], target)
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['index', 'verify', 'export', 'import'])
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--root', type=Path, default=ROOT,
                        help='Project root; useful for verifying an import into a clean directory')
    parser.add_argument('--inventory', type=Path, default=Path('docs/data_inventory.json'),
                        help='Versioned inventory relative to --root (data or reproduction assets)')
    args = parser.parse_args()
    ROOT = args.root.resolve()
    INVENTORY = (ROOT / args.inventory).resolve()
    if args.command in {'export', 'import'} and args.archive is None:
        parser.error('--archive is required')
    if args.command == 'index':
        count = index()
    elif args.command == 'export':
        count = export(args.archive)
    elif args.command == 'import':
        count = restore(args.archive)
    else:
        rows = records(); verify(ROOT, rows); count = len(rows)
    print(f'{args.command}: verified {count} files')
