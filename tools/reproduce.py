#!/usr/bin/env python3
"""Run the reported pipeline with frozen configs, keeping each recipe in its own directory.

Owners: Roza Adilkhanova (inputs/compositor), Daniil Klochkov (generator),
Elizaveta Chagelova (detector). Integration and audits assisted by AI.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml
import data_bundle

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ('img', 'text', 'control')
ASSETS = ROOT / 'artifacts/reproduction_assets'


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def initialize(out, recipe):
    """Copy only the verified baseline input inventory, never previous C/D outputs."""
    rows = data_bundle.records()
    data_bundle.verify(ROOT, rows)
    if out.exists():
        raise ValueError('Output already exists; choose a fresh --out or continue with another stage')
    if not out.resolve().is_relative_to(ROOT / 'runs'):
        raise ValueError('--out must be a new directory inside project/runs')
    out.mkdir(parents=True)
    for row in rows:
        target = out / 'inputs' / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / row['path'], target)
    config = yaml.safe_load((ROOT / 'compositor/config.yaml').read_text())
    for key, sub in {
        'detector_data': 'detector', 'manifest': 'detector/split_manifest.csv',
        'crops_dir': 'crops', 'templates_dir': 'templates', 'insertions_dir': 'insertions',
        'synthetic_root': 'detector',
    }.items():
        config[key] = str(out / 'inputs/data' / sub)
    (out / 'compositor.yaml').write_text(yaml.safe_dump(config))
    # Freeze a local copy as well as the versioned source config.
    shutil.copy2(ROOT / f'configs/reproduction/{recipe}.json', out / 'generator.json')
    shutil.copy2(ROOT / 'configs/reproduction/detector.yaml', out / 'detector.yaml')
    (out / 'recipe.json').write_text(json.dumps({'recipe': recipe}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['init', 'generate', 'h1', 'restore-generations',
                                        'insert', 'prepare', 'restore-weights', 'train', 'evaluate'])
    parser.add_argument('--recipe', choices=RECIPES, required=True)
    parser.add_argument('--out', type=Path, help='Fresh run directory under runs/')
    parser.add_argument('--device', default='cuda:0', help='Generator device; cuda:N mapped to N for detector')
    args = parser.parse_args()
    out = (args.out or ROOT / 'runs/reproduction' / args.recipe).resolve()
    if args.stage == 'init':
        initialize(out, args.recipe)
        return
    if json.loads((out / 'recipe.json').read_text()) != {'recipe': args.recipe}:
        raise ValueError('Recipe does not match the initialized run')
    for name, source in [('generator.json', f'{args.recipe}.json'), ('detector.yaml', 'detector.yaml')]:
        if (out / name).read_bytes() != (ROOT / 'configs/reproduction' / source).read_bytes():
            raise ValueError(f'Frozen {name} changed; start a separate experiment')
    if args.stage == 'restore-generations':
        source = ASSETS / 'production' / args.recipe
        if not source.is_dir():
            raise ValueError('Saved production images are missing; import the reproduction bundle')
        shutil.copytree(source, out / 'production')
    elif args.stage == 'restore-weights':
        targets = []
        for mode in ['A', 'B', 'C', 'D']:
            arm = mode if mode in ['A', 'B'] else f'{mode}_{args.recipe}'
            manifest = json.loads((out / f'detector/data/{mode}/manifest.json').read_text())
            for seed in [42, 137, 2026]:
                source = ASSETS / f'detectors/{arm}/{seed}'
                info = json.loads((source / 'trained.json').read_text())
                if info['inventory_sha256'] != manifest['inventory_sha256']:
                    raise ValueError('Saved weights belong to different data; do not attach them to a new run')
                target = out / f'detector/train/{mode}/{seed}'
                if target.exists():
                    raise ValueError('Refusing to overwrite an existing detector run')
                targets.append((source, target))
        for source, target in targets:
            shutil.copytree(source, target)
    elif args.stage in {'generate', 'h1'}:
        pool = 'train' if args.stage == 'generate' else 'h1'
        templates = (out / 'inputs/data/templates/templates.csv' if pool == 'train'
                     else ASSETS / 'fresh_holdout/templates.csv')
        modes = ['D'] if pool == 'h1' and args.recipe == 'img' else ['C', 'D']
        run('generator/run.py', 'generate', '--templates', templates, '--pool', pool,
            '--modes', *modes, '--adapter', ASSETS / 'adapters/locon',
            '--config', out / 'generator.json', '--out', out / ('production' if pool == 'train' else 'h1'),
            '--device', args.device)
    elif args.stage == 'insert':
        for mode in ['C', 'D']:
            if (out / f'inputs/data/detector/synthetic_{mode}').exists():
                raise ValueError(f'{mode} already exists; no implicit replacement of completed insertions')
        for mode in ['C', 'D']:
            run('compositor/insert_plates.py', '--mode', mode, '--config', out / 'compositor.yaml',
                '--generations', out / f'production/train/{mode}')
    else:
        cmd = ['detector/run.py', args.stage, '--data', out / 'inputs/data/detector',
               '--out', out / 'detector', '--config', out / 'detector.yaml',
               '--modes', 'A', 'B', 'C', 'D', '--seeds', '42', '137', '2026']
        if args.stage != 'prepare':
            device = args.device.removeprefix('cuda:')
            cmd += ['--device', device]
        run(*cmd)


if __name__ == '__main__':
    main()
