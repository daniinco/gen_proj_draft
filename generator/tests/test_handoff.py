"""Real tiny-Diffusers outputs pass through compositor and detector loaders."""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from common import read_json
from data import prepare
from generation import generate
from training import train
from test_diffusion import tiny_model, tiny_config
from test_workflow import crops_fixture

ROOT = Path(__file__).resolve().parents[2]


def test_generated_plates_complete_b_c_d_handoff(tmp_path, tiny_model):
    # Compositor has no module called data; detector is checked in a fresh process.
    sys.path.append(str(ROOT / 'compositor'))
    sys.path.append(str(ROOT / 'compositor/tests'))
    from test_pipeline import fixture_dataset
    from insert_plates import export_mode, plate_sources_for_mode
    config, protocol = fixture_dataset(tmp_path / 'fixture')
    config['detector_data'].mkdir(parents=True, exist_ok=True)
    for i, split in enumerate(['val', 'test']):
        images = config['detector_data'] / 'real/images' / split
        labels = config['detector_data'] / 'real/labels' / split
        images.mkdir(parents=True); labels.mkdir(parents=True)
        Image.new('RGB', (160, 90), (200, 30 + i * 50, 180)).save(images / 'holdout.jpg')
        (labels / 'holdout.txt').write_text('0 0.5 0.5 0.5 0.222222\n')
    (config['detector_data'] / 'A.yaml').write_text('path: real\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [license_plate]\n')
    crops, splits = crops_fixture(tmp_path / 'training-input')
    settings = tiny_config(tiny_model)
    prepare(crops, splits, tmp_path / 'prepared', settings['caption'])
    train(tmp_path / 'prepared', tmp_path / 'training', settings, 'cpu')
    generate(config['templates_dir'] / 'templates.csv', tmp_path / 'generation', settings,
             'train', ['C', 'D'], tmp_path / 'training/adapter', device_name='cpu')
    for mode in ['B', 'C', 'D']:
        sources = plate_sources_for_mode(mode, protocol, config,
                  tmp_path / 'generation/train' / mode if mode != 'B' else None)
        export_mode(mode, protocol, sources, config)
    command = """
import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from data import load_modes
modes=load_modes(Path(sys.argv[2]),['A','B','C','D'])
print(json.dumps({mode:len(splits['train']) for mode,splits in modes.items()}))
"""
    result = subprocess.run([sys.executable, '-c', command, str(ROOT / 'detector'), str(config['detector_data'])],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == dict(A=2, B=4, C=4, D=4)
