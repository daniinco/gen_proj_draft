"""Explore contour-conditioned text-to-image with pinned SD/ControlNet weights."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import load_config, model_reference, sha256, write_json
from data import load_templates
from diagnose import PHOTO_PROMPT, PHOTO_NEGATIVE
from generation import adapter_metadata, configure_safety_checker, pair_seed

CONTROL = 'lllyasviel/control_v11p_sd15_canny'
REVISION = '115a470d547982438f70198e353a921996e2e819'


def main():
    import cv2
    import torch
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--templates', type=Path, required=True)
    parser.add_argument('--old-adapter', type=Path, required=True)
    parser.add_argument('--new-adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--prompt-config', type=Path)
    parser.add_argument('--matrix', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Use a new control diagnostic output directory')
    config = load_config(Path(__file__).with_name('config.yaml'))
    pinned = json.loads((args.old_adapter / 'metadata.json').read_text())['base_model']
    model_path, reference = model_reference(config, pinned)
    old_meta = adapter_metadata(args.old_adapter, reference)
    new_meta = adapter_metadata(args.new_adapter, reference)
    rows = [r for r in load_templates(args.templates) if r['pool'] == 'train']
    rows = [rows[i * len(rows) // args.limit] for i in range(args.limit)]
    cases = [('old_native', 'old', 512, .8, 3.), ('old_large', 'old', 1024, .8, 3.),
             ('new_large', 'new', 1024, .8, 3.), ('new_weak_control', 'new', 1024, .5, 3.),
             ('new_high_cfg', 'new', 1024, .8, 7.5), ('no_adapter', 'none', 1024, .8, 3.)]
    if args.matrix:
        cases = json.loads(args.matrix.read_text())
    prompts = (json.loads(args.prompt_config.read_text()) if args.prompt_config else
               dict(prompt=PHOTO_PROMPT, negative_prompt=PHOTO_NEGATIVE))
    write_json(args.out / 'protocol.json', dict(base_model=reference, control_model=CONTROL,
               control_revision=REVISION, old_adapter=old_meta, new_adapter=new_meta,
               cases=cases, templates=rows, seed=42, canny_thresholds=[100, 200],
               control_start=0., control_end=.85, steps=30, opencv=cv2.__version__,
               **prompts))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    for family, adapter in [('old', args.old_adapter), ('new', args.new_adapter), ('none', None)]:
        control = ControlNetModel.from_pretrained(CONTROL, revision=REVISION, variant='fp16',
                    torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(model_path, controlnet=control,
                    torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        configure_safety_checker(pipe, 'flag_only')
        if adapter is not None:
            pipe.load_lora_weights(str(adapter), adapter_name='plates')
            pipe.set_adapters('plates', adapter_weights=1.)
        pipe.to('cuda:0')
        pipe.set_progress_bar_config(disable=True)
        for name, kind, width, scale, cfg in cases:
            if kind != family:
                continue
            directory = args.out / name
            directory.mkdir()
            for row in rows:
                source = Image.open(row['path']).convert('RGB').resize((width, width // 4), Image.Resampling.LANCZOS)
                edges = cv2.Canny(np.asarray(source), 100, 200)
                conditioning = Image.fromarray(np.repeat(edges[:, :, None], 3, axis=2))
                with torch.inference_mode():
                    result = pipe(prompt=prompts['prompt'], negative_prompt=prompts['negative_prompt'],
                                  image=conditioning, width=width, height=width // 4,
                                  num_inference_steps=30, guidance_scale=cfg,
                                  controlnet_conditioning_scale=scale, control_guidance_end=.85,
                                  generator=torch.Generator('cpu').manual_seed(pair_seed(42, 'train', row['template_id'])))
                path = directory / (row['template_id'] + '.png')
                result.images[0].resize((512, 128), Image.Resampling.LANCZOS).save(path)
                records.append(dict(case=name, template_id=row['template_id'], sha256=sha256(path),
                                    safety_flags=pipe._last_safety_flags))
            write_json(args.out / 'records.json', records)
            print('Complete:', name, flush=True)
        del pipe, control
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.out / 'completed.json', dict(images=len(records)))


if __name__ == '__main__':
    main()
