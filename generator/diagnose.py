"""Frozen train-template ablations; never writes into an existing study."""
import argparse
import gc
import json
from pathlib import Path

from PIL import Image

from common import load_config, model_reference, sha256, write_json
from data import load_templates
from generation import adapter_metadata, configure_safety_checker, load_pipeline, pair_seed

PHOTO_PROMPT = ('A documentary close-up photograph of one long rectangular Russian vehicle license plate, '
                'black embossed characters on off-white reflective metal, subtle surface wear, '
                'natural uneven daylight, realistic camera texture, front view')
PHOTO_NEGATIVE = 'illustration, vector graphic, cartoon, painting, plastic, extra plates, distorted characters'


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--templates', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--matrix', type=Path, help='JSON list of [name,width,strength,cfg,photo_prompt,adapter_scale]')
    parser.add_argument('--text-to-image', action='store_true', help='Start from pure noise, without image latents')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'protocol.json').exists():
        raise ValueError('Use a new diagnostic output directory')
    config = load_config(args.config)
    pinned = json.loads((args.adapter / 'metadata.json').read_text())['base_model']
    model_path, reference = model_reference(config, pinned)
    metadata = adapter_metadata(args.adapter, reference)
    candidates = [r for r in load_templates(args.templates) if r['pool'] == 'train']
    if not 1 <= args.limit <= len(candidates):
        raise ValueError('limit must be positive and not exceed train templates')
    # Spread fixed IDs across the train pool, without viewing H1.
    selected = [candidates[i * len(candidates) // args.limit] for i in range(args.limit)]
    cases = [
        ('old_native', 512, .25, 7.5, False, 1.),
        ('native_strong', 512, .60, 7.5, False, 1.),
        ('native_lowcfg', 512, .60, 3., False, 1.),
        ('native_prompt', 512, .60, 3., True, 1.),
        ('large_old', 1024, .25, 7.5, False, 1.),
        ('large_strong', 1024, .60, 7.5, False, 1.),
        ('large_lowcfg', 1024, .60, 3., False, 1.),
        ('large_prompt', 1024, .60, 3., True, 1.),
        ('large_cfg1', 1024, .60, 1., True, 1.),
        ('large_strong075', 1024, .75, 3., True, 1.),
        ('large_halfadapter', 1024, .60, 3., True, .5),
        ('large_noadapter', 1024, .60, 3., True, 0.),
    ]
    if args.matrix:
        cases = json.loads(args.matrix.read_text())
    if len({c[0] for c in cases}) != len(cases):
        raise ValueError('Duplicate case names')
    write_json(args.out / 'protocol.json', dict(base_model=reference, adapter=metadata,
               cases=cases, templates=selected, prompt=PHOTO_PROMPT, negative_prompt=PHOTO_NEGATIVE,
               selection='Fixed train templates; no H1 selection', seed=42,
               mode='text_to_image' if args.text_to_image else 'img2img', precision='bf16'))
    device = torch.device('cuda:0')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    for use_adapter in [True, False]:
        pipeline = load_pipeline(model_path, device, torch.bfloat16,
                                 args.adapter if use_adapter else None, safety_checker='flag_only')
        if args.text_to_image:
            from diffusers import StableDiffusionPipeline
            pipeline = StableDiffusionPipeline.from_pipe(pipeline, torch_dtype=torch.bfloat16)
            configure_safety_checker(pipeline, 'flag_only')
            pipeline.set_progress_bar_config(disable=True)
        for name, width, strength, cfg, photo, scale in cases:
            if bool(scale) != use_adapter:
                continue
            if use_adapter:
                pipeline.set_adapters('plates', adapter_weights=scale)
            out = args.out / name
            out.mkdir()
            for row in selected:
                source = Image.open(row['path']).convert('RGB').resize((width, width // 4), Image.Resampling.LANCZOS)
                conditioning = (dict(width=width, height=width // 4) if args.text_to_image
                                else dict(image=source, strength=strength))
                with torch.inference_mode():
                    result = pipeline(prompt=PHOTO_PROMPT if photo else config['generation']['prompt'],
                          negative_prompt=PHOTO_NEGATIVE if photo else config['generation']['negative_prompt'],
                          **conditioning, num_inference_steps=30, guidance_scale=cfg,
                          generator=torch.Generator('cpu').manual_seed(pair_seed(42, 'train', row['template_id'])),
                          eta=0.)
                image = result.images[0].resize((512, 128), Image.Resampling.LANCZOS)
                path = out / (row['template_id'] + '.png')
                image.save(path)
                results.append(dict(case=name, template_id=row['template_id'], sha256=sha256(path),
                                    safety_flags=pipeline._last_safety_flags))
            write_json(args.out / 'records.json', results)
            print('Complete:', name, flush=True)
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.out / 'completed.json', dict(images=len(results)))


if __name__ == '__main__':
    main()
