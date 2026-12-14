"""Paired generation with RGB, contour, or text conditioning."""
from __future__ import annotations

import gc
import io
import time
from pathlib import Path

from PIL import Image

from common import (SCHEMA, SIZE, atomic_bytes, fingerprint, lock, model_reference,
                    read_json, sha256, torch_device, versions, working_size, write_csv, write_json)
from data import check_image, load_templates, template_inventory

LOG_FIELDS = ["template_id", "pool", "mode", "seed", "status", "template_sha256",
              "output_sha256", "safety_flagged", "seconds", "record_sha256"]


def pair_seed(base_seed, pool, template_id):
    return int(fingerprint([base_seed, pool, template_id])[:8], 16)


def adapter_metadata(directory, reference):
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    if metadata["schema"] != SCHEMA or metadata["base_model"] != reference:
        raise ValueError("LoRA was trained on a different base model")
    if sha256(directory / "pytorch_lora_weights.safetensors") != metadata["weights_sha256"]:
        raise ValueError("LoRA weights changed or are corrupted")
    selection = metadata.get("selection")
    if selection:
        if selection["completed_steps"] != metadata["train"]["max_steps"] or (
            selection["selected_step"] != metadata["step"]):
            raise ValueError("Adapter selection does not come from completed training")
    elif metadata["step"] != metadata["train"]["max_steps"]:
        raise ValueError("Use the completed or validation-selected adapter")
    return metadata


def configure_safety_checker(pipeline, policy):
    if policy == 'replace':
        return
    if policy != 'flag_only':
        raise ValueError('Unknown safety checker policy')
    original = pipeline.run_safety_checker

    def flag_only(image, device, dtype):
        # The stock checker can zero its input in place. Keep the original pixels.
        checked = image.clone() if hasattr(image, 'clone') else image.copy()
        _, flags = original(checked, device, dtype)
        pipeline._last_safety_flags = flags
        # None makes Diffusers denormalize every original image normally.
        return image, None

    pipeline.run_safety_checker = flag_only


def load_pipeline(model_path, device, dtype, adapter=None, scale=1.0, safety_checker='replace', settings=None):
    from diffusers import (ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline,
                           StableDiffusionImg2ImgPipeline, StableDiffusionPipeline)
    settings = settings or {}
    mode = settings.get('mode', 'img2img')
    components = {}
    if mode == 'controlnet':
        control = settings['controlnet']
        components['controlnet'] = ControlNetModel.from_pretrained(
            control['id'], revision=control['revision'], variant='fp16',
            torch_dtype=dtype, use_safetensors=True)
        pipeline_type = StableDiffusionControlNetPipeline
    elif mode == 'text2img':
        pipeline_type = StableDiffusionPipeline
    elif mode == 'img2img':
        pipeline_type = StableDiffusionImg2ImgPipeline
    else:
        raise ValueError('Unknown generation mode')
    pipeline = pipeline_type.from_pretrained(model_path, torch_dtype=dtype, local_files_only=True,
                                             use_safetensors=True, **components)
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    configure_safety_checker(pipeline, safety_checker)
    if adapter is not None:
        pipeline.load_lora_weights(str(adapter), adapter_name="plates")
        pipeline.set_adapters("plates", adapter_weights=scale)
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def conditioning_inputs(image, settings):
    mode = settings.get('mode', 'img2img')
    if mode == 'img2img':
        return dict(image=image, strength=settings['strength'])
    result = dict(width=image.width, height=image.height)
    if mode == 'controlnet':
        import cv2
        import numpy as np
        control = settings['controlnet']
        edges = cv2.Canny(np.asarray(image), control['low_threshold'], control['high_threshold'])
        result.update(image=Image.fromarray(np.repeat(edges[:, :, None], 3, axis=2)),
                      controlnet_conditioning_scale=control['scale'],
                      control_guidance_start=control['start'], control_guidance_end=control['end'])
    elif mode != 'text2img':
        raise ValueError('Unknown generation mode')
    return result


def verified_records(directory, mode_protocol):
    directory = Path(directory)
    rows = []
    for template in mode_protocol["templates"]:
        identity = {"protocol_sha256": fingerprint(mode_protocol), "template_id": template["template_id"],
                    "template_sha256": template["sha256"], "pool": template["pool"],
                    "mode": mode_protocol["mode"],
                    "seed": pair_seed(mode_protocol["generation"]["seed"], template["pool"], template["template_id"])}
        record_path = directory / "records" / f"{template['template_id']}.json"
        if not record_path.exists():
            continue
        record = read_json(record_path)
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Generation record changed: {record_path}")
        if record.get("status") != "complete":
            continue
        content = {key: value for key, value in record.items() if key != "record_sha256"}
        if fingerprint(content) != record.get("record_sha256"):
            raise ValueError(f"Generation record checksum mismatch: {record_path}")
        image = directory / f"{template['template_id']}.png"
        check_image(image)
        if sha256(image) != record["output_sha256"]:
            raise ValueError(f"Generated image changed: {image}")
        rows.append(record)
    return rows


def generate(manifest, output, config, pool, modes, adapter=None, template_root=None,
             device_name="cuda:0", limit=None):
    import torch
    templates = load_templates(manifest, template_root)
    selected = [row for row in templates if row["pool"] == pool]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"No templates in pool {pool}")
    if not modes or set(modes) - {"C", "D"}:
        raise ValueError("Modes must be C and/or D")
    if "D" in modes and adapter is None:
        raise ValueError("Mode D requires --adapter")
    output = Path(output).resolve()
    settings = config["generation"]
    model_size = working_size(settings)
    device, dtype = torch_device(device_name, settings["precision"])
    environment = versions()
    if settings.get('mode') == 'controlnet':
        import cv2
        environment['opencv'] = cv2.__version__
    # Pin a common base revision. D can be generated first or concurrently with C.
    with lock(output):
        prior = read_json(output / "protocol.json") if (output / "protocol.json").exists() else None
        pinned = prior["base_model"] if prior else (
            read_json(Path(adapter) / "metadata.json")["base_model"] if adapter is not None else None)
        model_path, reference = model_reference(config, pinned)
        protocol = {"schema": SCHEMA, "base_model": reference, "model_spec": config["model"],
                    "generation": settings, "templates": template_inventory(templates),
                    "limit": limit, "versions": environment, "device_type": device.type}
        if prior and protocol != prior:
            raise ValueError("Generation protocol changed; choose a new output directory")
        write_json(output / "protocol.json", protocol)
    metadata = adapter_metadata(adapter, reference) if adapter is not None else None
    if metadata is not None and 'D' in modes and working_size(metadata['train']) != model_size:
        raise ValueError('Generation working_scale must match adapter training resolution')
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    results = []
    for mode in dict.fromkeys(modes):
        directory = output / pool / mode
        mode_protocol = {"schema": SCHEMA, "parent_sha256": fingerprint(protocol),
                         "base_model": reference, "generation": settings,
                         "templates": template_inventory(selected), "mode": mode,
                         "adapter": metadata if mode == "D" else None}
        with lock(directory):
            path = directory / "protocol.json"
            if path.exists() and read_json(path) != mode_protocol:
                raise ValueError(f"Mode {mode} settings or adapter changed")
            write_json(path, mode_protocol)
            complete = {row["template_id"]: row for row in verified_records(directory, mode_protocol)}
            pending = [row for row in selected if row["template_id"] not in complete]
            pipeline = load_pipeline(model_path, device, dtype, adapter if mode == "D" else None,
                                     settings["lora_scale"], settings.get('safety_checker', 'replace'), settings) if pending else None
            try:
                for template in pending:
                    image_id = template["template_id"]
                    record = {"protocol_sha256": fingerprint(mode_protocol), "template_id": image_id,
                              "template_sha256": template["sha256"], "pool": pool, "mode": mode,
                              "seed": pair_seed(settings["seed"], pool, image_id)}
                    started = time.monotonic()
                    try:
                        if sha256(template["path"]) != template["sha256"]:
                            raise ValueError("Template changed during generation")
                        with Image.open(template["path"]) as source:
                            source = source.convert('RGB')
                            if source.size != model_size:
                                source = source.resize(model_size, Image.Resampling.LANCZOS)
                            with torch.inference_mode():
                                generated = pipeline(
                                    prompt=settings["prompt"], negative_prompt=settings["negative_prompt"],
                                    **conditioning_inputs(source, settings),
                                    num_inference_steps=settings["steps"], guidance_scale=settings["guidance_scale"],
                                    generator=torch.Generator(device="cpu").manual_seed(record["seed"]),
                                    num_images_per_prompt=1, eta=0.0,
                                )
                        image = generated.images[0]
                        if image.size != model_size:
                            raise ValueError("Pipeline changed the requested rectangular size")
                        if image.size != SIZE:
                            image = image.resize(SIZE, Image.Resampling.LANCZOS)
                        buffer = io.BytesIO()
                        image.convert("RGB").save(buffer, format="PNG")
                        destination = directory / f"{image_id}.png"
                        atomic_bytes(destination, buffer.getvalue())
                        flags = (pipeline._last_safety_flags if settings.get('safety_checker') == 'flag_only'
                                 else generated.nsfw_content_detected)
                        record.update(status="complete", output_sha256=sha256(destination),
                                      safety_flagged=None if flags is None else bool(flags[0]),
                                      seconds=time.monotonic() - started)
                        record["record_sha256"] = fingerprint(record)
                        write_json(directory / "records" / f"{image_id}.json", record)
                        complete[image_id] = record
                        print(f"{pool}/{mode}: {len(complete)}/{len(selected)}", flush=True)
                    except Exception as exc:
                        # Do not log exception bodies: upstream errors can contain signed URLs.
                        record.update(status="failed", error_type=type(exc).__name__)
                        write_json(directory / "records" / f"{image_id}.json", record)
                        raise RuntimeError(f"Generation failed for {pool}/{mode}/{image_id}: "
                                           f"{type(exc).__name__}") from None
            finally:
                write_csv(directory / "generation.csv", list(complete.values()), LOG_FIELDS)
                del pipeline
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            summary = {"pool": pool, "mode": mode, "expected": len(selected), "complete": len(complete),
                       "protocol_sha256": fingerprint(mode_protocol)}
            write_json(directory / "completed.json", summary)
            results.append(summary)
    return results
