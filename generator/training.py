"""Single-GPU rectangular SD 1.5 LoRA training with resumable optimizer state."""
from __future__ import annotations

import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

from common import (SCHEMA, fingerprint, lock, model_reference, read_json, sha256,
                    torch_device, versions, working_size, write_csv, write_json)
from data import load_prepared

TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def load_components(path):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    return {
        "tokenizer": CLIPTokenizer.from_pretrained(path, subfolder="tokenizer"),
        "text_encoder": CLIPTextModel.from_pretrained(path, subfolder="text_encoder"),
        "vae": AutoencoderKL.from_pretrained(path, subfolder="vae"),
        "unet": UNet2DConditionModel.from_pretrained(path, subfolder="unet"),
        "scheduler": DDPMScheduler.from_pretrained(path, subfolder="scheduler"),
    }


def add_adapter(unet, settings):
    from peft import LoraConfig
    variant = settings.get("variant", "lora")
    if variant not in {"lora", "dora", "locon"}:
        raise ValueError("Unsupported adapter variant")
    convolutions = ["conv1", "conv2"] if variant == "locon" else []
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=settings["rank"], lora_alpha=settings["alpha"],
                                init_lora_weights="gaussian", target_modules=TARGETS + convolutions,
                                use_dora=variant == "dora",
                                rank_pattern={name: settings.get("conv_rank", 4) for name in convolutions},
                                alpha_pattern={name: settings.get("conv_alpha", 4) for name in convolutions}))
    parameters = []
    for name, parameter in unet.named_parameters():
        if parameter.requires_grad:
            if "lora_" not in name:
                raise ValueError(f"Unexpected trainable base parameter: {name}")
            # Keep adapter master weights in FP32, even with BF16 autocast.
            parameter.data = parameter.data.float()
            parameters.append(parameter)
    if not parameters:
        raise ValueError("LoRA has no trainable parameters")
    return parameters


def adapter_state(unet):
    from peft import get_peft_model_state_dict
    return {key: value.detach().cpu().contiguous() for key, value in
            get_peft_model_state_dict(unet).items()}


def export_adapter(unet, directory, protocol, step, selection=None):
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    StableDiffusionPipeline.save_lora_weights(
        directory, unet_lora_layers=convert_state_dict_to_diffusers(adapter_state(unet)),
        safe_serialization=True, unet_lora_adapter_metadata=unet.peft_config["default"].to_dict(),
    )
    weights = directory / "pytorch_lora_weights.safetensors"
    write_json(directory / "metadata.json", {
        "schema": SCHEMA, "base_model": protocol["base_model"],
        "train": protocol["train"], "caption": protocol["caption"], "step": step,
        "protocol_sha256": fingerprint(protocol), "weights_sha256": sha256(weights),
        "selection": selection,
    })


def rng_state(device):
    import numpy as np
    import torch
    numpy = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [numpy[0], numpy[1].tolist(), numpy[2], numpy[3], numpy[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    import numpy as np
    import torch
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype="uint32"), *numpy[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def save_checkpoint(output, unet, optimizer, protocol, step, history, elapsed, device, validation_state=None):
    import torch
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    destination = checkpoints / f"step-{step:06d}"
    if destination.exists():
        raise ValueError(f"Checkpoint already exists: {destination}")
    temporary = Path(tempfile.mkdtemp(prefix=".writing-", dir=checkpoints))
    try:
        export_adapter(unet, temporary / "adapter", protocol, step)
        torch.save({"lora": adapter_state(unet), "optimizer": optimizer.state_dict(),
                    "rng": rng_state(device), "step": step, "history": history,
                    "elapsed": elapsed, "validation": validation_state}, temporary / "state.pt")
        write_json(temporary / "checkpoint.json", {
            "protocol_sha256": fingerprint(protocol), "step": step,
            "state_sha256": sha256(temporary / "state.pt"),
        })
        os.replace(temporary, destination)
        write_json(output / "latest.json", {"checkpoint": str(destination.relative_to(output))})
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def recover_checkpoint(output, protocol):
    """Recover a committed checkpoint if interruption preceded the latest-pointer write."""
    checkpoints = sorted((output / 'checkpoints').glob('step-*/checkpoint.json'))
    if not checkpoints:
        if (output / 'latest.json').exists():
            raise ValueError('Checkpoint pointer exists but checkpoint files are missing')
        return False  # Interrupted before the first checkpoint: restart from the fixed seed.
    path = checkpoints[-1]
    metadata = read_json(path)
    if metadata['protocol_sha256'] != fingerprint(protocol) or sha256(path.parent / 'state.pt') != metadata['state_sha256']:
        raise ValueError('Recovery checkpoint is corrupted or belongs to another protocol')
    write_json(output / 'latest.json', {'checkpoint': str(path.parent.relative_to(output))})
    return True


def train(data, output, config, device_name="cuda:0", resume=False, stop_after=None, validation_data=None):
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from PIL import Image
    from validation import disjoint, noise_loss

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use one process/GPU per training run; distributed training is not enabled")
    data, output = Path(data).resolve(), Path(output).resolve()
    inventory = load_prepared(data)
    validation_inventory = load_prepared(validation_data) if validation_data else None
    if validation_inventory:
        disjoint(inventory, validation_inventory)
    if inventory["caption"] != config["caption"]:
        raise ValueError("Caption changed; prepare a new dataset")
    settings = config["train"]
    model_size = working_size(settings)
    device, dtype = torch_device(device_name, settings["precision"])
    with lock(output):
        old = read_json(output / "protocol.json") if (output / "protocol.json").exists() else None
        model_path, reference = model_reference(config, old["base_model"] if old else None)
        protocol = {"schema": SCHEMA, "base_model": reference, "model_spec": config["model"],
                    "data_sha256": inventory["sha256"], "caption": config["caption"],
                    "train": settings, "versions": versions(), "device_type": device.type}
        if validation_inventory:
            protocol["validation"] = {"data_sha256": validation_inventory["sha256"],
                                      **config["validation"], "selection": "minimum_fixed_noise_mse"}
        if old and old != protocol:
            raise ValueError("Training protocol changed; choose a new output directory")
        if (output / "trained.json").exists():
            result = read_json(output / "trained.json")
            if sha256(output / "adapter" / "pytorch_lora_weights.safetensors") != result["adapter_sha256"]:
                raise ValueError("Completed adapter changed")
            return result
        if old and not resume:
            raise ValueError("Run exists; use --resume or a new output directory")
        if resume:
            if old is None:
                raise ValueError("No previous training protocol to resume")
            resume = recover_checkpoint(output, protocol)
        seed = settings["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        # Fail explicitly if a chosen kernel cannot reproduce the experiment.
        torch.use_deterministic_algorithms(True)
        components = load_components(model_path)
        vae, text_encoder, unet = (components[key] for key in ("vae", "text_encoder", "unet"))
        vae.requires_grad_(False).eval().to(device, dtype=torch.float32)
        text_encoder.requires_grad_(False).eval().to(device, dtype=dtype)
        unet.to(device, dtype=dtype)
        parameters = add_adapter(unet, settings)
        parameter_count = sum(parameter.numel() for parameter in parameters)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        unet.train()
        optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"],
                                      betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
        tokenizer, scheduler = components["tokenizer"], components["scheduler"]
        tokens = tokenizer(config["caption"], padding="max_length", max_length=tokenizer.model_max_length,
                           truncation=True, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            prompt = text_encoder(tokens)[0]
        step, history, previous_time = 0, [], 0.0
        validation_state = {"history": [], "best_step": None, "best_loss": None}
        if resume:
            checkpoint = output / read_json(output / "latest.json")["checkpoint"]
            metadata = read_json(checkpoint / "checkpoint.json")
            if metadata["protocol_sha256"] != fingerprint(protocol) or sha256(
                checkpoint / "state.pt") != metadata["state_sha256"]:
                raise ValueError("Checkpoint is corrupted or belongs to a different experiment")
            state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
            incompatible = set_peft_model_state_dict(unet, state["lora"])
            if incompatible.unexpected_keys:
                raise ValueError("Checkpoint adapter does not match UNet")
            optimizer.load_state_dict(state["optimizer"])
            step, history, previous_time = state["step"], state["history"], state["elapsed"]
            validation_state = state.get("validation") or validation_state
            restore_rng(state["rng"], device)
            if stop_after is not None and stop_after <= step:
                raise ValueError("stop-after must be greater than the resumed step")
        write_json(output / "protocol.json", protocol)
        write_json(output / "environment.json", {
            "versions": versions(), "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "cuda": torch.version.cuda,
            "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        })
        rows = inventory["images"]
        batches_per_epoch = math.ceil(len(rows) / settings["batch_size"])
        start = time.monotonic()
        max_steps = min(settings["max_steps"], stop_after) if stop_after is not None else settings["max_steps"]
        last_saved = step if resume else -1
        if validation_inventory and not validation_state["history"]:
            baseline = noise_loss(components, prompt, validation_data, validation_inventory,
                                  device, dtype, config["validation"], model_size)
            validation_state["history"].append({"step": 0, "noise_mse": baseline})
        while step < max_steps:
            epoch, batch = divmod(step, batches_per_epoch)
            order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
            chosen = order[batch * settings["batch_size"]:(batch + 1) * settings["batch_size"]]
            pixels = []
            for index in chosen:
                with Image.open(data / rows[index]["path"]) as image:
                    image = image.convert('RGB')
                    if image.size != model_size:
                        image = image.resize(model_size, Image.Resampling.LANCZOS)
                    pixels.append(torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
                                  .permute(2, 0, 1) / 127.5 - 1)
            pixels = torch.stack(pixels).to(device)
            with torch.no_grad():
                latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
                latents = latents.to(dtype)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps,
                                      (len(chosen),), device=device, dtype=torch.long)
            noisy = scheduler.add_noise(latents, noise, timesteps)
            if scheduler.config.prediction_type == "epsilon":
                target = noise
            elif scheduler.config.prediction_type == "v_prediction":
                target = scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError("Unsupported scheduler prediction_type")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                prediction = unet(noisy, timesteps, prompt.expand(len(chosen), -1, -1)).sample
                loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss; latest checkpoint remains intact")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, settings["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            elapsed = previous_time + time.monotonic() - start
            history.append({"step": step, "loss": float(loss.detach()), "seconds": elapsed})
            if step == 1 or step % 10 == 0:
                print(f"step {step}/{settings['max_steps']}, loss={history[-1]['loss']:.5f}", flush=True)
            if step % 25 == 0 or step == max_steps:
                write_csv(output / "loss.csv", history, ["step", "loss", "seconds"])
            if step % settings["checkpoint_every"] == 0 or step == max_steps:
                if validation_inventory and (step % settings["checkpoint_every"] == 0 or step == settings["max_steps"]):
                    value = noise_loss(components, prompt, validation_data, validation_inventory,
                                       device, dtype, config["validation"], model_size)
                    validation_state["history"].append({"step": step, "noise_mse": value})
                    if validation_state["best_loss"] is None or value < validation_state["best_loss"]:
                        validation_state.update(best_step=step, best_loss=value)
                    write_csv(output / "validation.csv", validation_state["history"], ["step", "noise_mse"])
                elapsed = previous_time + time.monotonic() - start
                save_checkpoint(output, unet, optimizer, protocol, step, history, elapsed, device, validation_state)
                last_saved = step
        if step < settings["max_steps"]:
            return {"status": "paused", "step": step, "checkpoint_step": last_saved}
        # A completed checkpoint can be resumed just to reconstruct final artifacts.
        adapter = output / "adapter"
        selected_step = validation_state["best_step"] if validation_inventory else step
        selection = {"method": "minimum_fixed_noise_mse" if validation_inventory else "fixed_budget",
                     "selected_step": selected_step, "completed_steps": step}
        if validation_inventory:
            best_dir = output / "checkpoints" / f"step-{selected_step:06d}"
            best_metadata = read_json(best_dir / "checkpoint.json")
            if sha256(best_dir / "state.pt") != best_metadata["state_sha256"]:
                raise ValueError("Selected checkpoint is corrupted")
            best = torch.load(best_dir / "state.pt", map_location="cpu", weights_only=True)
            set_peft_model_state_dict(unet, best["lora"])
            selection.update(validation_sha256=validation_inventory["sha256"],
                             validation_loss=validation_state["best_loss"])
            write_csv(output / "validation.csv", validation_state["history"], ["step", "noise_mse"])
        export_adapter(unet, adapter, protocol, selected_step, selection)
        write_csv(output / "loss.csv", history, ["step", "loss", "seconds"])
        result = {"status": "complete", "step": step, "training_seconds":
                  previous_time + time.monotonic() - start,
                  "trainable_parameters": parameter_count,
                  "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "adapter_sha256": sha256(adapter / "pytorch_lora_weights.safetensors"),
                  "protocol_sha256": fingerprint(protocol), "selection": selection}
        write_json(output / "trained.json", result)
        return result
