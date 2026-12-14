"""Deterministic held-out noise prediction, independent of the training RNG."""
from __future__ import annotations

from pathlib import Path

from common import fingerprint


def disjoint(train, validation):
    if train["caption"] != validation["caption"]:
        raise ValueError("Training and validation captions differ")
    for field in ("frame_id", "sha256", "instance_id"):
        if {r[field] for r in train["images"]} & {r[field] for r in validation["images"]}:
            raise ValueError(f"Training/validation leakage by {field}")
    if not validation["images"]:
        raise ValueError("Validation set is empty")


def noise_loss(components, prompt, root, inventory, device, dtype, settings, model_size=None):
    import numpy as np
    import torch
    from PIL import Image

    unet, vae, scheduler = (components[k] for k in ("unet", "vae", "scheduler"))
    was_training = unet.training
    unet.eval()
    losses = []
    try:
        with torch.no_grad():
            for row in inventory["images"]:
                with Image.open(Path(root) / row["path"]) as image:
                    image = image.convert('RGB')
                    if model_size is not None and image.size != model_size:
                        image = image.resize(model_size, Image.Resampling.LANCZOS)
                    pixels = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
                pixels = (pixels.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1).to(device)
                # The posterior mean and local generators make every comparison use
                # exactly the same latents, noise and timesteps, including after resume.
                latent = (vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor).to(dtype)
                for repeat in range(settings["noise_samples"]):
                    seed = int(fingerprint([settings["seed"], row["instance_id"], repeat])[:8], 16)
                    rng = torch.Generator(device="cpu").manual_seed(seed)
                    noise = torch.randn(latent.shape, generator=rng, dtype=torch.float32).to(device, dtype)
                    timestep = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=rng).to(device)
                    noisy = scheduler.add_noise(latent, noise, timestep)
                    if scheduler.config.prediction_type == "epsilon":
                        target = noise
                    elif scheduler.config.prediction_type == "v_prediction":
                        target = scheduler.get_velocity(latent, noise, timestep)
                    else:
                        raise ValueError("Unsupported scheduler prediction_type")
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                        prediction = unet(noisy, timestep, prompt).sample
                    loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite validation loss")
                    losses.append(float(loss))
    finally:
        unet.train(was_training)
    return sum(losses) / len(losses)
