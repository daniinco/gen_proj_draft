"""Offline integration: real Diffusers/PEFT operations on a tiny random model.

These are technical checks, never evidence of realistic image quality.
"""
import copy
import json
from pathlib import Path

import pytest
import torch
from diffusers import (AutoencoderKL, DDIMScheduler, StableDiffusionPipeline,
                       UNet2DConditionModel)
from safetensors.torch import load_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
from PIL import UnidentifiedImageError

from common import load_config, read_json, sha256
from data import prepare
from generation import configure_safety_checker, generate, load_pipeline
from training import add_adapter, train
from test_workflow import crops_fixture, templates_fixture


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    root = tmp_path_factory.mktemp("tiny-model")
    tokenizer_dir = root / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "vocab.json").write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1}))
    (tokenizer_dir / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(tokenizer_dir / "vocab.json"), str(tokenizer_dir / "merges.txt"), model_max_length=8)
    encoder = CLIPTextModel(CLIPTextConfig(vocab_size=2, hidden_size=8, intermediate_size=16,
                                          num_hidden_layers=1, num_attention_heads=2,
                                          max_position_embeddings=8, bos_token_id=0, eos_token_id=1,
                                          pad_token_id=1))
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                               down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                               up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                               block_out_channels=(8, 8), layers_per_block=1, norm_num_groups=4,
                               cross_attention_dim=8, attention_head_dim=2)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4,
                        block_out_channels=(8, 8, 8, 8), layers_per_block=1,
                        norm_num_groups=4, sample_size=64)
    scheduler = DDIMScheduler(num_train_timesteps=20, clip_sample=False, steps_offset=1)
    pipeline = StableDiffusionPipeline(vae, encoder, tokenizer, unet, scheduler,
                                       safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipeline.save_pretrained(root)
    return root


def tiny_config(model):
    config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    config["model"] = {"id": str(model), "revision": "local", "local_files_only": True}
    config["train"].update(precision="fp32", rank=2, alpha=4, batch_size=1,
                           max_steps=2, checkpoint_every=1, learning_rate=0.001)
    config["generation"].update(precision="fp32", steps=2, strength=1.0, guidance_scale=1.0)
    return config


def test_only_adapter_parameters_are_trainable(tiny_model):
    unet = UNet2DConditionModel.from_pretrained(tiny_model, subfolder="unet")
    add_adapter(unet, {"rank": 2, "alpha": 4})
    assert all("lora_" in name for name, parameter in unet.named_parameters() if parameter.requires_grad)
    assert any(not p.requires_grad for p in unet.parameters())


@pytest.mark.parametrize('array_type', ['torch', 'numpy'])
def test_flag_only_keeps_pixels_and_reports_classifier_flags(array_type):
    import numpy as np
    class FakePipeline:
        def run_safety_checker(self, image, device, dtype):
            image[...] = 0
            return image, [True]
    pipeline = FakePipeline()
    configure_safety_checker(pipeline, 'flag_only')
    original = torch.ones((1, 3, 8, 8)) if array_type == 'torch' else np.ones((1, 8, 8, 3))
    result, normalization_flags = pipeline.run_safety_checker(original, 'cpu', None)
    assert result is original
    assert bool((result == 1).all())
    assert normalization_flags is None
    assert pipeline._last_safety_flags == [True]


@pytest.mark.parametrize("variant", ["lora", "dora", "locon"])
def test_training_resume_generation_and_adapter_isolation(tmp_path, tiny_model, variant):
    config = tiny_config(tiny_model)
    config["train"].update(variant=variant, conv_rank=1, conv_alpha=2)
    crops, splits = crops_fixture(tmp_path)
    prepared = tmp_path / "prepared"
    prepare(crops, splits, prepared, config["caption"])
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    result = train(prepared, full, config, "cpu")
    assert result["status"] == "complete"
    result = train(prepared, resumed, config, "cpu", stop_after=1)
    assert result["status"] == "paused"
    # Simulate interruption after committing a checkpoint but before its pointer.
    (resumed / "latest.json").unlink()
    result = train(prepared, resumed, config, "cpu", resume=True)
    assert result["status"] == "complete"
    first = load_file(full / "adapter/pytorch_lora_weights.safetensors")
    second = load_file(resumed / "adapter/pytorch_lora_weights.safetensors")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)
    changed = copy.deepcopy(config)
    changed["train"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match="protocol changed"):
        train(prepared, resumed, changed, "cpu", resume=True)
    manifest = templates_fixture(tmp_path / "templates")
    output = tmp_path / "generation"
    generate(manifest, output, config, "train", ["C", "D"], full / "adapter", device_name="cpu")
    c, d = (output / "train" / mode / "tpl_0001.png" for mode in ("C", "D"))
    original = sha256(c)
    assert original != sha256(d)
    records = [read_json(output / "train" / mode / "records/tpl_0001.json") for mode in ("C", "D")]
    assert records[0]["seed"] == records[1]["seed"]
    assert records[0]["template_sha256"] == records[1]["template_sha256"]
    # Re-running with completed records must not change anything.
    generate(manifest, output, config, "train", ["D", "C"], full / "adapter", device_name="cpu")
    assert sha256(c) == original
    c.write_bytes(b"corrupt")
    with pytest.raises(UnidentifiedImageError):
        generate(manifest, output, config, "train", ["C"], full / "adapter", device_name="cpu")
    # Generating C after D in a fresh run must still reproduce the untouched base.
    another = tmp_path / "reverse"
    generate(manifest, another, config, "train", ["D", "C"], full / "adapter", device_name="cpu")
    assert sha256(another / "train/C/tpl_0001.png") == original
    pipeline = load_pipeline(tiny_model, torch.device("cpu"), torch.float32, full / "adapter")
    assert pipeline.unet.peft_config["plates"].lora_alpha == 4
    assert pipeline.unet.peft_config["plates"].use_dora == (variant == "dora")
    # The exported adapter must reproduce the in-training UNet, including DoRA
    # magnitude vectors and the separate convolution rank/alpha for LoCon.
    from peft import set_peft_model_state_dict
    expected_unet = UNet2DConditionModel.from_pretrained(tiny_model, subfolder="unet")
    add_adapter(expected_unet, config["train"])
    state = torch.load(full / "checkpoints/step-000002/state.pt", weights_only=True)
    set_peft_model_state_dict(expected_unet, state["lora"])
    expected_unet.eval()
    pipeline.unet.eval()
    latent, text = torch.randn(1, 4, 8, 8), torch.randn(1, 8, 8)
    with torch.no_grad():
        expected = expected_unet(latent, torch.tensor([5]), encoder_hidden_states=text).sample
        restored = pipeline.unet(latent, torch.tensor([5]), encoder_hidden_states=text).sample
    assert torch.allclose(expected, restored, atol=1e-6, rtol=1e-6)
    if variant == "locon":
        assert pipeline.unet.down_blocks[0].resnets[0].conv1.r["plates"] == 1
        assert pipeline.unet.down_blocks[0].resnets[0].conv1.lora_alpha["plates"] == 2
    # Missing records (interruption before commit) are reproduced with the same seed.
    (output / "train/C/records/tpl_0001.json").unlink()
    generate(manifest, output, config, "train", ["C"], full / "adapter", device_name="cpu")
    assert sha256(c) == original
    changed = copy.deepcopy(config)
    changed["generation"]["strength"] = 0.5
    with pytest.raises(ValueError, match="protocol changed"):
        generate(manifest, output, changed, "train", ["C"], device_name="cpu")


@pytest.mark.parametrize('generation_mode', ['img2img', 'text2img'])
def test_internal_resolution_keeps_original_handoff(tmp_path, tiny_model, generation_mode):
    config = tiny_config(tiny_model)
    config['train']['working_scale'] = 2
    config['generation']['working_scale'] = 2
    config['generation']['mode'] = generation_mode
    if generation_mode == 'text2img':
        config['generation']['strength'] = 1.
    crops, splits = crops_fixture(tmp_path)
    prepared = tmp_path / 'prepared'
    prepare(crops, splits, prepared, config['caption'])
    training = tmp_path / 'training'
    train(prepared, training, config, 'cpu')
    metadata = read_json(training / 'adapter/metadata.json')
    assert metadata['train']['working_scale'] == 2
    manifest = templates_fixture(tmp_path / 'templates')
    output = tmp_path / 'generation'
    generate(manifest, output, config, 'train', ['D'], training / 'adapter', device_name='cpu')
    from PIL import Image
    with Image.open(output / 'train/D/tpl_0001.png') as image:
        assert image.size == (512, 128)
    assert read_json(output / 'protocol.json')['generation']['working_scale'] == 2
    config['generation']['working_scale'] = 1
    with pytest.raises(ValueError, match='match adapter training resolution'):
        generate(manifest, tmp_path / 'mismatched', config, 'train', ['D'],
                 training / 'adapter', device_name='cpu')
