"""Offline regression test for the clip encoder. No model download required."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from encoder import FishEncoder, _Tower
from safetensors.torch import save_file


class EncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg = {
            "audio_encoder_config": {
                "model_type": "fish_qwen3_audio_encoder",
                "pe_mode": "rope",
                "n_window": 50,
                "num_mel_bins": 128,
                "attention_window_size": [255, 0],
                "d_model": 16,
                "encoder_attention_heads": 2,
                "encoder_layers": 2,
                "encoder_ffn_dim": 28,
                "downsample_hidden_size": 4,
                "output_dim": 8,
                "rope_base": 10000,
            },
            "fish_audio_frontend": {
                "schema": 1,
                "sample_rate": 16000,
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "n_mels": 128,
                "pad_multiple": 640,
                "mel_center": False,
            },
            "text_config": {"hidden_size": 8},
        }
        (root / "config.json").write_text(json.dumps(cfg))
        state = {}
        for name, p in _Tower(cfg["audio_encoder_config"]).named_parameters():
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
            data = np.random.default_rng(seed).normal(0, 0.12, tuple(p.shape))
            if "norm.weight" in name or name == "ln_post.weight":
                data += 1
            state["audio_encoder." + name] = torch.from_numpy(data.astype(np.float32))
        save_file(state, str(root / "audio.safetensors"))
        index = {name: "audio.safetensors" for name in state}
        index["lm_head.weight"] = "unused.safetensors"
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
        cls.encoder = FishEncoder(root)

    def test_reference_clip_embeddings(self):
        # Last row (first four columns) from vLLM-Omni c85d624250d2 with the
        # above small CPU fixture. The long clip exercises the sliding mask.
        cases = [
            (10000, 8, [-0.20791605, 0.05169995, 0.16978177, 0.01893154]),
            (16000, 13, [-0.20191205, 0.03659674, 0.16897425, 0.01141448]),
            (16001, 14, [-0.23427948, 0.03945617, 0.15871719, -0.00690696]),
            (24123, 20, [-0.21946540, 0.04645028, 0.16182229, 0.01209905]),
            (340032, 277, [-0.21386038, 0.04681264, 0.16286504, 0.01135825]),
        ]
        for samples, count, expected in cases:
            with self.subTest(samples=samples):
                pcm = (
                    np.random.default_rng(189)
                    .normal(0, 0.25, samples)
                    .astype(np.float32)
                )
                y = self.encoder.encode(pcm)
                self.assertEqual(y.shape, (count, 8))
                self.assertEqual(y.dtype, np.float32)
                self.assertTrue(y.flags.c_contiguous)
                np.testing.assert_allclose(y[-1, :4], expected, atol=2e-5)

    def test_invalid_input(self):
        for pcm in ([], [np.nan], [np.inf], [[0.1, 0.2]]):
            with self.assertRaises(ValueError):
                self.encoder.encode(pcm)
