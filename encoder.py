"""Realtime1-Mini-Thinker audio tower for a single complete 16 kHz utterance.

Matches the clip path in vllm-project/vllm-omni PR 12270, c85d624250d2
(fish_realtime/audio_frontend.py and audio_encoder.py). No checkpoint code
runs. Feed the returned rows between one pair of audio_start/audio_end tokens.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


def _mel_bank():
    # Triangular, area-normalized Slaney filters. The mel spacing switches
    # from linear to logarithmic at 1 kHz.
    log_step = math.log(6.4) / 27
    mels = torch.linspace(0, 15 + math.log(8) / log_step, 130, dtype=torch.float32)
    hz = torch.where(mels < 15, mels * (200 / 3), 1000 * ((mels - 15) * log_step).exp())
    freq = torch.linspace(0, 8000, 201, dtype=torch.float32)
    diffs = hz[:, None] - freq
    width = hz.diff()[:, None]
    triangles = torch.minimum(-diffs[:-2] / width[:-1], diffs[2:] / width[1:])
    return triangles.clamp_min(0) * (2 / (hz[2:] - hz[:-2]))[:, None]


def _features(samples):
    wav = torch.from_numpy(samples)
    wav = F.pad(wav, (0, -len(wav) % 640))
    spec = torch.stft(
        wav,
        400,
        hop_length=160,
        window=torch.hann_window(400),
        center=False,
        return_complex=True,
    )
    # The complete-clip path drops the last STFT frame (97 frames per 1 s clip).
    log_mel = (_mel_bank() @ spec[:, :-1].abs().square()).clamp_min(1e-10).log10()
    return (log_mel.clamp_min(log_mel.max() - 8) + 4) * 0.25


def _rotate(x, cos, sin):
    # Fish uses interleaved real/imaginary pairs for audio RoPE.
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    pair = torch.stack((real * cos - imag * sin, imag * cos + real * sin), dim=-1)
    return pair.flatten(-2).to(x.dtype)


class _Layer(nn.Module):
    def __init__(self, width, heads, ffn):
        super().__init__()
        self.heads = heads
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.self_attn = nn.ModuleDict(
            {
                name: nn.Linear(width, width)
                for name in ("q_proj", "k_proj", "v_proj", "out_proj")
            }
        )
        self.final_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ffn)
        self.fc2 = nn.Linear(ffn, width)

    def forward(self, x, cos, sin, mask):
        h = self.self_attn_layer_norm(x)
        q, k, v = (
            self.self_attn[name](h).view(len(x), self.heads, -1)
            for name in ("q_proj", "k_proj", "v_proj")
        )
        q = _rotate(q, cos, sin)
        k = _rotate(k, cos, sin)
        attn = F.scaled_dot_product_attention(
            *(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)),
            attn_mask=mask,
            is_causal=mask is None,
        )
        x = x + self.self_attn["out_proj"](
            attn.squeeze(0).transpose(0, 1).reshape_as(x)
        )
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _Tower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["d_model"]
        heads = cfg["encoder_attention_heads"]
        self.head_dim = width // heads
        self.rope_base = cfg["rope_base"]
        self.lookback = cfg["attention_window_size"][0]
        channels = cfg["downsample_hidden_size"]
        self.conv2d1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv_out = nn.Linear(channels * 16, width, bias=False)
        self.layers = nn.ModuleList(
            _Layer(width, heads, cfg["encoder_ffn_dim"])
            for _ in range(cfg["encoder_layers"])
        )
        self.ln_post = nn.LayerNorm(width)
        proj = cfg.get("proj_hidden_dim") or width
        self.proj1 = nn.Linear(width, proj)
        self.proj2 = nn.Linear(proj, cfg["output_dim"])

    def forward(self, mel):
        # The conv stem restarts at every 100 frames. Pad a partial last block
        # only when there is a full block in the batch, then trim before RoPE.
        frames = mel.size(1)
        full, tail = divmod(frames, 100)
        count = 13 * full + (tail + 7) // 8
        blocks = F.pad(mel, (0, -frames % 100 if full else 0))
        blocks = blocks.view(128, -1, min(100, frames)).transpose(0, 1).unsqueeze(1)
        out = []
        for x in blocks.split(8):
            x = x.contiguous(memory_format=torch.channels_last)
            for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
                x = F.gelu(conv(x))
            out.append(self.conv_out(x.permute(0, 3, 1, 2).flatten(2)).flatten(0, 1))
        x = torch.cat(out, dim=0)[:count]

        pos = torch.arange(count, device=x.device)
        freq = (
            torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim
        )
        angle = torch.outer(pos, 1 / (self.rope_base**freq))[:, None, :]
        # Reference uses a BF16 lookup table, then FP32 rotary math.
        cos = angle.cos().bfloat16().float()
        sin = angle.sin().bfloat16().float()
        mask = None
        if count > self.lookback + 1:
            distance = pos[:, None] - pos
            mask = (distance >= 0) & (distance <= self.lookback)
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.proj2(F.gelu(self.proj1(self.ln_post(x))))


class FishEncoder:
    """Use the Thinker audio encoder + projector directly from HF safetensors."""

    def __init__(self, model_dir, device="cpu", dtype=None):
        root = Path(model_dir)
        cfg = json.loads((root / "config.json").read_text())
        audio = cfg["audio_encoder_config"]
        if (
            audio["model_type"] != "fish_qwen3_audio_encoder"
            or audio["n_window"] != 50
            or audio["num_mel_bins"] != 128
            or audio["pe_mode"] != "rope"
            or audio["attention_window_size"] != [255, 0]
            or audio["output_dim"] != cfg["text_config"]["hidden_size"]
            or cfg["fish_audio_frontend"]
            != {
                "schema": 1,
                "sample_rate": 16000,
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "n_mels": 128,
                "pad_multiple": 640,
                "mel_center": False,
            }
        ):
            raise ValueError("Unsupported Fish audio configuration")
        self.device = torch.device(device)
        self.dtype = dtype or (
            torch.bfloat16 if self.device.type == "cuda" else torch.float32
        )
        with torch.device("meta"):
            self.tower = _Tower(audio)
        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        by_shard = defaultdict(list)
        for key, shard in index.items():
            if key.startswith("audio_encoder."):
                if Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise ValueError("Invalid Fish encoder shard name")
                by_shard[shard].append(key)
        state = {}
        for shard, keys in by_shard.items():
            with safe_open(root / shard, framework="pt", device="cpu") as f:
                for key in keys:
                    state[key.removeprefix("audio_encoder.")] = f.get_tensor(key).to(
                        device=self.device, dtype=self.dtype
                    )
        self.tower.load_state_dict(state, strict=True, assign=True)
        self.tower.requires_grad_(False).eval().to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def encode(self, samples):
        """Map 1-D float32 PCM at 16 kHz to contiguous float32 [tokens, 2048]."""
        pcm = np.require(samples, dtype=np.float32, requirements=["C", "W"])
        if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
            raise ValueError("Expected a nonempty finite mono PCM clip")
        mel = _features(pcm).to(device=self.device, dtype=self.dtype)
        return self.tower(mel).float().cpu().contiguous().numpy()
