"""Make a GGUF of the Fish text tower only, preserving the original HF directory."""

import json
import os
import subprocess
import sys
from pathlib import Path

src = Path(
    next((a for a in sys.argv[1:] if a != "--dry-run"), "models/thinker")
).resolve()
dry = "--dry-run" in sys.argv
if not dry:
    assert (
        Path("models/thinker.verified").read_text().strip()
        == "ef956067ef3ec89fc59d9391719b5472854d8a59"
    )
dst = Path("models/header-test" if dry else "models/language")
dst.mkdir(exist_ok=True)
cfg = json.loads((src / "config.json").read_text())["text_config"]
assert cfg["model_type"] == "fish_omni_text" and cfg["mlp_layer_types"] == ["moe"] * 40
cfg.update(
    architectures=["Qwen3_5MoeForCausalLM"],
    model_type="qwen3_5_moe_text",
    full_attention_interval=4,
    dtype="bfloat16",
    mtp_num_hidden_layers=0,
    mlp_layer_types=["sparse"] * 40,
)
cfg["rope_parameters"]["mrope_section"] = [11, 11, 10]
(dst / "config.json").write_text(json.dumps(cfg))
for path in src.iterdir():
    if (
        path.name
        in (
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "model.safetensors.index.json",
            "LICENSE",
        )
        or path.suffix == ".safetensors"
    ):
        if not (dst / path.name).exists():
            (dst / path.name).symlink_to(path)
os.environ.update(
    OMP_NUM_THREADS="6",
    HF_HUB_OFFLINE="1",
    CUDA_VISIBLE_DEVICES="",
    LD_LIBRARY_PATH=str(Path("lib").resolve()),
)
temp = Path("models/.language.bf16.gguf")
out = Path("models/Fish-Realtime1-Mini-Thinker-Q8_0.gguf")
args = [
    sys.executable,
    "lib/convert_hf_to_gguf.py",
    str(dst),
    "--model-name",
    "Fish Realtime1 Mini Thinker",
    "--outfile",
    str(temp),
    "--no-mtp",
    "--outtype",
    "bf16",
]
if dry:
    subprocess.run(args + ["--dry-run"], check=True)
    sys.exit()
if out.exists():
    raise SystemExit("Already converted")
subprocess.run(args, check=True)
assert 69e9 < temp.stat().st_size < 70e9
target = out.with_suffix(".part")
subprocess.run(["lib/llama-quantize", str(temp), str(target), "Q8_0", "8"], check=True)
assert 36e9 < target.stat().st_size < 39e9
target.replace(out)
temp.unlink()
print("Ready:", out)
