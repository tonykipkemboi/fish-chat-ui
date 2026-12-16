"""Install the selected voices from the same revision as the original Lessac voice."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voices import VOICES

revision = "58a8b9408e89ae616f72cdef2df05ebce43aa58d"
url = f"https://huggingface.co/rhasspy/piper-voices/resolve/{revision}/"
folder = Path("models/piper")
folder.mkdir(exist_ok=True, parents=True)


def fetch(path, dest):
    subprocess.run(
        [
            "curl",
            "--proto",
            "=https",
            "--retry",
            "4",
            "--retry-all-errors",
            "-fLsS",
            "--max-time",
            "180",
            url + path,
            "-o",
            str(dest),
        ],
        check=True,
    )


index = folder / "voices.json"
fetch("voices.json", index)
catalog = json.loads(index.read_text())


def install(name):
    stem = VOICES[name][0]
    info = catalog[stem]
    assert info["num_speakers"] == 1
    for remote, h in info["files"].items():
        filename = Path(remote).name
        assert filename in ["MODEL_CARD", stem + ".onnx", stem + ".onnx.json"]
        p = folder / (stem + ".MODEL_CARD" if filename == "MODEL_CARD" else filename)
        tmp = p.with_suffix(p.suffix + ".part")
        check = p if p.exists() else tmp
        if check == tmp:
            fetch(remote, tmp)
        assert check.stat().st_size == h["size_bytes"], remote
        with check.open("rb") as f:
            assert hashlib.file_digest(f, "md5").hexdigest() == h["md5_digest"], remote
        if check == tmp:
            tmp.replace(p)
    assert (
        json.loads((folder / (stem + ".onnx.json")).read_text())["audio"]["sample_rate"]
        == 22050
    )
    print("Verified", stem, flush=True)


with ThreadPoolExecutor(4) as pool:
    list(pool.map(install, VOICES))
