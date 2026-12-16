import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

meta = json.load(open("models/atd.json"))
assert meta["revision"] == "86d58f08907d3c9f304eff936109f586516fb2d2"
d = Path("models/atd")
chunksize = 64 * 1024 * 1024
work = Path("atd-recovery")
work.mkdir(exist_ok=True)


def fetch(params):
    name, start, end = params
    target = work / (name + "-" + str(start))
    url = (
        "https://huggingface.co/"
        + meta["repo"]
        + "/resolve/"
        + meta["revision"]
        + "/"
        + name
    )
    if target.exists() and target.stat().st_size == end - start:
        return target
    for attempt in range(5):
        cmd = [
            "curl",
            "--proto",
            "=https",
            "-sfL",
            "--retry",
            "3",
            "--retry-all-errors",
            "--max-time",
            "160",
            "--range",
            f"{start}-{end - 1}",
            url,
            "-o",
            str(target),
            "-w",
            "%{http_code}",
        ]
        out = subprocess.run(cmd, capture_output=True)
        if (
            out.returncode == 0
            and out.stdout == b"206"
            and target.stat().st_size == end - start
        ):
            print(name, start, end, flush=True)
            return target
        time.sleep(2 + attempt)
    raise RuntimeError("Failed " + name + " at " + str(start))


def verify(p, h):
    if not p.is_file() or p.stat().st_size != h["size"]:
        return False
    if h["sha256"]:
        with p.open("rb") as fp:
            return hashlib.file_digest(fp, "sha256").hexdigest() == h["sha256"]
    return (
        hashlib.sha1(f"blob {h['size']}\0".encode() + p.read_bytes()).hexdigest()
        == h["git"]
    )


paths = {}
parts = {}
for name, h in meta["files"].items():
    p = d / name
    if p.exists():
        if not verify(p, h):
            raise RuntimeError("Checksum mismatch: " + name)
        continue
    assert name.endswith("safetensors")
    f = next(
        (d / ".cache/huggingface/download").glob("*" + h["sha256"] + "*.incomplete")
    )
    start = f.stat().st_size
    paths[name] = f
    parts[name] = [
        (name, i, min(i + chunksize, h["size"]))
        for i in range(start, h["size"], chunksize)
    ]
    print("Resume", name, start, h["size"], flush=True)
with concurrent.futures.ThreadPoolExecutor(14) as pool:
    list(pool.map(fetch, [t for tasks in parts.values() for t in tasks]))
for name, partial in paths.items():
    with partial.open("ab") as fp:
        for p in parts[name]:
            assert fp.tell() == p[1]
            fp.write(fetch(p).read_bytes())
    if not verify(partial, meta["files"][name]):
        raise RuntimeError("Checksum mismatch: " + name)
    partial.replace(d / name)
    for p in parts[name]:
        (work / (p[0] + "-" + str(p[1]))).unlink()
    print("Verified", name, flush=True)
Path("models/atd.verified").write_text(meta["revision"])
print("Verified ATD snapshot")
