import hashlib
import json
import pathlib

from huggingface_hub import HfApi, snapshot_download

for name, rev in [
    ("thinker", "ef956067ef3ec89fc59d9391719b5472854d8a59"),
    ("atd", "86d58f08907d3c9f304eff936109f586516fb2d2"),
]:
    repo = "fishaudio/realtime1-mini-" + name
    model = HfApi().model_info(repo, revision=rev, files_metadata=True)
    assert rev == model.sha
    hashes = {
        f.rfilename: dict(
            size=f.size, sha256=f.lfs.sha256 if f.lfs else None, git=f.blob_id
        )
        for f in model.siblings
    }
    d = pathlib.Path("models") / name
    pathlib.Path("models/" + name + ".json").write_text(
        json.dumps(dict(repo=repo, revision=rev, files=hashes), indent=2)
    )
    for i in range(5):
        try:
            snapshot_download(repo, revision=rev, local_dir=d, max_workers=4)
            break
        except Exception as exc:
            print(type(exc), str(exc)[:120], flush=True)
            if i == 4:
                raise
    for f, h in hashes.items():
        p = d / f
        assert p.stat().st_size == h["size"], f
        if h["sha256"]:
            with p.open("rb") as fp:
                assert hashlib.file_digest(fp, "sha256").hexdigest() == h["sha256"], f
        else:
            assert (
                hashlib.sha1(
                    f"blob {h['size']}\0".encode() + p.read_bytes()
                ).hexdigest()
                == h["git"]
            ), f
        print("verified", f, flush=True)
    pathlib.Path("models/" + name + ".verified").write_text(rev)
