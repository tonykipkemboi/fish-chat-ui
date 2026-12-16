"""Download Kokoro v1.0 CPU weights and voices, verified against the tested files."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


def verified(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest() == expected


if __name__ == "__main__":
    folder = Path("models/kokoro")
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        dest = folder / name
        if not verified(dest, digest):
            temp = folder / (name + ".part")
            with urlopen(BASE + name, timeout=180) as src, temp.open("wb") as dst:
                copyfileobj(src, dst)
            if not verified(temp, digest):
                raise ValueError("Checksum mismatch for " + name)
            temp.replace(dest)
        print("Verified", name)
