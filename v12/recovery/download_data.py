"""Fetch the pinned public corpus files and check their full SHA-256 digests."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parent
dest = root / "data"
dest.mkdir(exist_ok=True)
for key, record in json.loads((root / "corpora.json").read_text()).items():
    target = dest / (key + ".conllu")
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == record["sha256"]:
        continue
    with urlopen(record["url"], timeout=90) as response, NamedTemporaryFile(dir=dest, delete=False) as tmp:
        tmp.write(response.read())
    staged = Path(tmp.name)
    if hashlib.sha256(staged.read_bytes()).hexdigest() != record["sha256"]:
        staged.unlink()
        raise ValueError(f"Checksum mismatch for {key}")
    staged.replace(target)
