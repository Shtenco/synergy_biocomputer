"""Decode archived NPZ bytes with integrity validation. No pickle or execution."""
import base64,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
out=R/'checkpoints';out.mkdir(exist_ok=True)
for row in json.loads((R/'checkpoint_bundle.json').read_text()):
    name=row['name'];assert Path(name).name==name and name.endswith('.npz')
    data=base64.b64decode(row['base64'],validate=True);assert hashlib.sha256(data).hexdigest()==row['sha256'];(out/name).write_bytes(data)
print('Restored checkpoint files')
