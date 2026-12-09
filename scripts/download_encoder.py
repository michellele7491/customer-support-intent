"""Download pinned public BERT weights; no dataset upload."""
import json,hashlib,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[1]
m=json.loads((root/'configs/pretrained_bert_tiny.json').read_text());dest=root/'artifacts/pretrained_bert_tiny';dest.mkdir(parents=True,exist_ok=True)
for name,h in m['files'].items():
 p=dest/name
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==h:continue
 b=urllib.request.urlopen(f'https://huggingface.co/{m["repo"]}/resolve/{m["revision"]}/{name}',timeout=120).read()
 if hashlib.sha256(b).hexdigest()!=h:raise ValueError('Checksum mismatch: '+name)
 p.write_bytes(b)
(dest/'source.json').write_text(json.dumps(m,indent=2))
print('Encoder snapshot verified.')
