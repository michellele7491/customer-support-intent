"""Download the pinned public source and verify every file before saving."""
import hashlib,json,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'data/raw'
source=json.loads((root/'source.json').read_text())
for name,info in source['files'].items():
    path=root/name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']:
        continue
    data=urllib.request.urlopen(info['url'],timeout=120).read()
    if hashlib.sha256(data).hexdigest()!=info['sha256']:
        raise ValueError(f'SHA256 mismatch: {name}')
    path.write_bytes(data)
print('Pinned source verified.')
