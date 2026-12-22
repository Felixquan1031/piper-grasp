"""Download pinned public model artifacts; never imports robot/camera code."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
REPOS={'grounding_dino':'IDEA-Research/grounding-dino-tiny','sam':'facebook/sam-vit-base'}


def fetch(url,target):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=90) as response,target.with_suffix(target.suffix+'.part').open('wb') as f:
                while chunk:=response.read(1024*1024):f.write(chunk)
            target.with_suffix(target.suffix+'.part').replace(target)
            return
        except Exception:
            if attempt==3:raise
            time.sleep(2)


def main():
    folder=ROOT/'assets/vision_models';folder.mkdir(exist_ok=True)
    previous=json.loads((folder/'manifest.json').read_text()) if (folder/'manifest.json').exists() else {'models':{}}
    manifest={'models':{},'format':'safetensors','sources':'public upstream Hugging Face repositories'}
    for name,repo in REPOS.items():
        revision=previous['models'].get(name,{}).get('revision','main')
        info=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+repo+'/revision/'+revision+'?blobs=true',timeout=40))
        commit=info['sha'];dest=folder/name;dest.mkdir(exist_ok=True);files={}
        for entry in info['siblings']:
            file=entry['rfilename']
            if '/' in file or not (file.endswith(('.json','.txt','.safetensors')) or file.lower() in ('readme.md','license')):continue
            target=dest/file;expected=entry.get('lfs',{}).get('sha256')
            valid=False
            if target.exists():
                data=target.read_bytes()
                valid=(hashlib.sha256(data).hexdigest()==expected) if expected else hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==entry.get('blobId')
            if not valid:
                print('Downloading',repo,file,flush=True)
                fetch(f'https://huggingface.co/{repo}/resolve/{commit}/{file}',target)
            data=target.read_bytes();digest=hashlib.sha256(data).hexdigest()
            if expected and digest!=expected:raise RuntimeError('Model checksum mismatch: '+file)
            if not expected and hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=entry.get('blobId'):
                raise RuntimeError('Model config checksum mismatch: '+file)
            files[file]=digest
        if not any(f.endswith('.safetensors') for f in files):raise RuntimeError('No safe model weights: '+repo)
        manifest['models'][name]={'repository':repo,'revision':commit,'sha256':files}
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Models ready:',folder,flush=True)


if __name__=='__main__':main()
