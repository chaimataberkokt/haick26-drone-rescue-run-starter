"""Pack a V2 model with its adapter. Optionally export a training checkpoint."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse, json
import numpy as np

FILES = ('agent.py','best_weights/model.bin','best_weights/config.json','helpers.py')

def build(model, output):
    root=Path(__file__).resolve().parent / 'baseline'
    files={name:(root/name).read_bytes() for name in FILES if name!='best_weights/model.bin'}
    meta=json.loads(files[FILES[2]])
    data=np.load(model,allow_pickle=False) if model else np.fromfile(root/FILES[1],meta['dtype'])
    if data.shape!=(31,) or not np.isfinite(data).all() or meta['parameters']!=31:
        raise ValueError("V2 requires 31 finite parameters")
    files[FILES[1]]=data.astype('<f8').tobytes()
    with ZipFile(output,'w',ZIP_DEFLATED) as z:
        for name in FILES:
            z.writestr(name,files[name])
    print(output)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path,default=Path('submission.zip'))
    args=p.parse_args()
    build(args.checkpoint,args.output)
