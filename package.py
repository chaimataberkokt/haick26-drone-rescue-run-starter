"""Package only trained neural actors and their V2 interface."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
import numpy as np

FILES=('agent.py','best_weights/model.bin','best_weights/config.json','helpers.py')

def build(weights,output):
    base=Path(__file__).resolve().parent/'baseline'
    with np.load(weights/'model.bin',allow_pickle=False) as z:
        shapes={k:list(z[k].shape) for k in z.files}
        if len(z.files)!=12 or not all(np.isfinite(z[k]).all() for k in z.files):
            raise ValueError("Expected two finite three-layer neural networks")
    if shapes!=json.loads((weights/'config.json').read_text())['shapes']:
        raise ValueError('Wrong model configuration')
    with ZipFile(output,'w') as archive:
        for name in FILES:
            src=weights/Path(name).name if '/' in name else base/name
            entry=ZipInfo(name)
            entry.external_attr=0o100644<<16
            archive.writestr(entry,src.read_bytes(),compress_type=ZIP_DEFLATED)
    with ZipFile(output) as archive:
        assert tuple(archive.namelist())==FILES and archive.testzip() is None
        print(output,archive.namelist())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,default=Path('baseline/best_weights'))
    p.add_argument('--output',type=Path,default=Path('submission.zip'))
    args=p.parse_args()
    build(args.weights,args.output)
