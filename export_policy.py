"""Export model arrays without pickle or training-only value weights."""
from pathlib import Path
import json
import numpy as np

def export(model,folder):
    root=Path(folder)
    root.mkdir(parents=True,exist_ok=True)
    p={n:t.detach().cpu().numpy() for n,t in model.state_dict().items() if not n.startswith('critic')}
    if not all(np.isfinite(v).all() for v in p.values()):
        raise ValueError('Nonfinite model weights')
    with (root/'model.bin').open('wb') as f:
        np.savez(f,**p)
    meta={'architecture':'conv-gru-16','shapes':{k:list(v.shape) for k,v in p.items()}}
    (root/'config.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return p
