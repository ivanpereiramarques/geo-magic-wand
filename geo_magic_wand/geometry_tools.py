"""Pure numerical helpers for editing masks and inspecting raw raster values."""
import numpy as np
from scipy import ndimage as ndi
from .engine import CROSS

SCALES = {
    'Personalizado': None,
    '1:10.000': (5, .04, .02),
    '1:25.000': (12.5, .25, .125),
    '1:50.000': (25, 1, .5),
    '1:100.000': (50, 4, 2),
    '1:250.000': (125, 25, 12.5),
    '1:500.000': (250, 100, 50),
}

def cut_keep(mask, cut, seed):
    """Cut one connected component; keep the clicked side and other islands."""
    mask=np.asarray(mask,bool); cut=np.asarray(cut,bool)
    if mask.shape != cut.shape: raise ValueError('Máscara de corte incompatível.')
    r,c=seed
    if not (0<=r<mask.shape[0] and 0<=c<mask.shape[1]) or not mask[r,c] or cut[r,c]:
        raise ValueError('Clique dentro do lado que deseja manter, longe da linha de corte.')
    original,_=ndi.label(mask,structure=CROSS)
    body=original==original[r,c]
    parts,n=ndi.label(body & ~cut,structure=CROSS)
    if n<2: raise ValueError('A linha não dividiu esse corpo. Atravesse o polígono de um lado ao outro.')
    keep=parts==parts[r,c]
    # Give cut pixels to their nearest surviving side, avoiding a deliberate pixel gap.
    nearest=ndi.distance_transform_edt(parts==0,return_distances=False,return_indices=True)
    keep |= body & cut & (parts[tuple(nearest)]==parts[r,c])
    return (mask & ~body) | keep

def stats_rows(arrays,names,mask):
    rows=[]
    for a,name in zip(arrays,names):
        x=np.asarray(a)[mask & np.isfinite(a)]
        if not x.size: rows.append((name,0,None,None,None,None,None,None)); continue
        p10,med,p90=np.percentile(x,[10,50,90])
        rows.append((name,int(x.size),float(x.min()),float(p10),float(med),float(x.mean(dtype=np.float64)),float(p90),float(x.max())))
    return rows
