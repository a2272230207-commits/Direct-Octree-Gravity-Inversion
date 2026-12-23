"""Minimal training interface; physical observations stay in their original units."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent.parent

def load_case(row,mode='gz',root=ROOT):
    if mode not in ('gz','gz_thdr'):raise ValueError('Supported inputs: gz or gz_thdr')
    norm=json.loads((root/'protocol/normalization_train_only.json').read_text(encoding='utf-8'))
    with np.load(root/row['path'],allow_pickle=False) as c:
        fields=['noisy_gz_mGal'] if mode=='gz' else ['noisy_gz_mGal','thdr_mGal_per_m']
        names=['gz'] if mode=='gz' else ['gz','thdr']
        features=np.stack([(c[field]-norm['channels'][name]['mean'])/norm['channels'][name]['std']
                           for field,name in zip(fields,names)]).astype(np.float32)
        return {'features':features,'density_L6':c['density_L6'],
            'observed_gz_mGal':c['noisy_gz_mGal'],'sigma_mGal':float(c['sigma_mGal']),
            'sample_id':int(c['sample_id'])}

def supervision_components(density_L6,sigma_mGal,geometry,grams):
    """Separate ideal representation gain and local response, no joint teacher.

    g_repr is additive full-domain MSE decrease. R_rms and R_l2 are noise-scaled
    local response measures; neither proves global unique identifiability.
    """
    levels={6:np.asarray(density_L6,np.float64)};result={}
    for level in (5,4,3):
        child=geometry[f'children_L{level}']
        levels[level]=levels[level+1][child].mean(1)
        delta=levels[level+1][child]-levels[level][:,None]
        gain=np.sum(delta**2,axis=1)/len(levels[level+1])
        power=np.einsum('pi,pij,pj->p',delta,grams[f'H_L{level}'],delta)
        assert power.min()>-1e-12
        rms=np.sqrt(np.maximum(power,0))/sigma_mGal
        result[level]={'g_repr':gain,'R_local_rms':rms,'R_local_l2':50*rms}
    return result
