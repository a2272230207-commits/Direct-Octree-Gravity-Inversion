"""List-based views of the unchanged full NPZ corpus; no duplicated samples."""
from pathlib import Path
import csv,json,hashlib,sys,importlib.util
import numpy as np

DEFAULT_CONFIG=Path(__file__).resolve().parent.parent/'configs/dataset_views.json'

def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

class DatasetView:
    """Map-style NumPy dataset, usable with torch DataLoader without training here.

    All returned feature channels use the selected profile's TRAIN normalizer.
    Geometry/physics indices are shared on the dataset object, not copied into
    each batch. Density targets remain in physical units.
    """
    def __init__(self,profile=None,split='train',mode='gz',config_path=DEFAULT_CONFIG,full_test=False):
        path=Path(config_path).resolve();self.config=json.loads(path.read_text(encoding='utf-8'))
        self.profile=profile or self.config['default_profile'];self.split=split;self.mode=mode
        if mode not in ('gz','gz_thdr'):raise ValueError('Inputs are gz or gz_thdr; FFT is excluded.')
        self.root=(path.parent/self.config['source_data_root']).resolve()
        assert sha(self.root/'protocol/dataset_protocol.json')==self.config['source_protocol_sha256']
        view=self.config['profiles'][self.profile]
        if split not in view['split_manifests']:raise ValueError(f'{self.profile} does not expose split {split}.')
        manifest_path=(path.parent/view['split_manifests'][split]).resolve()
        if full_test:
            if split!='test':raise ValueError('full_test is only for final test evaluation.')
            manifest_path=(path.parent/self.config['original_full_test_manifest']).resolve()
        norm_path=(path.parent/view['normalization']).resolve()
        self.normalization=json.loads(norm_path.read_text(encoding='utf-8'))
        if self.profile!='full':
            train_path=(path.parent/view['split_manifests']['train']).resolve()
            assert self.normalization['training_manifest_sha256']==sha(train_path)
            assert self.normalization['validation_models_used']==self.normalization['test_models_used']==0
        master={r['sample_id']:r for r in readcsv(self.root/'tables/data_manifest.csv')}
        self.rows=[]
        for row in readcsv(manifest_path):
            actual=master[row['sample_id']]
            assert row['split']==actual['split']==split and row['group_id']==actual['group_id']
            merged=dict(row);merged.update(actual);self.rows.append(merged)
        assert len(self.rows)==(self.config['original_full_test_models'] if full_test else view['counts'][split])
        with np.load(self.root/'protocol/geometry.npz') as z:self.geometry={k:z[k] for k in z.files}
        self.units=self.config['units'];self._grams=None;self._supervision_fn=None

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        with np.load(self.root/row['path'],allow_pickle=False) as c:
            assert int(c['sample_id'])==int(row['sample_id'])
            norm=self.normalization['channels']
            fields=['noisy_gz_mGal'] if self.mode=='gz' else ['noisy_gz_mGal','thdr_mGal_per_m']
            names=['gz'] if self.mode=='gz' else ['gz','thdr']
            features=np.stack([(c[f]-norm[n]['mean'])/norm[n]['std'] for f,n in zip(fields,names)]).astype(np.float32)
            density=c['density_L6'];cube=np.empty((64,64,64),np.float32)
            cube[tuple(self.geometry['voxel_L6'].T)]=density
            return {'features':features,'density_L6':density,'density_dzyx':cube,
                'observed_gz_mGal':c['noisy_gz_mGal'],'sigma_mGal':float(c['sigma_mGal']),
                'sample_id':int(c['sample_id']),'group_id':row['group_id'],
                'geometry_id':self.config['source_protocol_sha256']}

    def supervision_at(self,index):
        """Reuse the original structural gain/local physics code, no new teacher."""
        if self._supervision_fn is None:
            source=self.root/'code/read_dataset.py'
            spec=importlib.util.spec_from_file_location('_frozen_gravity_reader',source)
            module=importlib.util.module_from_spec(spec)
            previous=sys.dont_write_bytecode;sys.dont_write_bytecode=True
            try:spec.loader.exec_module(module)
            finally:sys.dont_write_bytecode=previous
            self._supervision_fn=module.supervision_components
            with np.load(self.root/'protocol/local_physics_grams.npz') as z:self._grams={k:z[k] for k in z.files}
        example=self[index]
        return self._supervision_fn(example['density_L6'],example['sigma_mGal'],self.geometry,self._grams)
