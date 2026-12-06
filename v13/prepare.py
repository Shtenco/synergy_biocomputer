"""Install the specific archived model dependencies into a new working directory."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
p=argparse.ArgumentParser()
p.add_argument('recovery',type=Path)
p.add_argument('speech',type=Path)
p.add_argument('out',type=Path)
a=p.parse_args()
def install(z,source,dest):
    data=z.read(source)
    if dest.exists():
        if dest.read_bytes()!=data:raise ValueError(f'Existing content differs: {dest}')
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(data)
with ZipFile(a.speech) as z:
    files={3:['language.py','bio100_v2.py','hh_language_model.npz','corpus.json'],4:['assembly.py','v3_language.py','word_1000_42_full.npz'],7:['predictive.py','export_models.py','models/v4_10000_42/state.json','models/v4_10000_42/neural.npz']}
    for version,names in files.items():
        for name in names:
            source=f'models/APEX_BIO_V{version}/{name}'
            install(z,source,a.out/source)
with ZipFile(a.recovery) as z:
    with ZipFile(BytesIO(z.read('archives/SYNERGY_APEX_BIO_V9_reproducible.zip'))) as q:
        files={3:['bio_scaled_core.py','bio100_v2.py'],8:['binding.py','bio_fast_core.py'],9:['bio_rewrite_core.py','checkpoint.py','overwrite.py']}
        for version,names in files.items():
            for name in names:
                source=f'APEX_BIO_V{version}/{name}'
                install(q,source,a.out/'physical'/source)
    for name in ['cortical_language.js','recovery/generate.cjs','recovery/restored/v12-width-50.v8.gz']:
        install(z,'repo/v12/'+name,a.out/'controls/v12'/name)
    for prefix in ['v10/relational_transfer','v11/active_transfer']:
        for ext in ['.js','_results.json']:
            install(z,'repo/'+prefix+ext,a.out/'controls'/(prefix+ext))
