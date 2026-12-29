"""Build a local zip with minimal dependencies and a reproducibility check."""
from zipfile import ZipFile, ZIP_DEFLATED
from code34 import HERE, R, OUT, paths, digest, lock, json

assert lock()==json.loads((OUT/'inputs.json').read_text())
base=R.parent
sources=set(paths()+list(HERE.glob('*.py'))+list(HERE.glob('*.md')))
sources.update(OUT.glob('*.npz'))
sources.update(OUT.glob('*.json'))
# Only standalone historical distributions keep a copy of the article here.
report = base / 'RESEARCH-34.md'
if report.is_file(): sources.add(report)
archive=base/'Silin-34-lab.zip'
with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
    for p in sorted(sources):
        z.write(p,'Silin-34/'+str(p.relative_to(base)))
with ZipFile(archive) as z:
    assert z.testzip() is None
archive.with_suffix('.zip.sha256').write_text(f'{digest(archive)}  {archive.name}\n')
print(len(sources),'files',archive.stat().st_size,'bytes',digest(archive))
