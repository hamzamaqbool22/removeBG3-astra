"""Create a clean portable archive without photos, secrets, caches or environments."""
from pathlib import Path
import hashlib
import shutil
import tempfile
import zipfile

lab = Path(__file__).resolve().parents[1]
repo = lab.parent
out = lab/'deployment'
out.mkdir(exist_ok=True)
archive = out/'vehicle-studio.zip'
with tempfile.TemporaryDirectory() as temp:
    package = Path(temp)
    for name in ('gps', 'flux_gps'):
        destination = package/'shadow-lab'/name
        destination.mkdir(parents=True)
        for source in (lab/name).iterdir():
            if name == 'flux_gps' and (source.suffix == '.sh' or source.name in ('build_package.py','START-HERE.txt')):
                continue
            if source.is_file() and source.suffix in ('.py','.txt','.md','.sh'):
                shutil.copy2(source, destination/source.name)
    (package/'vehicle_pipeline').mkdir()
    for name in ('__init__','segmentation','original_shadow','shadow_selection','contact_shadow','source_shadow'):
        shutil.copy2(repo/'vehicle_pipeline'/f'{name}.py', package/'vehicle_pipeline')
    for name in ('setup.sh','run.sh','compare.sh','api.sh','serve.sh','warm-run.sh','START-HERE.txt'):
        shutil.copy2(lab/'flux_gps'/name, package/name)
    shutil.copy2(lab/'deployment/setup.sh', package/'setup-gps.sh')
    # An empty directory entry is enough: never overwrite existing user photos.
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('images/', '')
        for path in sorted(package.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(package))
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.zip.sha256').write_text(f'{sha}  {archive.name}\n')
print(f'{archive} ({archive.stat().st_size/1024**2:.2f} MiB)\nSHA256 {sha}')
