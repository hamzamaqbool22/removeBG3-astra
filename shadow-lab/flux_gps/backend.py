"""Single-worker HTTP gateway to the local persistent car pipeline."""
from io import BytesIO
from pathlib import Path
import secrets
import os
import subprocess
import sys
import tempfile
import threading
from uuid import UUID, uuid4

from fastapi import Depends, Header, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from common import ROOT, read_json, write_json

app = FastAPI(title='Vehicle photo backend')
OUTPUT = ROOT/'outputs/api'
BUSY = threading.Lock()
MAX_BYTES = 25*1024*1024
FILES = {'flux':'001-car/flux.png','final':'001-car/final.png',
         'premium':'001-car/premium.png', 'ai_shadows':'001-car/ai-shadow.png',
         'background':'backgrounds/001-car.png'}


def authorize(authorization: str = Header(default='')):
    key = os.environ.get('VEHICLE_API_KEY')
    if key and not secrets.compare_digest(authorization.encode(), ('Bearer '+key).encode()):
        raise HTTPException(401, 'Invalid API key')


@app.get('/')
def root():
    return {'status': 'api is running'}


@app.get('/health')
def health():
    # The supervisor only starts this API after the model service responds.
    if not (ROOT/'.cache/resident/service.sock').is_socket():
        raise HTTPException(503, 'Model service unavailable')
    return {'ok': True}


def execute(data, premium, job, prompt, ai_shadows=False):
    with tempfile.TemporaryDirectory() as tmp:
        # Keep the original bytes, including EXIF orientation, until the runner reads them.
        (Path(tmp)/'car.png').write_bytes(data)
        command = [sys.executable, str(Path(__file__).with_name('run.py')),
                   '--persistent','--images',tmp,'--out',str(job)]
        if prompt:
            command.append('--prompt=' + prompt)
        if premium:
            command.append('--premium')
        if ai_shadows:
            command.append('--ai-shadows')
        with job.with_suffix('.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


@app.post('/v1/images', dependencies=[Depends(authorize)])
def process(image: UploadFile = File(...), premium: bool = Form(False, description='Also return Method A'),
            ai_shadows: bool = Form(False, description='Also return CarShadowNet v1'),
            prompt: str = Form('', max_length=4096, description='Optional background description')):
    prompt = prompt.strip()
    if '\x00' in prompt:
        raise HTTPException(422, 'Invalid background prompt')
    if not BUSY.acquire(blocking=False):
        raise HTTPException(429,'GPU busy. Retry after the current request.',headers={'Retry-After':'5'})
    try:
        data = image.file.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:
            raise HTTPException(413,'Maximum image size is 25 MiB')
        try:
            with Image.open(BytesIO(data)) as photo:
                if photo.format not in ('JPEG','PNG','WEBP') or min(photo.size)<64 or photo.width*photo.height>24000000:
                    raise ValueError()
                photo.load()
        except (ValueError,OSError,Image.DecompressionBombError,SyntaxError):
            raise HTTPException(422,'Use a valid JPEG, PNG or WebP between 64 pixels per side and 24 megapixels')
        job = OUTPUT/str(uuid4())
        OUTPUT.mkdir(parents=True,exist_ok=True)
        try:
            execute(data,premium,job,prompt,ai_shadows)
            summary = read_json(job/'summary.json')
            keys = ['flux','final'] + (['premium'] if premium else []) + (['ai_shadows'] if ai_shadows else [])
            if summary['status']!='complete' or not all((job/FILES[k]).is_file() for k in keys+['background']):
                raise ValueError('Incomplete output')
            prefix = '/v1/images/'+job.name+'/'
            result = dict(id=job.name, premium=premium, ai_shadows=ai_shadows, images={k:prefix+k for k in keys},
                          background=prefix+'background', pipeline_seconds=summary['wall_seconds'])
            write_json(job/'response.json',result)
            return result
        except (subprocess.CalledProcessError,OSError,ValueError,KeyError):
            raise HTTPException(500,f'Processing failed. Inspect outputs/api/{job.name}.log and the job summary.')
    finally:
        BUSY.release()


@app.get('/v1/images/{job_id}/{variant}', dependencies=[Depends(authorize)])
def download(job_id: UUID, variant: str):
    job = OUTPUT/str(job_id)
    # Keep previously returned URLs for older premium jobs working.
    files = {**FILES, 'own':'001-car/own.png'}
    if variant not in files or not (job/'response.json').is_file():
        raise HTTPException(404,'Image unavailable')
    path = job/files[variant]
    if not path.is_file():
        raise HTTPException(404,'Image unavailable')
    return FileResponse(path,media_type='image/png')
