"""Pinned CarShadowNet v1 CPU inference, loaded only for requested AI shadows."""
import hashlib
import importlib.util
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from common import ROOT

# Apache-2.0 upstream release. Verify the exact source and checkpoint before loading.
REV = '0f20abf2f58f6dc8689e7ac62486b77fe8f28d53'
BASE = f'https://raw.githubusercontent.com/Remove-Background-ai/CarShadowNet/{REV}/'
FILES = {
    'LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'model.py': '5112a771f3e4c7bd0de39a0b007679664397919c83eb32db41cbb16ff8418127',
    'predict.py': 'f35485fb57b59a1ae94a2a0f9a911ba51b5d85acef80089a112fb2d324738609',
    'pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt':
        '7802dcd9025ac10d3de22de0da84cba9d1ef0f9ab470f4189420e97ef3ac4650',
}


def load_model(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        path = cache/Path(name).name
        if not path.exists():
            print('Downloading',name,flush=True)
            with urlopen(BASE+name,timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'Unexpected download for {name}')
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Invalid cache file {path}')
    def module(name):
        spec = importlib.util.spec_from_file_location(name, cache/(name+'.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    net = module('model')
    previous = sys.modules.get('model')
    sys.modules['model'] = net
    try:
        predict = module('predict')
    finally:
        if previous is None:
            del sys.modules['model']
        else:
            sys.modules['model'] = previous
    return net.ShadowUNet.from_checkpoint(cache/'shadowNet_v1.pt'), predict.predict_shadow


def load_predictor(threads):
    import torch
    torch.set_num_threads(threads)
    model, predict = load_model(ROOT/'.cache/carshadow'/REV)

    def shadow(alpha):
        opacity, _ = predict(model, alpha.astype(np.float32)/255, 'cpu')
        return opacity
    return shadow
