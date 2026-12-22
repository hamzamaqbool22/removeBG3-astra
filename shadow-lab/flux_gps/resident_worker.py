"""Private JSON-lines worker protocol. Each worker uses its existing Python environment."""
import argparse
from contextlib import redirect_stdout
import gc
import json
from pathlib import Path
import os
import sys
import time
import traceback
from common import ROOT, CACHE, read_json, write_json


def main(role, config):
    # All library progress goes to stderr. stdout is reserved for protocol responses.
    sys.path.insert(0,str(ROOT))
    started=time.perf_counter()
    with redirect_stdout(sys.stderr):
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
        if role=='flux':
            from diffusers import Flux2KleinPipeline
            import flux_worker
            from flux_memory import CpuWeightStore, park_flux
            model=Flux2KleinPipeline.from_pretrained(str(CACHE),torch_dtype=torch.bfloat16,local_files_only=True)
            model.vae.enable_slicing(); model.vae.enable_tiling()
            store=CpuWeightStore(model) if config.get('flux_memory','cpu-master')=='cpu-master' else None
        else:
            sys.path.insert(0,str(ROOT/'shadow-lab/gps'))
            from infer import GPSRunner
            model=GPSRunner()
            model.move_to('cpu')
            model.load_seconds=0.0 # Loading belongs to service startup, not the first request.
    print(json.dumps({'ok':True,'startup_seconds':time.perf_counter()-started}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        tick=time.perf_counter()
        fatal=False
        try:
            with redirect_stdout(sys.stderr):
                command=request['command']
                if command=='stop': break
                if command=='park':
                    if role=='flux':
                        park_flux(model,store)
                    else: model.move_to('cpu')
                    data={}
                elif command=='flux' and role=='flux':
                    t=time.perf_counter();model.to('cuda');torch.cuda.synchronize()
                    transfer=time.perf_counter()-t
                    try:
                        flux_worker.main(Path(request['manifest']),pipe=model)
                    finally:
                        parking=park_flux(model,store)
                        offload=parking['total_seconds']
                    data={'to_gpu_seconds':transfer,'to_cpu_seconds':offload,'parking_breakdown':parking,
                          'retained_cpu_weight_gib':store.bytes/1024**3 if store else 0}
                elif command=='gps' and role=='gps':
                    t=time.perf_counter();model.move_to('cuda');transfer=time.perf_counter()-t
                    model.run(Path(request['input']),Path(request['output']),samples=request['samples'],
                              steps=request['steps'],seed=request['seed'],geometry_mode='zero')
                    # Remain on GPU between GPS images. Broker parks GPS before the next Flux edit.
                    data={'to_gpu_seconds':transfer}
                else: raise ValueError('Unsupported worker command')
                free,total=torch.cuda.mem_get_info()
                data.update(seconds=time.perf_counter()-tick,device_used_gib=(total-free)/1024**3)
            response={'ok':True,'data':data}
        except Exception:
            error=traceback.format_exc()
            fatal='CUDA' in error or 'out of memory' in error.lower()
            response={'ok':False,'error':error,'fatal':fatal}
        print(json.dumps(response),flush=True)
        if fatal: break


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=('flux','gps'));p.add_argument('config',type=Path)
    args=p.parse_args()
    try: main(args.role,read_json(args.config))
    except Exception:
        print(json.dumps({'ok':False,'error':traceback.format_exc(),'fatal':True}),flush=True)
        sys.exit(1)
