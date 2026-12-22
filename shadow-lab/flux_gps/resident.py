"""Local-only persistent model service; no TCP port and no external dependencies."""
import argparse
import fcntl
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import traceback
from common import ROOT, read_json, write_json

DIRECTORY=ROOT/'.cache/resident'


def request(payload, directory=DIRECTORY):
    directory=Path(directory)
    try:
        with Client(str(directory/'service.sock'),family='AF_UNIX',authkey=(directory/'auth.key').read_bytes()) as connection:
            connection.send(payload)
            result=connection.recv()
    except (OSError,EOFError) as error:
        raise RuntimeError('Persistent service is unavailable. Start bash serve.sh and inspect its terminal/logs.') from error
    if not result['ok']: raise RuntimeError(result.get('error','Persistent worker failed'))
    return result['data']


class Worker:
    def __init__(self, role, python, directory):
        self.log=(directory/(role+'.log')).open('w')
        self.process=subprocess.Popen([str(python),'-u',str(Path(__file__).with_name('resident_worker.py')),
                                       role,str(directory/'config.json')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                       stderr=self.log,text=True,bufsize=1,start_new_session=True,cwd=ROOT)
        try:
            self.startup=self.receive()
        except BaseException:
            self.close()
            raise
    def receive(self):
        line=self.process.stdout.readline()
        if not line: raise RuntimeError(f'Worker exited {self.process.poll()}; inspect {self.log.name}')
        result=json.loads(line)
        if not result.get('ok'): raise RuntimeError(result.get('error','Worker failed'))
        return result
    def call(self,command,**kwargs):
        self.process.stdin.write(json.dumps(dict(command=command,**kwargs))+'\n');self.process.stdin.flush()
        return self.receive().get('data',{})
    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
        try: self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid,signal.SIGKILL);self.process.wait()
        self.log.close()


def validate(manifest,config):
    for key in ('seg_device','original_seg_model','generated_seg_model','cpu_threads'):
        if manifest[key]!=config[key]:
            raise ValueError(f'{key} must match service setting {config[key]!r}; restart serve.sh with that setting')
    if manifest.get('flux_offload'): raise ValueError('Persistent mode manages model transfers; omit --flux-offload')


def isolated_segmentation(path, config):
    """Process exit, not empty_cache(), releases ONNX Runtime GPU allocations."""
    started=time.perf_counter()
    roles=['both'] if config['original_seg_model']==config['generated_seg_model'] else ['original','generated']
    for role in roles:
        log_path=path.parent/f'resident-segmentation-{role}.log'
        with log_path.open('w') as log:
            child=subprocess.Popen([str(ROOT/'.venv-gps/bin/python'),'-u',
                str(Path(__file__).with_name('segment_worker.py')),str(path),'--role',role],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
            try:
                code=child.wait()
                if code:
                    tail='\n'.join(log_path.read_text(errors='replace').splitlines()[-30:])
                    raise RuntimeError(f'Segmentation exited {code}; {log_path}\n{tail}')
            finally:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait()
    return {'seconds':time.perf_counter()-started,'session_policy':'isolated_process_exit',
            'note':'Includes segmentation model loading; all ORT GPU allocations released before return.'}


def serve(config,directory=DIRECTORY):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);directory.chmod(0o700)
    workers={};listener=None
    lock=(directory/'service.lock').open('w')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close();raise RuntimeError('A persistent service is already running')
    try:
        socket=directory/'service.sock'
        socket.unlink(missing_ok=True)
        key=secrets.token_bytes(32);(directory/'auth.key').write_bytes(key);(directory/'auth.key').chmod(0o600)
        write_json(directory/'config.json',config)
        started=time.perf_counter()
        for role,python in [('flux',ROOT/'.venv-flux/bin/python'),('gps',ROOT/'.venv-gps/bin/python')]:
            print('Loading persistent',role,'worker; log:',directory/(role+'.log'),flush=True)
            workers[role]=Worker(role,python,directory)
        startup={'seconds':time.perf_counter()-started,'workers':{k:w.startup for k,w in workers.items()},'config':config}
        write_json(directory/'startup.json',startup)
        listener=Listener(str(socket),family='AF_UNIX',authkey=key);socket.chmod(0o600)
        print('READY. Leave this terminal open. In another terminal run: bash warm-run.sh --limit 1',flush=True)
        while True:
            with listener.accept() as connection:
                payload=connection.recv();command=payload['command'];tick=time.perf_counter()
                try:
                    if command=='status': data=startup
                    elif command=='prepare':
                        path=Path(payload['manifest']).resolve();manifest=read_json(path);validate(manifest,config)
                        metrics={'park_gps':workers['gps'].call('park')}
                        if not manifest.get('reuse_run'):
                            metrics['flux']=workers['flux'].call('flux',manifest=str(path))
                        metrics['segmentation']=isolated_segmentation(path,config)
                        metrics['seconds']=time.perf_counter()-tick
                        write_json(path.parent/'resident-prepare.json',metrics)
                        write_json(path.parent/'resident-service-startup.json',startup)
                        data=metrics
                    elif command=='gps':
                        data=workers['gps'].call('gps',**{k:payload[k] for k in ('input','output','samples','steps','seed')})
                        write_json(Path(payload['output'])/'resident-timing.json',data)
                    elif command=='stop':
                        connection.send({'ok':True,'data':{}});break
                    else: raise ValueError('Unsupported service command')
                    connection.send({'ok':True,'data':data})
                except Exception:
                    error=traceback.format_exc()
                    connection.send({'ok':False,'error':error})
                    # Do not continue after a broken worker or CUDA failure.
                    if any(w.process.poll() is not None for w in workers.values()) or 'CUDA' in error or 'out of memory' in error.lower():
                        print(error,file=sys.stderr);break
    finally:
        for worker in workers.values(): worker.close()
        if listener:listener.close()
        (directory/'service.sock').unlink(missing_ok=True)
        lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--original-seg-model',choices=('birefnet-general','u2net','u2netp'),default='birefnet-general')
    p.add_argument('--generated-seg-model',choices=('birefnet-general','u2net','u2netp'),default='birefnet-general')
    p.add_argument('--seg-device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--flux-memory',choices=('cpu-master','copy-back'),default='cpu-master')
    p.add_argument('--stop',action='store_true');p.add_argument('--status',action='store_true')
    args=p.parse_args()
    if args.stop or args.status: print(request({'command':'stop' if args.stop else 'status'}))
    else:
        def stop_signal(signum, frame): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop_signal)
        try:
            serve({k:getattr(args,k) for k in ('original_seg_model','generated_seg_model','seg_device','cpu_threads','flux_memory')})
        except KeyboardInterrupt:
            print('Persistent workers stopped.')
