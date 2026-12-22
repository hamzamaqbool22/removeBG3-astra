"""Run one model broker and one HTTP gateway in the repository checkout."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT/'shadow-lab/flux_gps'
sys.path.insert(0, str(APP))
from resident import request

def shutdown(*_):
    raise KeyboardInterrupt

def run():
    env = os.environ.copy()
    env.pop('VEHICLE_API_KEY', None)
    broker = subprocess.Popen([sys.executable, '-u', str(APP/'resident.py'),
        '--original-seg-model',env['ORIGINAL_MODEL'],'--generated-seg-model',env['GENERATED_MODEL']],
        cwd=ROOT,env=env)
    api = None
    try:
        deadline = time.monotonic()+600
        while time.monotonic()<deadline:
            if broker.poll() is not None:
                raise RuntimeError('Model service exited during startup')
            if (ROOT/'.cache/resident/service.sock').is_socket():
                try:
                    request({'command':'status'})
                    break
                except RuntimeError:
                    pass
            time.sleep(1)
        else:
            raise RuntimeError('Model service startup exceeded 10 minutes')
        port = env['VEHICLE_PORT']
        api = subprocess.Popen([sys.executable,'-m','uvicorn','backend:app','--app-dir',str(APP),
            '--host',env['VEHICLE_HOST'],'--port',port,'--workers','1'],cwd=ROOT)
        while api.poll() is None and broker.poll() is None:
            try:
                with urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as response:
                    if response.status==200:
                        print('VEHICLE API READY',flush=True)
                        break
            except OSError:
                time.sleep(1)
        while api.poll() is None and broker.poll() is None:
            time.sleep(1)
        raise RuntimeError('API or model service stopped')
    finally:
        for proc in (api,broker):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

if __name__=='__main__':
    signal.signal(signal.SIGTERM,shutdown)
    pid=ROOT/'.cache/vehicle-supervisor.pid'
    pid.write_text(str(os.getpid()))
    try:
        for attempt in range(4):
            try: run()
            except RuntimeError as error:
                print(error,flush=True)
                if attempt==3: raise
                time.sleep(10)
    except KeyboardInterrupt:
        pass
    finally:
        pid.unlink(missing_ok=True)
