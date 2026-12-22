"""Persistent orchestration tests: no GPU or model download required."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import resident
from resident_client import RemoteGPSRunner
from common import write_json

class ResidentTests(unittest.TestCase):
    def test_adapter_keeps_quality_parameters_and_requires_zero(self):
        with patch('resident_client.request',return_value={}) as send:
            RemoteGPSRunner().run(Path('/in'),Path('/out'),steps=50,seed=42)
            self.assertEqual(send.call_args.args[0],dict(command='gps',input='/in',output='/out',samples=1,steps=50,seed=42))
            with self.assertRaises(ValueError):RemoteGPSRunner().run('/in','/out',geometry_mode='learned')
            self.assertEqual(send.call_count,1)

    def test_mismatched_configuration_rejected(self):
        config=dict(seg_device='cuda',original_seg_model='birefnet-general',generated_seg_model='u2netp',cpu_threads=4)
        resident.validate(dict(config,flux_offload=False),config)
        with self.assertRaises(ValueError):resident.validate(dict(config,seg_device='cpu'),config)
        with self.assertRaises(ValueError):resident.validate(dict(config,flux_offload=True),config)

    def test_segmentation_process_is_waited_before_next_stage(self):
        events=[]
        class Child:
            returncode=None
            def wait(self,timeout=None):
                events.append('exited');self.returncode=0;return 0
            def poll(self):return self.returncode
        with tempfile.TemporaryDirectory() as tmp:
            def launch(*args,**kwargs):events.append('started');return Child()
            with patch.object(resident.subprocess,'Popen',side_effect=launch):
                result=resident.isolated_segmentation(Path(tmp)/'manifest.json',dict(original_seg_model='birefnet-general',generated_seg_model='u2netp'))
            self.assertEqual(events,['started','exited','started','exited'])
            self.assertEqual(result['session_policy'],'isolated_process_exit')

    def test_repeated_requests_reuse_workers_and_park_before_flux(self):
        calls=[];created=[];replies=[]
        class Worker:
            def __init__(self,role,python,directory):
                self.role=role;self.startup={'ok':True,'startup_seconds':1};self.process=SimpleNamespace(poll=lambda:None)
                created.append(self)
            def call(self,command,**kwargs):
                calls.append((self.role,command))
                if command=='gps':Path(kwargs['output']).mkdir()
                return {'seconds':.1}
            def close(self):calls.append((self.role,'close'))
        class Connection:
            def __init__(self,payload):self.payload=payload
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def recv(self):return self.payload
            def send(self,data):replies.append(data)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'run';folder.mkdir()
            config=dict(seg_device='cuda',original_seg_model='birefnet-general',generated_seg_model='birefnet-general',cpu_threads=4)
            path=folder/'manifest.json';write_json(path,dict(config,flux_offload=False))
            jobs=iter([dict(command='status'),dict(command='prepare',manifest=str(path)),
                       dict(command='gps',input='/in',output=str(folder/'gps'),samples=1,steps=50,seed=42),
                       dict(command='prepare',manifest=str(path)),dict(command='stop')])
            class Listener:
                def __init__(self,address,**kwargs):Path(address).touch()
                def accept(self):return Connection(next(jobs))
                def close(self):pass
            with patch.object(resident,'Worker',Worker),patch.object(resident,'Listener',Listener), \
                 patch.object(resident,'isolated_segmentation',side_effect=lambda *args: calls.append(('isolated','segment')) or {'seconds':.1}):
                resident.serve(config,root/'service')
            self.assertEqual(len(created),2)
            self.assertTrue(all(r['ok'] for r in replies))
            self.assertEqual(calls,[('gps','park'),('flux','flux'),('isolated','segment'),('gps','gps'),
                                    ('gps','park'),('flux','flux'),('isolated','segment'),('flux','close'),('gps','close')])
            self.assertFalse((root/'service/service.sock').exists())

if __name__=='__main__':unittest.main()
