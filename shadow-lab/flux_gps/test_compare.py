import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import compare
from common import write_json,read_json

class ComparisonTests(unittest.TestCase):
    def test_missing_final_time_is_failure_even_with_zero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write_json(folder/'summary.json',{'status':'running'})
            for code in (0,1,-9):
                result=compare.outcome(folder,code,12.3)
                self.assertEqual(result['status'],'failed')
                self.assertEqual(result['process_wall_seconds'],12.3)
            self.assertIn('signal 9',result['error'])
            (folder/'summary.json').write_text('{')
            self.assertEqual(compare.outcome(folder,1)['status'],'failed')

    def test_resume_skips_success_and_preserves_incomplete_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';folder=root/'comparisons'
            source.mkdir();folder.mkdir()
            write_json(source/'manifest.json',{'cases':[{'folder':'001-car'}]})
            first='cuda-birefnet-general-birefnet-general'
            second='cuda-u2net-u2net'
            for name,model,status in [(first,'birefnet-general','complete'),(second,'u2net','running')]:
                dest=folder/name;dest.mkdir()
                write_json(dest/'manifest.json',dict(seg_device='cuda',original_seg_model=model,generated_seg_model=model,cases=[{'folder':'001-car'}]))
                report={'status':status}
                if status=='complete':report['wall_seconds']=20
                write_json(dest/'summary.json',report)
            write_json(folder/'comparison.json',dict(source_run=str(source),runs=[dict(configuration=first,exit_code=0,output=str(folder/first),status='complete')]))
            calls=[]
            def execute(command,**kwargs):
                dest=Path(command[command.index('--out')+1]);dest.mkdir()
                calls.append(dest.name)
                # Missing final timing again: wrapper must still run later configurations.
                write_json(dest/'summary.json',{'status':'running'} if len(calls)==1 else {'status':'complete','wall_seconds':9})
                return 1 if len(calls)==1 else 0
            argv=['compare.py','--reuse-run',str(source),'--resume',str(folder)]
            with patch.object(compare.sys,'argv',argv),patch.object(compare.subprocess,'call',side_effect=execute),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(),1)
            self.assertEqual(len(calls),3)
            self.assertEqual(calls[0],second+'-retry-01')
            self.assertEqual(read_json(folder/second/'summary.json')['status'],'running')
            records=read_json(folder/'comparison.json')['runs']
            self.assertEqual(len(records),4)
            self.assertEqual(sum(r['status']=='complete' for r in records),3)

if __name__=='__main__':unittest.main()
