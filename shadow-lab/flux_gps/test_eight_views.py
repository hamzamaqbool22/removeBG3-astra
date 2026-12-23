"""Check the exact Vast benchmark path without downloading models."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
import numpy as np
from PIL import Image
import common
import run


class EightViewTest(unittest.TestCase):
    def test_premium_batch(self):
        def mock_workers(path, python):
            manifest = common.read_json(path)
            self.assertEqual(manifest['original_seg_model'], 'birefnet-general')
            self.assertEqual(manifest['generated_seg_model'], 'u2net')
            self.assertEqual(manifest['scene'], 'glass showroom with a marble floor')
            edit, removal = common.flux_prompts(manifest['scene'])
            self.assertIn(manifest['scene'], edit)
            self.assertNotIn('pavement', removal)
            self.assertEqual(manifest['shadow_method'], 'own')
            self.assertTrue(manifest['ai_shadows'] and manifest['premium'])
            self.assertEqual(len(manifest['cases']),8)
            for case in manifest['cases']:
                item = path.parent/case['folder']
                mask = np.zeros((240,320),np.uint8)
                mask[60:165,60:260] = 255
                mask[160:182,80:110] = 255
                mask[160:182,210:240] = 255
                mask[182,90] = 1
                for name in ('01-original-mask','03-generated-vehicle-mask'):
                    Image.fromarray(mask).save(item/(name+'.png'))
                for name in ('original-segmentation','scene-segmentation'):
                    common.write_json(item/(name+'.json'),dict(status='ok',seconds=.25))
                common.write_json(item/'flux-report.json',dict(status='ok',scene_seconds=1,removal_seconds=2))
                scene = np.full((240,320,3),180,np.uint8)
                Image.fromarray(scene).save(item/'04-removal-candidate.png')
                scene[165:197,60:260]=50
                Image.fromarray(scene).save(item/'03-scene.png')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root/'images'
            images.mkdir()
            names = 'back front frontLeft frontRight left rearLeft rearRight right'.split()
            for name in names+['another']:
                Image.new('RGB',(320,240),(30,80,120)).save(images/(name+'.png'))
            (root/'.venv-flux/bin').mkdir(parents=True)
            (root/'.venv-flux/bin/python').touch()
            (root/'ready.json').touch()
            out = root/'batch'
            args = ['run.py','--prompt',' glass showroom with a marble floor ','--eight-views','--premium','--ai-shadows','--out',str(out)]
            predictor = Mock(side_effect=lambda a: np.full(a.shape,.4,np.float32))
            log = io.StringIO()
            with patch.object(run,'ROOT',root), patch.object(run,'CACHE',root), \
                 patch.object(run,'run_workers',side_effect=mock_workers), \
                 patch('carshadow.load_predictor',return_value=predictor) as load, \
                 patch.object(sys,'argv',args), contextlib.redirect_stdout(log):
                self.assertEqual(run.main(),0)
            with Image.open(out/'comparison.jpg') as preview:
                self.assertEqual(preview.size,(2000,2592))
            load.assert_called_once_with(4)
            self.assertEqual(predictor.call_count,8)
            self.assertIn('16 FLUX calls', log.getvalue())
            with (out/'timings.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['image'] for r in rows],[name+'.png' for name in names])
            for i,row in enumerate(rows,1):
                self.assertEqual(row['changed_pixels'],'0')
                for column in ('shadow_seconds','premium_seconds','ai_shadows_seconds','save_seconds','flux_scene_seconds'):
                    self.assertGreater(float(row[column]),0)
                item = out/f'{i:03d}-{names[i-1]}'
                self.assertEqual({p.name for p in item.iterdir()},{'final.png','flux.png','premium.png','ai-shadow.png'})
                for name in ('final.png','premium.png','ai-shadow.png'):
                    with Image.open(item/name) as im:
                        self.assertEqual(im.getpixel((90,182)), (30,80,120))
