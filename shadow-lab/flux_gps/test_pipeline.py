"""CPU tests for preservation, coordinate mapping, cleanup and orchestration."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image
import common
import flux_worker
import run as pipeline


class PipelineTests(unittest.TestCase):
    def test_klein_4b_handles_both_edits(self):
        torch, diffusers = Mock(), Mock()
        torch.cuda.get_device_name.return_value = 'test GPU'
        torch.cuda.max_memory_allocated.return_value = 0
        torch.inference_mode = contextlib.nullcontext
        torch.Generator.return_value.manual_seed.side_effect = lambda seed: seed
        load = diffusers.Flux2KleinPipeline.from_pretrained
        scene = Image.new('RGB', (96, 64), 'gray')
        load.return_value.side_effect = [SimpleNamespace(images=[scene]),
                                        SimpleNamespace(images=[Image.new('RGB', scene.size)])]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=torch, diffusers=diffusers):
            root = Path(tmp)
            item = root/'001-car'
            item.mkdir()
            image, coords = common.reference_image(Image.new('RGB', (90, 64)), 768)
            image.save(item/'02-flux-reference.png')
            common.write_json(item/'coordinates.json', coords)
            common.write_json(root/'manifest.json', dict(scene='a showroom', flux_offload=False,
                              cases=[dict(name='car.png', folder=item.name, seed=42)]))
            flux_worker.main(root/'manifest.json')
            self.assertEqual(common.read_json(root/'flux-startup.json')['model'], 'black-forest-labs/FLUX.2-klein-4B')
            self.assertEqual(common.read_json(item/'flux-report.json')['status'], 'ok')
        load.assert_called_once()
        first, second = [c.kwargs for c in load.return_value.call_args_list]
        self.assertIs(second['image'], scene)
        self.assertEqual((first['prompt'], second['prompt']), common.flux_prompts('a showroom'))
        self.assertEqual((first['generator'], second['generator']), (42, 43))
        self.assertEqual((first['num_inference_steps'], second['num_inference_steps']), (4, 4))

    def test_original_pixels_and_soft_edges(self):
        original = Image.fromarray(np.full((80,100,3), [51,123,201], np.uint8))
        bg = Image.fromarray(np.full((80,100,3), [210,180,90], np.uint8))
        a = np.zeros((80,100), np.uint8)
        a[20:60,30:70] = 255
        a[20:60,29] = 128
        alpha = Image.fromarray(a)
        final = common.composite(original, alpha, bg)
        self.assertEqual(common.assert_car_unchanged(original, final, alpha), 0)
        np.testing.assert_array_equal(np.asarray(final)[a==0], np.asarray(bg)[a==0])
        self.assertFalse(np.array_equal(np.asarray(final)[30,29], np.asarray(original)[30,29]))
        damaged = np.asarray(final).copy()
        damaged[30,40,0] += 1
        with self.assertRaisesRegex(ValueError, 'changed'):
            common.assert_car_unchanged(original, Image.fromarray(damaged), alpha)

    def test_reference_restores_canvas_and_rejects_wrong_output_size(self):
        for size in ((1450,1080),(701,1451),(65,65)):
            original = Image.new('RGB',size,(50,100,150))
            reference, coords = common.reference_image(original,768)
            self.assertEqual(reference.width%32,0)
            self.assertEqual(reference.height%32,0)
            restored = common.restore(reference, coords)
            self.assertEqual(restored.size,size)
            self.assertEqual(restored.getpixel((0,0)),(50,100,150))
            with self.assertRaises(ValueError):
                common.restore(Image.new('RGB',(32,32)),coords)

    def test_removal_covers_both_silhouettes_and_preserves_distant_background(self):
        a = np.zeros((240,320),np.uint8)
        b = a.copy()
        a[80:150,100:170] = 255
        b[70:160,150:220] = 255
        mask = common.removal_mask(Image.fromarray(a), Image.fromarray(b))
        values = np.asarray(mask)
        self.assertTrue(np.all(values[(a>0)|(b>0)]==255))
        self.assertEqual(values[0,0],0)
        cleaned = Image.composite(Image.new('RGB',(320,240),'white'),Image.new('RGB',(320,240),'black'),mask)
        self.assertEqual(cleaned.getpixel((0,0)),(0,0,0))
        self.assertEqual(cleaned.getpixel((180,100)),(255,255,255))

    def test_end_to_end_cpu_orchestration_with_mock_models(self):
        # Real image IO/compositing/validation; only GPU and segmentation inference mocked.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'images').mkdir()
            original = Image.new('RGB',(160,128),(30,80,120))
            original.save(root/'images/car.png')
            (root/'.venv-flux/bin').mkdir(parents=True)
            (root/'.venv-flux/bin/python').touch()
            cache = root/'.cache/flux-klein-4b'
            cache.mkdir(parents=True)
            (cache/'ready.json').touch()
            def workers(path, python):
                for case in common.read_json(path)['cases']:
                    item = path.parent/case['folder']
                    a = np.zeros((128,160),np.uint8)
                    a[40:95,50:110]=255
                    Image.fromarray(a).save(item/'01-original-mask.png')
                    Image.fromarray(a).save(item/'03-generated-vehicle-mask.png')
                    Image.new('RGB',(160,128),(110,110,110)).save(item/'03-scene.png')
                    Image.new('RGB',(160,128),(120,120,120)).save(item/'04-removal-candidate.png')
                    common.write_json(item/'flux-prompts.json',{})
                    for name in ('original-segmentation','scene-segmentation','flux-report'):
                        common.write_json(item/(name+'.json'),{'status':'ok'})
            argv=['run.py','--images',str(root/'images'),'--out',str(root/'result'),'--keep-stages']
            with patch.object(pipeline,'ROOT',root), patch.object(pipeline,'CACHE',cache), \
                 patch.object(pipeline,'run_workers',side_effect=workers), \
                 patch.object(sys,'argv',argv), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.main(),0)
            self.assertEqual(common.read_json(root/'result/manifest.json')['scene'],common.DEFAULT_SCENE)
            self.assertIn('continuous empty pavement',common.flux_prompts(common.DEFAULT_SCENE)[1])
            self.assertFalse((root/'result/001-car/gps-input').exists())
            final=root/'result/001-car/08-final.png'
            self.assertTrue(final.exists())
            self.assertEqual(Image.open(final).getpixel((75,60)),(30,80,120))
            self.assertTrue((final.parent/'09-stage-comparison.jpg').exists())
            report=common.read_json(root/'result/summary.json')
            self.assertEqual(report['cases'][0]['max_original_opaque_pixel_change'],0)
            self.assertEqual(report['status'],'complete')
            # Reuse mode does not require original upload files or a Flux environment.
            (root/'images').rename(root/'archived-images')
            (root/'.venv-flux/bin/python').unlink()
            reuse_argv=['run.py','--reuse-run',str(root/'result'),'--out',str(root/'reused'),
                        '--generated-seg-model','u2netp','--shadow-method','direct','--seed','999','--keep-stages']
            with patch.object(pipeline,'ROOT',root), patch.object(pipeline,'CACHE',cache), \
                 patch.object(pipeline,'run_workers',side_effect=workers), \
                 patch.object(sys,'argv',reuse_argv), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.main(),0)
            self.assertEqual(common.read_json(root/'reused/manifest.json')['seed'],42)
            reused=common.read_json(root/'reused/manifest.json')
            self.assertEqual(reused['generated_seg_model'],'u2netp')
            self.assertEqual(reused['seg_device'],'cuda')
            self.assertIn('saved Flux comparison',(root/'reused/timings.txt').read_text())
            self.assertEqual((root/'result/001-car/00-original.png').read_bytes(),
                             (root/'reused/001-car/00-original.png').read_bytes())


    def test_sequential_workers_reuse_matching_model(self):
        class Child:
            returncode=0
            def wait(self,timeout=None): return self.returncode
            def poll(self): return self.returncode
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'manifest.json'
            common.write_json(path,dict(original_seg_model='birefnet-general',generated_seg_model='birefnet-general'))
            with patch.object(pipeline.subprocess,'Popen',return_value=Child()) as launch:
                pipeline.run_workers(path,'flux-python')
                self.assertEqual(launch.call_count,2)
                self.assertIn('flux_worker.py',launch.call_args_list[0].args[0][2])
                self.assertEqual(launch.call_args_list[1].args[0][-2:],['--role','both'])
            common.write_json(path,dict(original_seg_model='birefnet-general',generated_seg_model='u2netp',reuse_run='saved'))
            with patch.object(pipeline.subprocess,'Popen',return_value=Child()) as launch:
                pipeline.run_workers(path,'flux-python')
                self.assertEqual(launch.call_count,2)
                self.assertEqual([c.args[0][-1] for c in launch.call_args_list],['original','generated'])

    def test_failed_worker_prevents_next_gpu_owner(self):
        child=SimpleNamespace(returncode=1,wait=lambda:1,poll=lambda:1)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'manifest.json'
            common.write_json(path,dict(original_seg_model='u2net',generated_seg_model='u2netp'))
            with patch.object(pipeline.subprocess,'Popen',return_value=child) as launch:
                with self.assertRaisesRegex(RuntimeError,'exited 1'):
                    pipeline.run_workers(path,'flux-python')
                self.assertEqual(launch.call_count,1)

    def test_segmentation_worker_records_models_and_reuses_session(self):
        import segment_worker
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            item=root/'001-car'; item.mkdir()
            for name in ('00-original.png','03-scene.png'):
                Image.new('RGB',(100,80),(100,120,150)).save(item/name)
            common.write_json(root/'manifest.json',dict(seg_device='cpu',cpu_threads=2,
                original_seg_model='u2netp',generated_seg_model='u2netp',cases=[dict(folder='001-car',name='car')]))
            alpha=np.zeros((80,100),np.uint8); alpha[20:60,30:70]=255
            session=SimpleNamespace(providers=['CPUExecutionProvider'],last_info={'inference_passes':1},predict=lambda image:alpha)
            with patch.object(segment_worker,'Segmenter',return_value=session) as factory:
                segment_worker.main(root/'manifest.json','both')
                factory.assert_called_once_with(model='u2netp',threads=2)
            for name in ('original-segmentation.json','scene-segmentation.json'):
                report=common.read_json(item/name)
                self.assertEqual(report['model'],'u2netp')
                self.assertEqual(report['status'],'ok')
                self.assertGreaterEqual(report['prediction_seconds'],0)
            manifest=common.read_json(root/'manifest.json');manifest['seg_device']='cuda'
            common.write_json(root/'manifest.json',manifest)
            fake_torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True))
            with patch.dict(sys.modules,{'torch':fake_torch}),patch.object(segment_worker,'Segmenter',return_value=session):
                with self.assertRaisesRegex(RuntimeError,'fell back'):
                    segment_worker.main(root/'manifest.json','both')

    def test_delivery_cleanup_keeps_exact_images_and_moves_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);item=root/'001-car';item.mkdir()
            (item/'07-gps').mkdir()
            Image.new('RGB',(20,20),'blue').save(item/'08-final.png')
            Image.new('RGB',(20,20),'red').save(item/'03-scene.png')
            Image.new('RGB',(20,20),'green').save(item/'07-gps/raw-42.png')
            (item/'07-gps/report.json').write_text('{}')
            original=root/'uploaded.png';Image.new('RGB',(20,20)).save(original)
            expected_final=(item/'08-final.png').read_bytes()
            expected_flux=(item/'03-scene.png').read_bytes()
            pipeline.keep_deliverables(item)
            self.assertEqual(sorted(p.name for p in item.iterdir()),['final.png','flux.png'])
            self.assertEqual((item/'final.png').read_bytes(),expected_final)
            self.assertEqual((item/'flux.png').read_bytes(),expected_flux)
            self.assertTrue((root/'diagnostics/001-car/07-gps/report.json').exists())
            self.assertTrue(original.exists())
            self.assertFalse((item/'07-gps').exists())

    def test_failed_segmentation_never_composes(self):
        with tempfile.TemporaryDirectory() as temp:
            item=Path(temp)
            common.write_json(item/'original-segmentation.json',{'status':'failed','error':'empty mask'})
            with self.assertRaisesRegex(RuntimeError,'empty mask'):
                pipeline.prepare_composite(item,.5)


if __name__=='__main__':
    unittest.main()
