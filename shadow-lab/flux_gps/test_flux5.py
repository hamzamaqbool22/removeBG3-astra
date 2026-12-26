"""Exercise both CLI model paths without downloading weights or requiring CUDA."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image
import common
import flux5
import flux_worker
import run


class FluxChoiceTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.out = root/'result'
        (root/'images').mkdir()
        (root/'.venv-flux/bin').mkdir(parents=True)
        (root/'.venv-flux/bin/python').touch()
        (root/'ready.json').touch()
        home = root/'.cache/flux5'
        home.mkdir(parents=True)
        stack.enter_context(patch.multiple(run, ROOT=root, CACHE=root))
        stack.enter_context(patch.multiple(flux5, HOME=home, PYTHON=home/'venv/bin/python',
                                           WEIGHTS=home/'weights'))
        self.source = np.full((205, 321, 3), (21, 45, 71), np.uint8)
        self.mask = np.zeros(self.source.shape[:2], np.uint8)
        self.mask[40:142, 50:270] = 255
        self.mask[137:168, 66:93] = 255
        self.mask[137:168, 215:242] = 255
        self.mask[168, 80] = 1
        for name in ('first', 'second'):
            Image.fromarray(self.source).save(root/'images'/(name+'.png'))
        self.log = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.errors = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def cli(self, *args):
        with patch.object(sys, 'argv', ['run.py', '--out', str(self.out), *args]):
            return run.main()

    def test_not_installed_never_falls_back_to_4b(self):
        with self.assertRaises(SystemExit):
            self.cli('--Flux5')
        self.assertIn(flux5.SETUP, self.errors.getvalue())
        self.assertFalse(self.out.exists())

    def test_reuse_does_not_silently_ignore_model(self):
        with self.assertRaises(SystemExit):
            self.cli('--flux5', '--reuse-run', 'earlier-run')
        self.assertIn('fresh run', self.errors.getvalue())

    def test_ready_needs_pinned_weights_and_runtime(self):
        flux5.PYTHON.parent.mkdir(parents=True)
        flux5.PYTHON.touch()
        common.write_json(flux5.HOME/'ready.json', flux5.INSTALL)
        for name in ('vae', 'text_encoder', 'transformer'):
            (flux5.WEIGHTS/name).mkdir(parents=True)
            (flux5.WEIGHTS/name/'model.safetensors').touch()
        self.assertFalse(flux5.ready())
        (flux5.WEIGHTS/'modular_model_index.json').touch()
        self.assertTrue(flux5.ready())
        common.write_json(flux5.HOME/'ready.json', dict(flux5.INSTALL, revision='different'))
        self.assertFalse(flux5.ready())

    def test_gated_access_fails_before_download(self):
        class GatedError(Exception):
            pass
        hub = Mock()
        hub.get_hf_file_metadata.side_effect = GatedError('access denied')
        errors = SimpleNamespace(GatedRepoError=GatedError, HfHubHTTPError=GatedError)
        with patch.dict(sys.modules, {'torch': Mock(), 'huggingface_hub': hub,
                                      'huggingface_hub.errors': errors}):
            with self.assertRaisesRegex(SystemExit, flux5.MODEL_ID):
                flux5.install(check_access=True)
        hub.hf_hub_url.assert_called_once_with(flux5.MODEL_ID, 'modular_model_index.json',
                                              revision=flux5.REVISION)
        hub.snapshot_download.assert_not_called()
        self.assertFalse((flux5.HOME/'ready.json').exists())

    def test_isolated_worker_and_existing_segmentation_runtime(self):
        path = run.ROOT/'manifest.json'
        common.write_json(path, dict(flux5=True, original_seg_model='birefnet-general',
                                     generated_seg_model='u2net'))
        child = Mock(returncode=0)
        child.wait.return_value = 0
        with patch.dict('os.environ', HF_TOKEN='test', PYTHONPATH='elsewhere'), \
             patch.object(run.subprocess, 'Popen', return_value=child) as launch:
            run.run_workers(path, flux5.PYTHON)
        edit, original, generated = launch.call_args_list
        self.assertEqual(edit.args[0][0], str(flux5.PYTHON))
        self.assertEqual(edit.kwargs['env']['HF_HUB_OFFLINE'], '1')
        for key in ('HF_TOKEN', 'PYTHONPATH'):
            self.assertNotIn(key, edit.kwargs['env'])
        for job in (original, generated):
            self.assertEqual(job.args[0][0], sys.executable)

    def exercise_batch(self, optional):
        torch = Mock()
        torch.cuda.get_device_name.return_value = 'test GPU'
        torch.cuda.max_memory_allocated.return_value = 1024
        torch.inference_mode = contextlib.nullcontext
        torch.Generator.return_value.manual_seed.side_effect = lambda seed: seed
        diffusers = Mock()
        loader4 = diffusers.Flux2KleinPipeline.from_pretrained
        loader5 = Mock()
        pipe = (loader5 if optional else loader4).return_value
        generated = []

        def fake_inference(**kw):
            result = Image.new('RGB', kw['image'].size, 'gray' if len(generated)%2 == 0 else 'white')
            generated.append(result)
            return [result] if optional else SimpleNamespace(images=[result])
        pipe.side_effect = fake_inference

        def workers(path, python):
            self.assertEqual(python, flux5.PYTHON if optional else run.ROOT/'.venv-flux/bin/python')
            flux_worker.main(path)
            for case in common.read_json(path)['cases']:
                item = path.parent/case['folder']
                for name in ('01-original-mask.png', '03-generated-vehicle-mask.png'):
                    Image.fromarray(self.mask).save(item/name)
                for name in ('original-segmentation.json', 'scene-segmentation.json'):
                    common.write_json(item/name, dict(status='ok', seconds=.1))

        flags = ['--Flux5', '--persistent'] if optional else []
        with patch.dict(sys.modules, torch=torch, diffusers=diffusers), \
             patch.object(flux5, 'load_pipeline', loader5), \
             patch.object(flux5, 'ready', return_value=True), \
             patch('resident.request', return_value={'config': {}}) as request, \
             patch.object(run, 'run_workers', side_effect=workers):
            code = self.cli('--prompt', 'a glass showroom', '--premium', '--seed', '7', *flags)
        self.assertEqual(code, 0, self.errors.getvalue())
        self.assertEqual(request.call_args_list, [call({'command': 'status'})] if optional else [])
        self.assertEqual(loader5.call_count, int(optional))
        self.assertEqual(loader4.call_count, int(not optional))
        model = flux5.MODEL_ID if optional else common.MODEL_ID
        self.assertEqual(common.read_json(self.out/'flux-startup.json')['model'], model)
        manifest = common.read_json(self.out/'manifest.json')
        self.assertEqual(manifest.get('flux5', False), optional)
        self.assertFalse(manifest['persistent'])
        self.assertEqual(manifest['flux_offload'], optional)
        if optional:
            self.assertIn(model, (self.out/'timings.txt').read_text())
        self.assertIn('4 FLUX calls', self.log.getvalue())
        self.assertEqual(pipe.call_count, 4)
        for i, invocation in enumerate(pipe.call_args_list):
            params = invocation.kwargs
            self.assertEqual(params['generator'], 7+i)
            self.assertEqual(params['num_inference_steps'], 16 if optional else 4)
            self.assertEqual(params['image'].size, (params['width'], params['height']))
            if optional:
                self.assertEqual(params['output'], 'images')
                self.assertNotIn('guidance_scale', params)
            else:
                self.assertEqual(params['guidance_scale'], 1.)
                self.assertEqual(params['prompt'], common.flux_prompts(manifest['scene'])[i%2])
            if i%2:
                self.assertIs(params['image'], generated[i-1])
            else:
                self.assertIn('a glass showroom', params['prompt'])
        for case in manifest['cases']:
            item = self.out/case['folder']
            self.assertTrue((item/'flux.png').is_file())
            for name in ('final.png', 'premium.png'):
                with Image.open(item/name) as im:
                    self.assertEqual(im.size, (321, 205))
                    np.testing.assert_array_equal(np.asarray(im)[self.mask>0], self.source[self.mask>0])

    def test_default_remains_4b(self):
        self.exercise_batch(False)

    def test_flux5_overrides_resident_for_both_edits(self):
        self.exercise_batch(True)
