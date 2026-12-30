"""Offline checks for the Vast training export, with GPU output fixtures."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

import prepare_data as p


def picture(fmt, orientation=1):
    data = io.BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    Image.new('RGB', (120, 80), (85, 91, 128)).save(data, fmt, exif=exif)
    return data.getvalue()


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.urls = ['https://example.invalid/car?ps=a-b', 'https://example.invalid/van']
        self.groups = {'suvs': self.urls[:1], 'vans': self.urls[1:]}
        self.images = dict(zip(self.urls, [picture('JPEG'), picture('JPEG', 6)]))
        self.calls = []
        self.failed = set()

    def worker(self, path):
        data = p.read_json(path)
        self.assertEqual(data['original_seg_model'], 'birefnet-general')
        self.assertEqual(data['generated_seg_model'], 'u2net')
        for case in data['cases']:
            item = path.parent/case['folder']
            self.calls.append((case['seed'], bool(data['reuse_run'])))
            with Image.open(item/'00-original.png') as source:
                w, h = source.size
            if not data['reuse_run']:
                p.save_image(Image.new('RGB', (w,h), 'red'), item/'03-scene.png')
                p.save_image(Image.new('RGB', (w,h), 'gray'), item/'04-removal-candidate.png')
                p.write_json(item/'flux-report.json', {'status': 'ok'})
            if case['folder'] in self.failed:
                p.write_json(item/'original-segmentation.json', {'status': 'failed', 'error': 'missing mask'})
                continue
            a = np.zeros((h,w), dtype=np.uint8)
            a[24:-24,24:-24] = 255
            a[24,24] = 91
            for f in ['01-original-mask.png','03-generated-vehicle-mask.png']:
                p.save_image(Image.fromarray(a), item/f)
            for f in ['original-segmentation.json','scene-segmentation.json']:
                p.write_json(item/f, {'status': 'ok'})

    def prepare(self, **kwargs):
        with patch.object(p, 'urlopen', side_effect=lambda url, timeout: io.BytesIO(self.images[url])), \
             patch.object(p, 'gpu', side_effect=lambda: contextlib.nullcontext((4, self.worker))), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return p.prepare(self.out, self.groups, p.DEFAULT_SCENE, **kwargs)

    def test_all_urls_embedded_and_mac_exits_before_download(self):
        self.assertEqual(len(p.sources(p.IMAGES_BY_BODY_TYPE)), 157)
        with patch.object(p.sys, 'platform', 'darwin'), patch.object(p.sys, 'argv', ['prepare_data.py']), \
             patch.object(p, 'urlopen') as fetch, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                p.main()
            fetch.assert_not_called()

    def test_zip_alignment_preview_resume_and_source_validation(self):
        self.assertEqual(self.prepare(limit=1), 0)
        self.assertTrue((self.out/'vehicles-preview.zip').exists())
        self.assertEqual(self.prepare(), 0)
        self.assertEqual(self.prepare(), 0)
        self.assertEqual(self.calls, [(42,False),(44,False)])
        with ZipFile(self.out/'vehicles.zip') as bundle:
            self.assertEqual(bundle.read('original/001.jpg'), self.images[self.urls[0]])
            self.assertEqual(len(bundle.namelist()), 6)
            for k, size in [('001',(120,80)),('002',(80,120))]:
                original, cutout, bg = [Image.open(io.BytesIO(bundle.read(path.relative_to(self.out).as_posix())))
                                         for path in p.paths(self.out,k)]
                self.assertTrue(all(im.size == size for im in (original, cutout, bg)))
                self.assertEqual(cutout.mode, 'RGBA')
                self.assertEqual(cutout.getpixel((0,0)), (0,0,0,0))
                self.assertEqual(cutout.getpixel((24,24)), (*original.getpixel((24,24)),91))
                self.assertEqual(cutout.getpixel((31,31)), (*original.getpixel((31,31)),255))
                self.assertEqual(bg.mode, 'RGB')
                self.assertLess(max(bg.getpixel((40,40)))-min(bg.getpixel((40,40))), 5)
        self.groups = {'vans': self.urls[::-1]}
        with self.assertRaisesRegex(ValueError, 'mixing'):
            self.prepare()

    def test_failed_mask_excluded_and_resumed_without_flux(self):
        self.failed.add('001')
        self.assertEqual(self.prepare(), 1)
        self.assertFalse((self.out/'vehicles.zip').exists())
        with ZipFile(self.out/'vehicles-partial.zip') as bundle:
            self.assertEqual(set(bundle.namelist()), {'original/002.jpg', 'cutouts/002.png', 'backgrounds/002.jpg'})
        with (self.out/'index.csv').open() as f:
            self.assertIn('missing mask', next(csv.DictReader(f))['error'])
        self.failed.clear()
        self.assertEqual(self.prepare(), 0)
        self.assertEqual(self.calls, [(42,False),(44,False),(42,True)])

    def test_bad_download_retries_and_preserves_ids(self):
        self.images[self.urls[0]] = b'<html>not a car</html>'
        with patch.object(p.time, 'sleep') as pause:
            self.assertEqual(self.prepare(), 1)
            self.assertEqual(pause.call_count, 2)
        self.assertEqual(self.calls, [(44,False)])
        self.assertFalse((self.out/'original/001.jpg').exists())
        self.assertTrue((self.out/'original/002.jpg').exists())
        self.images[self.urls[0]] = picture('PNG')
        self.assertEqual(self.prepare(), 0)
        with Image.open(self.out/'original/001.jpg') as photo:
            self.assertEqual(photo.format, 'JPEG')


if __name__ == '__main__':
    unittest.main()
