import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from run import render_variants
from ground_shadow import guard_shadow


class GroundShadowTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((300, 480), np.uint8)
        self.mask[40:200, 80:360] = 255
        self.mask[200:218, 100:135] = 255
        self.mask[200:218, 305:340] = 255
        self.mask[218, 125] = 1
        self.photo = np.full((300, 480, 3), 180, np.uint8)
        self.photo[self.mask > 0] = (70, 22, 15)
        self.base = np.zeros(self.mask.shape, np.float32)
        self.base[217:224, 95:350] = .4

    def test_cast_extends_to_edge_without_light_glyph_or_thin_dark_seam(self):
        self.photo[218:272, 99:] = 30
        self.photo[230:254, 390:394] = 255
        self.photo[256:258, :130] = 10
        field, mode = guard_shadow(self.photo, self.mask, self.base, 'synthetic-fallback')
        self.assertEqual(mode, 'guarded-cast')
        self.assertAlmostEqual(field[240, 392], field[240, 411], places=3)
        self.assertGreater(field[240, -1], .6)
        self.assertLess(field[257, 40], .01)
        self.assertTrue(np.isfinite(field).all())

    def test_no_direction_inferred_on_flat_lot_or_from_distant_patch(self):
        self.photo[251:, 150:420] = 20
        for name in ('synthetic-fallback', 'preserved-original-shadow'):
            field, mode = guard_shadow(self.photo, self.mask, self.base, name)
            self.assertEqual(mode, name)
            np.testing.assert_array_equal(field, self.base)

    def test_repeated_tiles_and_airborne_spill(self):
        for tiles in (True, False):
            rgb = self.photo.copy()
            if tiles:
                y,x = np.indices((80,480))
                rgb[220:] = (60+90*((y//10+x//14)%2))[:,:,None]
            else:
                self.base[150:180, 5:70] = .7
            field, mode = guard_shadow(rgb, self.mask, self.base, 'preserved-original-shadow')
            self.assertEqual(mode, 'guarded-contact')
            self.assertLess(field[160, 40], .01)
            self.assertGreater(field[218, 120], .3)

    def test_opt_in_only_affects_own_and_preserves_all_nonzero_alpha(self):
        clean = np.full_like(self.photo, 210)
        scene = clean.copy()
        scene[210:240, 80:340] = 40
        layers = self.photo, self.mask, scene, self.mask, clean
        with tempfile.TemporaryDirectory() as tmp, patch('ground_shadow.guard_shadow',
                return_value=(np.full_like(self.base,.55),'guarded-test')) as guard:
            results = []
            for value in ('0','1'):
                with patch.dict(os.environ, VEHICLE_GUARDED_SHADOWS=value):
                    render_variants(Path(tmp), layers, {'name':'test'}, 'own', True, lambda a:self.base)
                outputs = []
                for name in ('08-final.png','premium.png','ai-shadow.png'):
                    with Image.open(Path(tmp)/name) as im:
                        out = np.array(im)
                    lock = self.mask > 0
                    np.testing.assert_array_equal(out[lock],self.photo[lock])
                    outputs.append(out)
                results.append(outputs)
            guard.assert_called_once()
            self.assertFalse(np.array_equal(results[0][0],results[1][0]))
            np.testing.assert_array_equal(results[0][1:],results[1][1:])

    def test_black_caption_band_does_not_extend_a_cast(self):
        self.photo[218:275, 100:345] = 20
        self.photo[270:] = 0
        self.photo[278:289, 180:300] = 255
        field, mode = guard_shadow(self.photo, self.mask, self.base, 'synthetic-fallback')
        self.assertEqual(mode, 'synthetic-fallback')
        np.testing.assert_array_equal(field, self.base)

    def test_soft_lateral_cast_is_retained(self):
        self.base[145:218, 360:450] = .27
        field, mode = guard_shadow(self.photo, self.mask, self.base, 'preserved-original-shadow')
        self.assertEqual(mode, 'preserved-original-shadow')
        np.testing.assert_array_equal(field, self.base)
