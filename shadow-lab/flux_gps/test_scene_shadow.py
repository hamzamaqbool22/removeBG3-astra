import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from run import render_variants
from scene_shadow import _seat_tires, _sill_light, _steep_contact, render_scene_shadow


class SceneShadowTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((300, 480), np.uint8)
        self.mask[45:205, 80:345] = 255
        self.mask[205:225, 100:135] = 255
        self.mask[205:225, 300:330] = 255
        self.mask[225, 120] = 1
        self.car = np.full((*self.mask.shape, 3), 175, np.uint8)
        self.car[self.mask > 0] = [97, 12, 27]
        self.gen = self.mask.copy()
        self.gen[205:235, 100:340] = 255
        self.clean = np.full_like(self.car, 200)
        self.clean[:, 375:385] = 250
        self.scene = self.clean.copy()
        self.scene[205:267, 100:] = (40, 54, 70)
        self.scene[self.gen > 0] = [180, 0, 240]

    def render(self):
        return render_scene_shadow(self.mask, self.scene, self.gen, self.clean)

    def test_bridges_mask_gap_and_preserves_clean_plate_texture(self):
        out, stats = self.render()
        self.assertEqual(stats['reason'], 'accepted')
        # Road between the source tire and the bottom of the generated mask.
        self.assertLess(out[226:235, 115:122].max(), 100)
        self.assertLess(out[208:233, 210].max(), 120)
        self.assertLess(out[248, -1].max(), 115)
        self.assertGreater(out[248, 370, 2], out[248, 370, 0])
        # A white stripe on the plate must still be visible in shadow.
        self.assertGreater(out[248, 380, 1], out[248, 370, 1])
        self.assertTrue((out <= self.clean).all())
        np.testing.assert_array_equal(out[:140], self.clean[:140])
        np.testing.assert_array_equal(out[280:], self.clean[280:])

    def test_generated_car_rgb_does_not_affect_any_pixel(self):
        for scale in (1, 3):
            if scale > 1:
                for name in ('mask', 'gen', 'scene', 'clean'):
                    setattr(self, name, cv2.resize(getattr(self, name), None,
                            fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))
            before, _ = self.render()
            self.assertIsNotNone(before)
            self.scene[(self.gen > 0) | (self.mask > 0)] = [0, 255, 0]
            after, _ = self.render()
            np.testing.assert_array_equal(after, before)
            self.scene[self.gen > 0] = [255, 0, 0]

    def test_disconnected_patch_and_existing_shadow_remain_unchanged(self):
        self.scene[200:253, :30] = 20
        self.clean[:, 420:] = self.scene[:, 420:]
        out, _ = self.render()
        np.testing.assert_array_equal(out[:, :24], self.clean[:, :24])
        np.testing.assert_array_equal(out[230:250, 434:], self.clean[230:250, 434:])

    def test_bright_reference_stripe_is_not_painted_onto_empty_plate(self):
        self.scene[:, 360:366] = 255
        out, _ = self.render()
        np.testing.assert_allclose(out[250, 363], out[250, 351], atol=4)

    def test_gravel_highlights_do_not_close_sunlit_gap_under_high_body(self):
        mask = np.zeros((400, 700), np.uint8)
        mask[25:250, 50:650] = 255
        mask[250:300, 100:150] = mask[250:300, 550:600] = 255
        plate = np.full((*mask.shape, 3), 195, np.uint8)
        ref = plate.copy()
        ref[260:340, 70:620] = 45
        ref[250:260:3, 165:540:3] = 250
        image, _ = render_scene_shadow(mask, ref, mask, plate)
        self.assertIsNotNone(image)
        self.assertGreater(image[254, 230:470].min(), 140)
        self.assertLess(image[277, 230:470].max(), 85)

    def test_tilted_side_contact_in_both_directions(self):
        # The far tire is well above the two large lower-contour peaks.
        self.mask[:, 80:110] = 0
        self.mask[89:150, 80:110] = 255
        self.gen = self.mask.copy()
        self.scene = self.clean.copy()
        self.scene[210:266, 130:380] = 58
        for mirror in (False, True):
            a, s, g, b = (np.fliplr(x) if mirror else x
                          for x in (self.mask, self.scene, self.gen, self.clean))
            out, _ = render_scene_shadow(a, s, g, b)
            self.assertIsNotNone(out)
            if mirror:
                out = np.fliplr(out)
            self.assertLess(out[151, 92].max(), 100)
            np.testing.assert_array_equal(out[:, :27], self.clean[:, :27])

    def test_overhang_is_not_a_third_wheel_on_a_level_side_view(self):
        rect = (40, 30, 400, 200)
        bottom = np.full(480, 180, np.float32)
        bottom[40:65] = np.linspace(124, 152, 25)
        bottom[80:137] = bottom[330:387] = 229
        distance = np.zeros_like(self.mask, dtype=np.float32)
        contact = np.zeros_like(distance)
        _steep_contact(bottom, rect, contact, distance, np.array([105, 362]))
        self.assertFalse(contact.any())
        _steep_contact(bottom, rect, contact, distance, np.array([105]))
        self.assertGreater(contact[139, 58], .7)

    def test_seating_uses_only_small_tread_offsets_and_stays_local(self):
        rect = (40, 30, 400, 200)
        bottom = np.full(480, 180, np.float32)
        bottom[180:220] = 229
        for offset, evidence in ((0, .7), (8, .7), (8, 0), (35, .7)):
            gen = np.zeros_like(self.mask, dtype=bool)
            gen[:230+offset, 180:220] = True
            contact = np.zeros_like(self.mask, dtype=np.float32)
            opacity = np.zeros_like(contact)
            measured = np.zeros_like(contact)
            measured[238:260, 180:220] = evidence
            _seat_tires(bottom, gen, rect, np.array([200]), contact, opacity, measured)
            if offset == 8 and evidence:
                self.assertGreater(contact[231, 200], .65)
                self.assertLess(contact[250, 200], .01)
                self.assertFalse(contact[:, :140].any())
                self.assertFalse(contact[:, 260:].any())
            else:
                self.assertFalse(contact.any())

    def test_large_mask_overhang_only_continues_a_nearby_dense_cast(self):
        rect = (40, 30, 400, 200)
        bottom = np.full(480, 180, np.float32)
        bottom[170:231] = 185
        gen = np.zeros_like(self.mask, dtype=bool)
        gen[:208, 187:235] = True
        for intensity in (0., .2, .8):
            contact = np.zeros_like(self.mask, dtype=np.float32)
            opacity = np.zeros_like(contact)
            opacity[192:216, 219:242] = intensity
            _seat_tires(bottom, gen, rect, np.array([200]), contact, opacity, opacity.copy())
            self.assertFalse(contact.any())
            if intensity > .7:
                self.assertGreater(opacity[194, 204], .5)
            else:
                self.assertEqual(opacity[194, 204], 0.)
            self.assertFalse(opacity[:, :173].any())
            self.assertFalse(opacity[218:].any())

    def test_underbody_strip_needs_coherent_light_and_stops_at_shade(self):
        rect = (40, 30, 400, 200)
        plane = np.full((1, 480), 229, np.float32)
        bottom = np.full(480, 180, np.float32)
        light = np.full(self.mask.shape, 210, np.float32)
        dark = np.full_like(light, 50)
        unsafe = np.zeros_like(self.mask, dtype=bool)
        dark[181:190, 140:265] = 205
        dark[181:190, 290:360] = 205
        unsafe[:, 290:360] = True
        dark[181:185, 103:105] = 235
        dark[185:187, 210:226] = 45
        opacity = np.full_like(light, .8)
        contact = np.full_like(light, .7)
        _sill_light(opacity, contact, light, dark, unsafe, rect, bottom,
                    plane, np.array([85, 370]))
        for field in (opacity, contact):
            self.assertLess(field[184, 175], .2)
            self.assertGreater(field[188, 219], .6)
            self.assertGreater(field[183, 104], .6)
            self.assertGreater(field[183, 320], .6)
            self.assertGreater(field[198, 175], .6)

    def test_light_cast_keeps_a_defined_outer_edge(self):
        self.scene = self.clean.copy()
        self.scene[209:264, 90:410] = 149
        self.scene[209:264, 375:385] = 186
        self.scene[215:245, 330:361] = 92
        out, _ = self.render()
        self.assertIsNotNone(out)
        self.assertLess(out[251, 406].max(), 170)
        self.assertGreater(out[251, 415].min(), 195)

    def test_abstains_without_reliable_ground_or_registration(self):
        for scene in (self.clean, self.clean // 2, np.zeros_like(self.clean)):
            out, _ = render_scene_shadow(self.mask, scene, self.gen, self.clean)
            self.assertIsNone(out)
        self.gen = np.roll(self.gen, 97, axis=1)
        out, stats = self.render()
        self.assertIsNone(out)
        self.assertEqual(stats['reason'], 'registration')
        with self.assertRaises(ValueError):
            render_scene_shadow(self.mask, self.scene[1:], self.gen, self.clean)

    def test_only_own_changes_and_every_nonzero_alpha_is_restored(self):
        with tempfile.TemporaryDirectory() as temp:
            results = []
            for value in ('0', '1'):
                row = {'name': 'synthetic'}
                layers = self.car, self.mask, self.scene, self.gen, self.clean
                with patch.dict(os.environ, VEHICLE_SCENE_SHADOWS=value,
                                VEHICLE_GUARDED_SHADOWS='0'):
                    render_variants(Path(temp), layers, row, 'own', True, lambda a: a/255)
                self.assertEqual(row['protected_pixel_change'], 0)
                self.assertEqual('scene_shadow' in row, value == '1')
                images = []
                for name in ('08-final.png', 'premium.png', 'ai-shadow.png'):
                    with Image.open(Path(temp)/name) as im:
                        image = np.asarray(im)
                    lock = self.mask > 0
                    np.testing.assert_array_equal(image[lock], self.car[lock])
                    images.append(image)
                results.append(images)
            self.assertEqual(row['own_mode'], 'scene-guided')
            self.assertFalse(np.array_equal(results[0][0], results[1][0]))
            np.testing.assert_array_equal(results[0][1:], results[1][1:])

    def test_rejection_uses_guarded_source_and_reports_it(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,
                VEHICLE_SCENE_SHADOWS='1', VEHICLE_GUARDED_SHADOWS='0'):
            row = {'name': 'flat'}
            render_variants(Path(temp), (self.car, self.mask, self.clean, self.gen, self.clean),
                            row, 'own', False, None)
            self.assertNotEqual(row['scene_shadow']['reason'], 'accepted')
            self.assertNotEqual(row['own_mode'], 'scene-guided')
            self.assertIn('original_own_mode', row)
            self.assertEqual(row['protected_pixel_change'], 0)
