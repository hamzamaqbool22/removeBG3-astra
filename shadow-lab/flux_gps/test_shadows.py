import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from shadows import render, save_checked


class ShadowTests(unittest.TestCase):
    def test_both_methods_preserve_soft_edges_and_exclude_ai_car(self):
        clean = np.full((256,320,3),180,np.uint8)
        scene = clean.copy()
        scene[181:211,60:260] = [50,55,70]
        alpha = np.zeros((256,320),np.uint8)
        alpha[50:180,60:260] = 255
        alpha[180,60:260] = 1
        generated = alpha.copy()
        generated[45:100,50:70] = 255
        scene[generated>0] = [250,0,5]
        original = np.full_like(scene,80)
        with tempfile.TemporaryDirectory() as temp:
            for method in ('extract','direct'):
                result, area = render(scene,clean,alpha>0,generated,method)
                if method=='extract':
                    self.assertGreater(area,0)
                self.assertLess(result[195,150,0],80)
                np.testing.assert_array_equal(result[70,54],clean[70,54])
                path = Path(temp)/'final.png'
                self.assertEqual(save_checked(path,result,original,alpha>0),0)
                with Image.open(path) as image:
                    np.testing.assert_array_equal(np.asarray(image)[alpha>0],original[alpha>0])
