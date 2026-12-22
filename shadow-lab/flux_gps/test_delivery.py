import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from run import own_shadow, keep_deliverables

class DeliveryTests(unittest.TestCase):
    def test_source_shadow_independent_of_gps(self):
        with tempfile.TemporaryDirectory() as tmp:
            item=Path(tmp)/'001-car'
            item.mkdir()
            rgb=np.full((240,320,3),180,np.uint8)
            mask=np.zeros((240,320),np.uint8)
            mask[60:165,60:260]=255
            mask[160:182,80:110]=255
            mask[160:182,210:240]=255
            rgb[mask==255]=[31,48,120]
            Image.fromarray(rgb).save(item/'00-original.png')
            Image.fromarray(mask).save(item/'01-original-mask.png')
            for name in ('05-clean-background','03-scene','08-final'):
                Image.new('RGB',(320,240),'white').save(item/(name+'.png'))
            result=own_shadow(item)
            self.assertEqual(result['max_original_opaque_pixel_change'],0)
            own=np.asarray(Image.open(item/'own.png'))
            self.assertTrue((own[mask==0]<255).any())
            np.testing.assert_array_equal(own[mask==255],rgb[mask==255])
            keep_deliverables(item)
            self.assertEqual({p.name for p in item.iterdir()},{'final.png','flux.png','own.png'})
            self.assertTrue((item.parent/'backgrounds/001-car.png').exists())
