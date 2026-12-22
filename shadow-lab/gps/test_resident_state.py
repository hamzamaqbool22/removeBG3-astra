"""Real PyTorch CPU check for the constructor context and persistent transfer state."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch
import gc
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None,'PyTorch is required for tensor-state regression checks')
class ResidentStateTests(unittest.TestCase):
    def test_constructor_context_preserves_version_counters_through_moves(self):
        tree=ast.parse(Path(__file__).with_name('infer.py').read_text())
        runner=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='GPSRunner')
        constructor=next(node for node in runner.body if isinstance(node,ast.FunctionDef) and node.name=='__init__')
        context=next(node.items[0].context_expr for node in constructor.body if isinstance(node,ast.With))
        # Exercise the actual context expression selected by GPSRunner.__init__.
        context_factory=compile(ast.Expression(context),'<constructor-context>','eval')
        method=next(node for node in runner.body if isinstance(node,ast.FunctionDef) and node.name=='move_to')
        namespace={'gc':gc}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'<move_to>','exec'),namespace)
        class TinyRunner: move_to=namespace['move_to']
        instance=TinyRunner()
        with eval(context_factory,{'torch':torch}):
            for name in ('unet','vae','controlnet','projection','classifier','regressor','post'):
                network=torch.nn.Sequential(torch.nn.Conv2d(4,4,3,padding=1),torch.nn.BatchNorm2d(4)).eval()
                setattr(instance,name,network)
            instance.prompt=torch.zeros(1,4)
            instance.pooled=torch.ones(1,4)
        modules=[getattr(instance,name) for name in ('unet','vae','controlnet','projection','classifier','regressor','post')]
        for network in modules:
            for tensor in list(network.parameters())+list(network.buffers()):
                self.assertFalse(torch.is_inference(tensor))
                self.assertIsInstance(tensor._version,int)
        self.assertFalse(torch.is_inference(instance.prompt))
        before={key:value.clone() for key,value in instance.regressor.state_dict().items()}
        with patch.object(torch.cuda,'synchronize'),patch.object(torch.cuda,'empty_cache'):
            for _ in range(2):
                instance.move_to('cpu')
                with torch.inference_mode():
                    result=instance.regressor(torch.zeros(1,4,8,8))
                self.assertEqual(tuple(result.shape),(1,4,8,8))
        for key,value in before.items():torch.testing.assert_close(value,instance.regressor.state_dict()[key],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
