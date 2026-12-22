import unittest
from types import SimpleNamespace
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,'Real PyTorch required')
class FluxMemoryTests(unittest.TestCase):
    def fixture(self):
        from flux_memory import CpuWeightStore
        model=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.BatchNorm1d(4)).eval()
        pipe=SimpleNamespace(components={'transformer':model,'scheduler':object()})
        return model,CpuWeightStore(pipe)

    def test_repeated_restore_matches_output_and_preserves_buffers(self):
        model,store=self.fixture()
        x=torch.randn(2,4)
        with torch.inference_mode():expected=model(x).clone()
        pointers=[p.data_ptr() for p in model.parameters()]
        for _ in range(3):
            # Fresh storage represents a device copy without requiring CUDA locally.
            for p in model.parameters():p.data=p.detach().clone()
            model[1].num_batches_tracked+=1
            store.restore()
            self.assertEqual([p.data_ptr() for p in model.parameters()],pointers)
            with torch.inference_mode():torch.testing.assert_close(model(x),expected,rtol=0,atol=0)
        self.assertEqual(model[1].num_batches_tracked.item(),3)

    def test_tied_parameters_remain_tied(self):
        from flux_memory import CpuWeightStore
        a=torch.nn.Linear(4,4,bias=False);b=torch.nn.Linear(4,4,bias=False);b.weight=a.weight
        pipe=SimpleNamespace(components={'a':a,'b':b})
        store=CpuWeightStore(pipe)
        a.weight.data=a.weight.detach().clone()
        store.restore()
        self.assertIs(a.weight,b.weight)
        self.assertEqual(store.bytes,4*4*4)

    def test_rejects_dtype_changes(self):
        model,store=self.fixture();model.double()
        with self.assertRaises(ValueError):store.restore()

    @unittest.skipIf(torch is None or not torch.cuda.is_available(),'Requires CUDA')
    def test_cuda_roundtrip_output(self):
        model,store=self.fixture();x=torch.randn(2,4)
        for _ in range(2):
            model.cuda()
            with torch.inference_mode():before=model(x.cuda()).cpu()
            torch.cuda.synchronize();store.restore();model.cuda()
            with torch.inference_mode():after=model(x.cuda()).cpu()
            torch.testing.assert_close(before,after,rtol=0,atol=0)
            store.restore()

if __name__=='__main__':unittest.main()
