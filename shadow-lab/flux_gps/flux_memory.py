"""Retain immutable CPU parameter storage for inference-only Flux pipelines.

Only parameters are restored by reference. Buffers may change during inference,
so current buffers are copied to CPU normally. No dtype conversion or quantization.
"""
import gc
import time
import torch


class CpuWeightStore:
    def __init__(self, pipeline):
        self.modules=[]
        self.parameters=[]
        seen_modules=set()
        storages=set()
        self.bytes=0
        for component in pipeline.components.values():
            if not isinstance(component,torch.nn.Module):continue
            for module in component.modules():
                if id(module) in seen_modules:continue
                seen_modules.add(id(module));self.modules.append(module)
                for name,parameter in module._parameters.items():
                    if parameter is None:continue
                    if parameter.device.type!='cpu':raise ValueError('Capture Flux weights on CPU before GPU activation')
                    if torch.is_inference(parameter):raise ValueError('Flux CPU weights must be ordinary tensors')
                    master=parameter.detach()
                    self.parameters.append((module,name,master))
                    key=(master.untyped_storage().data_ptr(),master.untyped_storage().nbytes())
                    if key not in storages:
                        storages.add(key);self.bytes+=key[1]

    @torch.no_grad()
    def restore(self):
        for module,name,master in self.parameters:
            parameter=module._parameters[name]
            if parameter.shape!=master.shape or parameter.dtype!=master.dtype:
                raise ValueError('Flux parameter shape/dtype changed; refusing CPU weight restore')
            # Assignment drops the GPU storage; it does NOT copy GPU weights to RAM.
            parameter.data=master
        for module in self.modules:
            for name,buffer in module._buffers.items():
                if buffer is not None:module._buffers[name]=buffer.to('cpu')


def park_flux(pipeline, store=None):
    """Report each part separately instead of hiding cleanup inside a transfer timer."""
    start=time.perf_counter()
    torch.cuda.synchronize()
    ready=time.perf_counter()
    if store is None:pipeline.to('cpu')
    else:store.restore()
    torch.cuda.synchronize()
    restored=time.perf_counter()
    gc.collect()
    collected=time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    finished=time.perf_counter()
    return dict(mode='cpu-master' if store else 'copy-back',
                synchronization_seconds=ready-start,
                restore_or_copy_seconds=restored-ready,
                garbage_collection_seconds=collected-restored,
                cuda_cache_release_seconds=finished-collected,
                total_seconds=finished-start)
