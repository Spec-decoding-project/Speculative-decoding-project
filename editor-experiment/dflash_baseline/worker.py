"""Boundary-only GPU observations. No model, sampler, or attention hooks."""


class BaselineWorker:
    def baseline_state(self, reset_peak=False):
        import torch
        from vllm.model_executor.determinism import batch_invariant
        torch.cuda.synchronize()
        model = self.model_runner.model
        attention = []
        for name, module in model.named_modules():
            impl = getattr(module, 'impl', None)
            if impl is not None and 'attention' in type(impl).__module__:
                attention.append(dict(name=name, cls=type(impl).__name__,
                                      batch_invariant=getattr(impl, 'batch_invariant_enabled', None)))
        result = dict(model_class=type(model).__name__,
                      invariant_active=batch_invariant._batch_invariant_MODE,
                      attention=attention, gpu=torch.cuda.get_device_name(),
                      allocated_bytes=torch.cuda.memory_allocated(),
                      reserved_bytes=torch.cuda.memory_reserved(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()
        return result
