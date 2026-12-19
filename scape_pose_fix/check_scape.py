#!/usr/bin/env python3
"""CPU-only smoke checks, plus a CARAFE forward/backward reference comparison."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile


def main(root):
    sys.path.insert(0, str(root / 'YOLO'))
    import torch
    import yaml
    from torch.nn import functional as F
    from ultralytics import YOLO
    from ultralytics.nn.modules.scape_blocks import SPDConv, CARAFE, EMA
    torch.set_num_threads(2)
    torch.manual_seed(42)
    # Reference reassembly uses explicit high-resolution shifts instead of einsum.
    block = CARAFE(4, kernel_size=3).double()
    x = torch.randn(2, 4, 3, 4, dtype=torch.double, requires_grad=True)
    y = block(x)
    kernels = F.pixel_shuffle(block.encoder(block.compress(x)), 2).softmax(dim=1)
    padded = F.pad(x, (1, 1, 1, 1))
    reference = sum(F.interpolate(padded[:, :, i:i+3, j:j+4], scale_factor=2, mode='nearest')
                    * kernels[:, i*3+j:i*3+j+1] for i in range(3) for j in range(3))
    torch.testing.assert_close(y, reference)
    variables = [x, *block.parameters()]
    weights = torch.randn_like(y)
    grad_a = torch.autograd.grad((y * weights).sum(), variables, retain_graph=True)
    grad_b = torch.autograd.grad((reference * weights).sum(), variables)
    for a, b in zip(grad_a, grad_b):
        torch.testing.assert_close(a, b)
    print('PASS CARAFE: forward and gradients match explicit reassembly', flush=True)
    for module, inp, shape in [
        (SPDConv(16, 32), torch.randn(2, 16, 16, 20), (2, 32, 8, 10)),
        (CARAFE(32), torch.randn(2, 32, 8, 10), (2, 32, 16, 20)),
        (EMA(128, 32), torch.randn(2, 128, 8, 10), (2, 128, 8, 10)),
    ]:
        z = module(inp.requires_grad_(True))
        assert tuple(z.shape) == shape
        z.square().mean().backward()
        assert torch.isfinite(inp.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        print('PASS', type(module).__name__, shape, 'forward/backward', flush=True)
    cfg = yaml.safe_load((root / 'SCAPE-Pose.yaml').read_text())
    cfg = deepcopy(cfg)
    cfg['scales'] = {'s': cfg['scales']['s']}
    cfg['scale'] = 's'
    with tempfile.TemporaryDirectory(prefix='scape_smoke_') as temp:
        p = Path(temp) / 'yolo26s-pose.yaml'
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        model = YOLO(str(p), task='pose')
        assert model.task == 'pose' and model.model.yaml['scale'] == 's'
        counts = {cls.__name__: sum(isinstance(m, cls) for m in model.model.modules())
                  for cls in [SPDConv, CARAFE, EMA]}
        assert counts == {'SPDConv': 2, 'CARAFE': 2, 'EMA': 2}, counts
        assert list(model.model.model[-1].kpt_shape) == [3, 3]
        def tensors(value):
            if isinstance(value, torch.Tensor):
                return [value] if value.requires_grad else []
            if isinstance(value, dict):
                return sum((tensors(v) for v in value.values()), [])
            if isinstance(value, (list, tuple)):
                return sum((tensors(v) for v in value), [])
            return []
        model.model.train()
        predictions = model.model(torch.randn(2, 3, 128, 128))
        outputs = tensors(predictions)
        assert outputs, 'No differentiable training outputs'
        loss = sum(t.float().square().mean() for t in outputs)
        assert torch.isfinite(loss)
        loss.backward()
        for module in model.model.modules():
            if isinstance(module, (SPDConv, CARAFE, EMA)):
                grads = [p.grad for p in module.parameters() if p.requires_grad]
                assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        # Exercise the actual pose loss in addition to a generic differentiable forward.
        from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace
        previous_args = model.model.args
        model.model.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
        model.model.zero_grad(set_to_none=True)
        batch = dict(img=torch.randn(2, 3, 128, 128),
                     batch_idx=torch.arange(2), cls=torch.zeros(2, 1),
                     bboxes=torch.tensor([[.5, .5, .5, .5], [.5, .5, .5, .5]]),
                     keypoints=torch.tensor([[[.45, .5, 2.], [.5, .5, 2.], [.55, .5, 2.]]]*2))
        task_loss, items = model.model(batch)
        def finite(value):
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return all(finite(v) for v in value)
            return bool(torch.isfinite(torch.as_tensor(value)).all())
        assert finite(task_loss) and finite(items)
        task_loss.sum().backward()
        for module in model.model.modules():
            if isinstance(module, (SPDConv, CARAFE, EMA)):
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        model.model.args = previous_args
        print('PASS SCAPE: actual pose training loss and backward', flush=True)
        model.model.eval()
        with torch.no_grad():
            model.model(torch.randn(1, 3, 128, 128))
        model.save(str(Path(temp) / 'smoke.pt'))
        loaded = YOLO(str(Path(temp) / 'smoke.pt'), task='pose')
        assert loaded.task == 'pose'
    print('PASS SCAPE: s-scale, 3 keypoints, module counts, full forward/backward and checkpoint reload', flush=True)
    print('SCAPE_CHECK_OK', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/home/bwang/SCAPE-Pose'))
    main(p.parse_args().root.resolve())
