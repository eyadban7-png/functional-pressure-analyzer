"""Turns a trained network into the file the tool reads, and checks that both give the same answer.

    python export.py <model.pt> ../tool/data/buildings.npz
"""
import os
import sys

import numpy as np
import torch

from network import Net

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tool'))

from fpa import vision  # noqa: E402


def fold(weight, norm, bias=None):
    """A batch normalisation after a layer becomes part of that layer."""
    s = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    b = norm.bias - norm.running_mean * s
    return weight * s.view(-1, *[1] * (weight.dim() - 1)), b if bias is None else b + bias * s


def arrays(net):
    out = {}

    def block(name, m):
        d, a = fold(m.dw.weight, m.n1)
        v, z = fold(m.p2.weight, m.n2)
        out.update({name + '.d': d[:, 0], name + '.a': a, name + '.u': m.p1.weight[:, :, 0, 0], name + '.e': m.p1.bias,
                    name + '.v': v[:, :, 0, 0], name + '.z': z})
    out['f0.w'], out['f0.b'] = fold(net.f0[0].weight, net.f0[1])
    block('f1', net.f1)
    for k in ('i0', 'i1', 'i2', 'i3', 'j2', 'j1', 'j0', 'h1'):
        w, b = fold(getattr(net, k)[0].weight, getattr(net, k)[1])
        out[k + '.w'], out[k + '.b'] = w[:, :, 0, 0], b
    for k in ('s0', 's1', 's2', 's3', 'u2', 'u1', 'u0', 'v'):
        for i, m in enumerate(getattr(net, k)):
            block('%s.%d' % (k, i), m)
    out['h2.w'], out['h2.b'] = net.h2.weight, net.h2.bias
    return {k: v.detach().cpu().numpy().astype(np.float16) for k, v in out.items()}


def main(source, target):
    net = Net()
    net.load_state_dict(torch.load(source, map_location='cpu')['ema'])
    net.eval()
    np.savez_compressed(target, **arrays(net))
    rng = np.random.default_rng(1)
    x, usable = rng.normal(size=(3, 8, 64, 64)).astype(np.float32), rng.random((3, 64, 64)) > 0.1
    x[:, :6] *= usable[:, None]
    with torch.no_grad():
        share, height = net(torch.from_numpy(x)[None], torch.from_numpy(usable[None, :, None].astype(np.float32)))
    a, b = vision.Model(target).run(x, usable)
    print('Largest difference: building share %.4f, height %.2f m' % (
        abs(a - torch.sigmoid(share)[0].numpy()).max(), abs(b - torch.expm1(height).clamp(min=0)[0].numpy()).max()))


if __name__ == '__main__':
    main(*sys.argv[1:3])
