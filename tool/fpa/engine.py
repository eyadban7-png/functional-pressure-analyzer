"""Runs the building model with the AI engine that is part of Windows (onnxruntime.dll and DirectML.dll in System32).

Nothing has to be installed. The engine works seven times faster than NumPy on the processor, and up to fifty times faster
on a graphics card. When Windows has no such engine, or its answers are not the same, vision.Model does the work.
"""
import ctypes
import os
import struct
from contextlib import contextmanager

import numpy as np

from . import vision

FAR = 1e4


# ---------------------------------------------------------------- the model as an ONNX file, written by hand (protocol buffers)

def _varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _field(number, value):
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    if isinstance(value, float):
        return _varint(number << 3 | 5) + struct.pack('<f', value)
    if isinstance(value, str):
        value = value.encode()
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def _attribute(name, value):
    out = _field(1, name)
    if isinstance(value, str):
        return out + _field(4, value) + _field(20, 3)
    if isinstance(value, int):
        return out + _field(3, value) + _field(20, 2)
    return out + b''.join(_field(8, int(v)) for v in value) + _field(20, 7)


class _Graph(object):
    def __init__(self):
        self.nodes, self.data, self.count = [], [], 0

    def constant(self, value):
        self.count += 1
        name, value = 'c%d' % self.count, np.ascontiguousarray(value, dtype=np.float32)
        self.data.append(b''.join(_field(1, int(n)) for n in value.shape) + _field(2, 1) + _field(8, name) + _field(9, value.tobytes()))
        return name

    def node(self, kind, *inputs, **attributes):
        self.count += 1
        out = attributes.pop('out', 'n%d' % self.count)
        self.nodes.append(b''.join(_field(1, i) for i in inputs) + _field(2, out) + _field(4, kind) +
                          b''.join(_field(5, _attribute(k, v)) for k, v in sorted(attributes.items())))
        return out


def _tensor(name, shape):
    dims = b''.join(_field(1, _field(2, d) if isinstance(d, str) else _field(1, d)) for d in shape)
    return _field(1, name) + _field(2, _field(1, _field(1, 1) + _field(2, dims)))


def onnx(w):
    """The network of vision.Model with the weights `w` as the bytes of an ONNX file.

    x: (time, 8, row, column); use: (group, time, 1, row, column), 1 where an image counts; out: (group, 2, 4 x row, 4 x column).
    """
    g = _Graph()

    def conv(x, weight, bias, group=1, pad=0):
        return g.node('Conv', x, g.constant(weight), g.constant(bias), group=group, kernel_shape=weight.shape[2:], pads=[pad] * 4)

    def mix(x, name):
        return g.node('Relu', conv(x, w[name + '.w'][:, :, None, None], w[name + '.b']))

    def block(x, name):
        d, a, u, v, e, z = (w['%s.%s' % (name, k)] for k in 'dauvez')
        y = conv(x, d[:, None], a, len(d), 2)
        y = g.node('Relu', conv(y, u[:, :, None, None], e))
        return g.node('Add', x, conv(y, v[:, :, None, None], z))

    def blocks(x, name):
        i = 0
        while '%s.%d.d' % (name, i) in w:
            x = block(x, '%s.%d' % (name, i))
            i += 1
        return x

    def finer(x):
        return g.node('DepthToSpace', x, blocksize=2)

    def order(n):                                       # the engine deals the channels to the finer grid in another order
        return np.arange(n).reshape(-1, 4).T.ravel()
    f = block(g.node('Relu', conv('x', w['f0.w'], w['f0.b'], pad=1)), 'f1')
    f = g.node('Mul', g.node('Unsqueeze', f, axes=[0]), 'use')
    many = g.node('ReduceSum', 'use', axes=[1], keepdims=0)
    one = g.constant([1.0])
    mean = g.node('Div', g.node('ReduceSum', f, axes=[1], keepdims=0), g.node('Max', many, one))
    far = g.node('Mul', g.node('Sub', 'use', one), g.constant([FAR]))
    top = g.node('Mul', g.node('ReduceMax', g.node('Add', f, far), axes=[1], keepdims=0), g.node('Min', many, one))
    half = lambda x: g.node('MaxPool', x, kernel_shape=[2, 2], strides=[2, 2])
    twice = g.constant([1.0, 1.0, 2.0, 2.0])
    join = lambda a, b: g.node('Concat', g.node('Upsample', a, twice, mode='nearest'), b, axis=1)
    a = blocks(mix(g.node('Concat', mean, top, axis=1), 'i0'), 's0')
    b = blocks(mix(half(a), 'i1'), 's1')
    c = blocks(mix(half(b), 'i2'), 's2')
    d = blocks(mix(half(c), 'i3'), 's3')
    y = blocks(mix(join(d, c), 'j2'), 'u2')
    y = blocks(mix(join(y, b), 'j1'), 'u1')
    y = blocks(mix(join(y, a), 'j0'), 'u0')
    k = order(len(w['h1.w']))
    y = blocks(finer(g.node('Relu', conv(y, w['h1.w'][k][:, :, None, None], w['h1.b'][k]))), 'v')
    k = order(len(w['h2.w']))
    g.node('DepthToSpace', conv(y, w['h2.w'][k], w['h2.b'][k], pad=1), blocksize=2, out='out')
    graph = (b''.join(_field(1, n) for n in g.nodes) + _field(2, 'buildings') + b''.join(_field(5, d) for d in g.data) +
             _field(11, _tensor('x', ['time', 8, 'row', 'column'])) + _field(11, _tensor('use', ['group', 'time', 1, 'row', 'column'])) +
             _field(12, _tensor('out', ['group', 2, 'fine_row', 'fine_column'])))
    return _field(1, 4) + _field(7, graph) + _field(8, _field(1, '') + _field(2, 9))


# ---------------------------------------------------------------- the engine of Windows, called directly

P, V, S = ctypes.POINTER, ctypes.c_void_p, ctypes.c_size_t
CALLS = {'GetErrorMessage': 2, 'CreateEnv': 3, 'DisableTelemetryEvents': 6, 'CreateSessionFromArray': 8, 'Run': 9, 'CreateSessionOptions': 10,
         'DisableMemPattern': 17, 'SetIntraOpNumThreads': 24, 'CreateTensorWithDataAsOrtValue': 49, 'GetTensorMutableData': 51,
         'GetDimensionsCount': 61, 'GetDimensions': 62, 'GetTensorTypeAndShape': 65, 'CreateCpuMemoryInfo': 69, 'ReleaseStatus': 93,
         'ReleaseSession': 95, 'ReleaseValue': 96, 'ReleaseTensorTypeAndShapeInfo': 99, 'ReleaseSessionOptions': 100}
SHAPES = {'GetErrorMessage': (ctypes.c_char_p, V), 'CreateEnv': (V, ctypes.c_int, ctypes.c_char_p, P(V)), 'DisableTelemetryEvents': (V, V),
          'CreateSessionFromArray': (V, V, ctypes.c_char_p, S, V, P(V)),
          'Run': (V, V, V, P(ctypes.c_char_p), P(V), S, P(ctypes.c_char_p), S, P(V)), 'CreateSessionOptions': (V, P(V)),
          'DisableMemPattern': (V, V), 'SetIntraOpNumThreads': (V, V, ctypes.c_int),
          'CreateTensorWithDataAsOrtValue': (V, V, V, S, P(ctypes.c_int64), S, ctypes.c_int, P(V)), 'GetTensorMutableData': (V, V, P(V)),
          'GetDimensionsCount': (V, V, P(S)), 'GetDimensions': (V, V, P(ctypes.c_int64), S), 'GetTensorTypeAndShape': (V, V, P(V)),
          'CreateCpuMemoryInfo': (V, ctypes.c_int, ctypes.c_int, P(V))}


class EngineError(Exception):
    pass


class Windows(object):
    """The functions of the engine. Kept for the whole program: the engine must not be closed and opened again."""
    _it = None

    def __new__(cls):
        if cls._it is None:
            me = object.__new__(cls)
            folder = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
            try:
                me.dll = ctypes.WinDLL(os.path.join(folder, 'onnxruntime.dll'))
                me.dll.OrtGetApiBase.restype = P(P(V))
                base = me.dll.OrtGetApiBase()
            except (OSError, AttributeError):
                raise EngineError('Windows has no AI engine')
            table = ctypes.CFUNCTYPE(V, ctypes.c_uint32)(ctypes.cast(base, P(V))[0])(1)
            if not table:
                raise EngineError('the AI engine of Windows is too new or too old')
            table = ctypes.cast(table, P(V))
            for name, k in CALLS.items():
                shape = SHAPES.get(name, (None, V))
                setattr(me, name, ctypes.CFUNCTYPE(*shape)(table[k]))
            me.env, me.memory = V(), V()
            me.do(me.CreateEnv(3, b'fpa', ctypes.byref(me.env)))
            me.do(me.DisableTelemetryEvents(me.env))
            me.do(me.CreateCpuMemoryInfo(1, 0, ctypes.byref(me.memory)))
            cls._it = me
        return cls._it

    def do(self, status):
        if status:
            text = self.GetErrorMessage(status).decode('utf-8', 'replace')
            self.ReleaseStatus(status)
            raise EngineError(text)


class Session(object):
    """The model on one device: the number of a graphics card, or None for the processor."""

    def __init__(self, model, card=None, threads=0):
        self.win, self.card, self.it, options = Windows(), card, V(), V()
        w = self.win
        w.do(w.CreateSessionOptions(ctypes.byref(options)))
        try:
            if card is None:
                w.do(w.SetIntraOpNumThreads(options, threads))
            else:
                w.do(w.DisableMemPattern(options))
                add = w.dll.OrtSessionOptionsAppendExecutionProvider_DML
                add.restype, add.argtypes = V, (V, ctypes.c_int)
                w.do(add(options, card))
            w.do(w.CreateSessionFromArray(w.env, model, len(model), options, ctypes.byref(self.it)))
        except (AttributeError, OSError) as e:
            raise EngineError(str(e))
        finally:
            w.ReleaseSessionOptions(options)

    def run(self, **inputs):
        """The only output of the model for named float arrays."""
        w, held, values = self.win, [], (V * len(inputs))()
        names = (ctypes.c_char_p * len(inputs))(*[n.encode() for n in inputs])
        out, info, n, data = V(), V(), S(), V()
        try:
            for i, a in enumerate(inputs.values()):
                a = np.ascontiguousarray(a, dtype=np.float32)
                held.append(a)
                shape = (ctypes.c_int64 * a.ndim)(*a.shape)
                one = V()
                w.do(w.CreateTensorWithDataAsOrtValue(w.memory, a.ctypes.data, a.nbytes, shape, a.ndim, 1, ctypes.byref(one)))
                values[i] = one.value
            w.do(w.Run(self.it, None, names, values, len(inputs), (ctypes.c_char_p * 1)(b'out'), 1, ctypes.byref(out)))
            w.do(w.GetTensorTypeAndShape(out, ctypes.byref(info)))
            w.do(w.GetDimensionsCount(info, ctypes.byref(n)))
            shape = (ctypes.c_int64 * n.value)()
            w.do(w.GetDimensions(info, shape, n.value))
            w.do(w.GetTensorMutableData(out, ctypes.byref(data)))
            many = int(np.prod(shape[:]))
            return np.ctypeslib.as_array(ctypes.cast(data, P(ctypes.c_float)), (many,)).reshape(shape[:]).copy()
        finally:
            for v in list(values) + [out.value]:
                if v:
                    w.ReleaseValue(v)
            if info:
                w.ReleaseTensorTypeAndShapeInfo(info)

    def close(self):
        if self.it:
            self.win.ReleaseSession(self.it)
            self.it = V()


# ---------------------------------------------------------------- which device

class _Card(ctypes.Structure):
    _fields_ = [('name', ctypes.c_wchar * 128), ('vendor', ctypes.c_uint), ('device', ctypes.c_uint), ('system', ctypes.c_uint),
                ('revision', ctypes.c_uint), ('memory', S), ('reserved', S), ('shared', S), ('luid', ctypes.c_longlong),
                ('flags', ctypes.c_uint)]


def cards():
    """(memory of its own in bytes, number, name) of every graphics card, the largest first."""
    out = []
    try:
        dll = ctypes.WinDLL(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'dxgi.dll'))
        guid = (ctypes.c_ubyte * 16)(0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87)
        factory = V()
        dll.CreateDXGIFactory1.argtypes = [V, P(V)]
        if dll.CreateDXGIFactory1(guid, ctypes.byref(factory)) != 0:
            return out
        call = lambda it, place, *kinds: ctypes.WINFUNCTYPE(ctypes.c_long, V, *kinds)(ctypes.cast(ctypes.cast(it, P(V))[0], P(V))[place])
        for number in range(16):
            card, about = V(), _Card()
            if call(factory, 12, ctypes.c_uint, P(V))(factory, number, ctypes.byref(card)) != 0:       # EnumAdapters1
                break
            if call(card, 10, P(_Card))(card, ctypes.byref(about)) == 0 and not about.flags & 2:        # GetDesc1; 2: a software card
                out.append((about.memory, number, about.name))
            call(card, 2)(card)                                                                         # Release
        call(factory, 2)(factory)
    except (OSError, AttributeError):
        pass
    return sorted(out, key=lambda c: -c[0])


ENOUGH = 3 << 30            # bytes of memory a graphics card needs for this work


class Model(object):
    """The same answers as vision.Model, from the engine of Windows."""

    def __init__(self, weights, card=None, threads=0):
        self.model, self.threads = onnx(weights), threads
        self.session = Session(self.model, card, threads)

    def run(self, images, usable, groups=None):
        many = groups or [range(len(images))]
        use = np.zeros((len(many), len(images)) + (1,) + images.shape[2:], np.float32)
        for k, g in enumerate(many):
            use[k, list(g), 0] = usable[list(g)]
        try:
            out = self.session.run(x=images, use=use)
        except EngineError:
            if self.session.card is None:
                raise
            self.session.close()                        # another program took the memory of the card
            self.session = Session(self.model, None, self.threads)
            out = self.session.run(x=images, use=use)
        out = [(1 / (1 + np.exp(-np.clip(o[0], -30, 30))), np.expm1(np.clip(o[1], 0, 7))) for o in out]
        return out if groups else out[0]

    @property
    def device(self):
        return 'processor' if self.session.card is None else 'graphics card'

    def close(self):
        """Gives the memory back. ArcGIS Pro stays open after a run and needs the graphics card itself."""
        self.session.close()


def best(path=vision.FILE, wanted=None):
    """The fastest way to run the model here that gives the right answers.

    `wanted` (or the environment variable FPA_ENGINE) can ask for one: card, processor or numpy.
    """
    wanted = wanted or os.environ.get('FPA_ENGINE', '').strip().lower()
    slow = vision.Model(path)
    if wanted == 'numpy':
        return slow
    side = np.arange(32, dtype=np.float32)
    images = np.stack([np.sin(side[:, None] * (k + 1) / 7 + side * (t + 2) / 9) * 1.5 for t in range(2) for k in range(8)])
    images = images.reshape(2, 8, 32, 32).astype(np.float32)
    usable = np.ones((2, 32, 32), dtype=bool)
    usable[1, :9] = False
    images *= usable[:, None]
    right = slow.run(images, usable, [[0], [0, 1]])
    for card in ([number for memory, number, _ in cards() if memory >= ENOUGH][:1] if wanted != 'processor' else []) + [None]:
        try:
            quick = Model(slow.w, card)
            got = quick.run(images, usable, [[0], [0, 1]])
            if quick.session.card == card and all(np.abs(a[0] - b[0]).max() < 0.01 and np.abs(np.log1p(np.maximum(a[1], 0)) - np.log1p(
                    np.maximum(b[1], 0))).max() < 0.03 for a, b in zip(got, right)):
                slow.close()
                return quick
            quick.close()
        except (EngineError, OSError, ValueError):
            continue
    return slow


@contextmanager
def opened(net=None):
    """`net`, or the fastest model for as long as it is needed."""
    own = None if net else best()
    try:
        yield net or own
    finally:
        if own:
            own.close()
