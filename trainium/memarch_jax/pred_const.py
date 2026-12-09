"""Статичні булеві маски (numpy, прапорці RBM/RNC) як u8-константа + optimization_barrier + (≠ 0) замість pred-константи.

Причина (22.11, NCC_EMOD021 на txt.trunk_h / txt.trunk / ev.trunk з --fast_all): плагін PJRT neuron (libneuronpjrt,
новий MLIR) друкує модуль canonical_module текстом StableHLO, де велика неоднорідна константа tensor<...xi1> записана
hex-рядком по 1 байту на елемент; парсер neuronx-cc (hlo2penguin, старіший MLIR) чекає для i1 інший розмір буфера і
падає: «elements hex data size is invalid for provided type: 'tensor<512x2560xi1>'». Малі (≤100 елементів, друкуються
списком) і однорідні (splat) pred-константи розбираються нормально.

u8-константа друкується однаково в обох версіях. Бар'єр потрібен, бо інакше XLA у плагіні згортає compare(u8-const, 0)
назад у pred-константу (перевірено). Значення маски побітово ті самі; без RBM/RNC обробник не ставиться взагалі."""
import numpy as np

_INSTALLED = False
_MIN = 101          # з якого розміру MLIR друкує DenseElementsAttr hex-рядком (менші — списком true/false)


def _active():
    """Обробник діє лише при RNC/RBM під час трасування (perf_diag: набір без прискорень у тому самому процесі)."""
    import os
    return os.environ.get("RNC", "0") == "1" or os.environ.get("RBM", "0") == "1"


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from jax._src import literals
    from jax._src.interpreters import mlir
    from jax._src.lib.mlir.dialects import hlo
    from jax._src.lib.mlir import ir

    orig = mlir.get_constant_handler(np.ndarray)

    def _u8_pred(v):
        c = hlo.constant(mlir._numpy_array_attribute(np.ascontiguousarray(v, dtype=np.uint8)))
        b = hlo.OptimizationBarrierOp([c]).results[0]
        z = hlo.constant(mlir._numpy_array_attribute(np.zeros(v.shape, np.uint8)))
        return hlo.compare(b, z, hlo.ComparisonDirectionAttr.get("NE"), compare_type=hlo.ComparisonTypeAttr.get("UNSIGNED"))

    def handler(val, aval):
        if (getattr(val, "dtype", None) != np.bool_ or val.size < _MIN or not _active()):
            return orig(val, aval)
        if 0 in val.strides:
            zax = [i for i, s in enumerate(val.strides) if s == 0]
            oax = [i for i, s in enumerate(val.strides) if s != 0]
            col = np.asarray(val[tuple(0 if i in zax else slice(None) for i in range(val.ndim))])
            if col.size < _MIN or col.all() or not col.any():
                return orig(val, aval)
            return hlo.broadcast_in_dim(ir.RankedTensorType.get(val.shape, ir.IntegerType.get_signless(1)),
                                        _u8_pred(col), mlir.dense_int_array(oax))
        v = np.asarray(val)
        if v.all() or not v.any():
            return orig(val, aval)
        return _u8_pred(v)

    mlir.register_constant_handler(np.ndarray, handler)
    mlir.register_constant_handler(literals.TypedNdArray, handler)
    _INSTALLED = True
