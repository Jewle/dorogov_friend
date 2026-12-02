"""Послойное быстрое линейное преобразование с функциями топологии Дорогова."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .extensions import _regular_layers
from .structure import (
    KernelLayer,
    _LayerContacts,
    _network_contacts,
)
from .topology import IntVector, TopologyFunction, _dimensions


def _numeric_array(value: ArrayLike, name: str) -> NDArray:
    """Отклонить нечисловые массивы до начала преобразования."""
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")
    return array


def Execute_1D_Fast_Transform(
    K: Sequence[Sequence[ArrayLike]] | NDArray,
    F: ArrayLike,
    P: IntVector,
    G: IntVector,
    Topology: TopologyFunction,
    *,
    R: IntVector | None = None,
    A: IntVector | None = None,
) -> NDArray:
    """Выполнить линейное преобразование компактной регулярной сети.

    Аргументы:
        K: Ядра K[m][Z][um, vm], слои нумеруются от нуля. В каждом слое
            находится prod(G[:m]) * prod(P[m + 1:]) ядер размерности
            (P[m] * R[m], G[m] * R[m + 1]).
            Вложенный список позволяет задавать слои разных размерностей.
        F: Одномерный числовой входной массив длины prod(P) * R[0].
        P: Положительные входные основания, по одному на слой.
        G: Положительные выходные основания, по одному на слой.
        Topology: Функция, принимающая номер слоя от нуля и возвращающая
            Tu, Tv, Tz, Ui, Vi. Топология должна быть компактной: слово
            аксонового поля предыдущего слоя совпадает со словом
            рецепторного поля следующего слоя.
        R: L + 1 положительных рангов границ; без аргумента все равны 1.
        A: L + 1 позиций расширения от 0 до L; без аргумента равны L.
            Локальные контакты ядра упорядочены как um + P[m] * eu
            и vm + G[m] * ev, независимо от глобальной позиции A.

    Возвращает:
        Новый массив длины prod(G) * R[-1] с точностью не ниже двойной.
        Комплексные входные данные или веса дают комплексный результат.
        Веса умножаются непосредственно, без комплексного сопряжения.

    Исключения:
        ValueError: Размерности, количество или формы ядер не согласованы
            либо топология требует не предусмотренной здесь межслойной
            перестановки.
    """
    p, g = _dimensions(P, G)
    layers = _regular_layers(p, g, Topology, R, A, compact=True)
    return _execute_layers(K, F, layers)


def _execute_layers(
    K: Sequence[Sequence[ArrayLike]] | NDArray,
    F: ArrayLike,
    layers: Sequence[_LayerContacts],
) -> NDArray:
    """Вычислить ядра по готовым адресам, не материализуя матрицу всей сети."""
    if len(K) != len(layers):
        raise ValueError("K must contain exactly one kernel collection per layer")
    source = _numeric_array(F, "F")
    size = sum(map(len, layers[0].inputs))
    if source.ndim != 1 or source.size != size:
        raise ValueError(f"F must be a one-dimensional vector of length {size}")
    kernels = [[_numeric_array(W, "K kernel") for W in layer] for layer in K]
    dtype = np.result_type(
        source.dtype, np.float64, *(W.dtype for layer in kernels for W in layer)
    )
    S1 = source.astype(dtype, copy=True)
    for m, (Wm, layer) in enumerate(zip(kernels, layers, strict=True)):
        kernel_count = len(layer.inputs)
        if len(Wm) != kernel_count:
            raise ValueError(f"Layer {m} must contain {kernel_count} kernels")
        S2 = np.zeros(sum(map(len, layer.outputs)), dtype=dtype)
        for Z, (W, inputs, outputs) in enumerate(
            zip(Wm, layer.inputs, layer.outputs, strict=True)
        ):
            shape = (len(inputs), len(outputs))
            if W.shape != shape:
                raise ValueError(f"Kernel {Z} in layer {m} must have shape {shape}")
            S2[list(outputs)] = S1[list(inputs)] @ W.astype(dtype, copy=False)
        S1 = S2
    return S1


def Execute_KernelNetwork(
    K: Sequence[Sequence[ArrayLike]] | NDArray,
    F: ArrayLike,
    Layers: Sequence[KernelLayer],
    R: Sequence[IntVector],
) -> NDArray:
    """Выполнить линейное преобразование нерегулярной ядерной сети.

    Аргументы:
        K: Матрицы K[m][Z] формы (Layers[m].fP[Z], Layers[m].fG[Z]).
        F: Одномерный числовой вход длины sum(Layers[0].fP).
        Layers: Размерности ядер по слоям.
        R: Векторы связей с номерами исходных ядер от нуля, как в
            BuildTopology_KernelNetwork.

    Возвращает:
        Вектор длины sum(Layers[-1].fG), с точностью не ниже float64/complex128.
        Веса не сопрягаются, исходные данные не изменяются. Нелинейные
        активации и обучение в этот исполнитель не входят.
    """
    return _execute_layers(K, F, _network_contacts(Layers, R))
