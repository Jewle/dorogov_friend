"""Ранговые матрицы и компактная топология нерегулярных ядерных сетей."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_array, csc_array, csr_array, sparray, spmatrix

from .topology import IntVector, _integer, _radices

type RankMatrix = ArrayLike | sparray | spmatrix
type _Fields = tuple[tuple[int, ...], ...]


@dataclass(frozen=True, init=False)
class KernelLayer:
    """Размерности ядер одного слоя, аналог MATLAB-структуры Layers(m).

    Аргументы:
        fP: Положительные размерности рецепторных полей ядер.
        fG: Положительные размерности аксоновых полей тех же ядер.

    Оба вектора непусты и имеют одинаковую длину. Копии данных хранятся
    как неизменяемые кортежи; номера ядер начинаются с нуля.
    """

    fP: tuple[int, ...]
    fG: tuple[int, ...]

    def __init__(self, fP: IntVector, fG: IntVector) -> None:
        p, g = _radices(fP, "fP"), _radices(fG, "fG")
        if not p or len(p) != len(g):
            raise ValueError("fP and fG must have the same nonzero length")
        object.__setattr__(self, "fP", p)
        object.__setattr__(self, "fG", g)


@dataclass(frozen=True)
class _LayerContacts:
    """Адреса контактов в порядке номеров ядер и их локальных портов."""

    inputs: _Fields
    outputs: _Fields


def _rank_csc(matrix: RankMatrix) -> csc_array:
    """Проверить ранги до суммирования повторных разреженных координат."""
    ranks = coo_array(matrix, copy=True)
    if ranks.ndim != 2:
        raise ValueError("Each rank matrix must be two-dimensional")
    values = ranks.data
    if (
        values.dtype.kind not in "iuf"
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
        or np.any(values != np.floor(values))
    ):
        raise ValueError("Rank matrices must contain nonnegative integer ranks")
    ranks.data = values.astype(np.int64)
    result = ranks.tocsc()
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result


def SparseRangMatrix2VectorRangMatrix(Rs: Sequence[RankMatrix]) -> list[NDArray]:
    """Развернуть ранговые матрицы по столбцам в векторы связей.

    Аргументы:
        Rs: Плотные или разреженные матрицы. Строка задаёт исходное ядро,
            столбец — целевое, значение — неотрицательный целый ранг связи.

    Возвращает:
        Список одномерных целочисленных массивов: номер исходного ядра
        повторяется по рангу связи, столбцы обходятся слева направо,
        строки внутри столбца — сверху вниз. Нумерация начинается с нуля.
        Нулевая матрица даёт пустой вектор. Исходные матрицы не изменяются.

    Границы столбцов в векторе не сохраняются: их задаёт fP следующего слоя.
    """
    vectors = []
    for matrix in Rs:
        ranks = _rank_csc(matrix)
        vectors.append(np.repeat(ranks.indices, ranks.data).astype(np.int64))
    return vectors


def _connection_vector(values: IntVector) -> NDArray:
    """Проверить номера исходных ядер без неявного усечения чисел."""
    vector = np.array([_integer(value, "R digit") for value in values], dtype=np.int64)
    if np.any(vector < 0):
        raise ValueError("R must contain nonnegative source kernel indices")
    return vector


def Find_Adjacent_Topology(Rm: IntVector) -> tuple[NDArray, NDArray]:
    """Построить адреса смежных полей по вектору связей.

    Аргументы:
        Rm: Номера исходных ядер от нуля, по контактам целевых ядер.

    Возвращает:
        V, U: адреса аксонов предыдущего и рецепторов следующего слоя.
        U имеет естественный порядок, V стабильно сгруппирован по Rm.
        Оба массива — перестановки диапазона [0, len(Rm)).
    """
    vector = _connection_vector(Rm)
    return np.argsort(vector, kind="stable"), np.arange(vector.size)


def _split_fields(addresses: NDArray, sizes: tuple[int, ...]) -> _Fields:
    """Разбить адреса на поля ядер, сохраняя локальный порядок контактов."""
    offset, fields = 0, []
    for size in sizes:
        fields.append(tuple(int(value) for value in addresses[offset : offset + size]))
        offset += size
    return tuple(fields)


def _network_contacts(
    Layers: Sequence[KernelLayer], R: Sequence[IntVector]
) -> list[_LayerContacts]:
    """Проверить сохранение контактов и построить компактные межслойные поля."""
    if not Layers or any(not isinstance(layer, KernelLayer) for layer in Layers):
        raise ValueError("Layers must be a nonempty sequence of KernelLayer objects")
    if len(R) != len(Layers) - 1:
        raise ValueError("R must contain one vector per interlayer transition")
    inputs = [np.arange(sum(Layers[0].fP))]
    outputs = []
    for m, values in enumerate(R):
        vector = _connection_vector(values)
        expected = Layers[m].fG
        if vector.size != sum(expected) or vector.size != sum(Layers[m + 1].fP):
            raise ValueError(f"Transition {m} has inconsistent contact counts")
        if np.any(vector >= len(expected)):
            raise ValueError(f"Transition {m} refers to a nonexistent source kernel")
        if not np.array_equal(np.bincount(vector, minlength=len(expected)), expected):
            raise ValueError(f"Transition {m} does not match source kernel fields fG")
        V, U = Find_Adjacent_Topology(vector)
        outputs.append(V)
        inputs.append(U)
    outputs.append(np.arange(sum(Layers[-1].fG)))
    return [
        _LayerContacts(_split_fields(U, layer.fP), _split_fields(V, layer.fG))
        for layer, U, V in zip(Layers, inputs, outputs, strict=True)
    ]


def _topology_matrix(layer: _LayerContacts) -> csr_array:
    """Записать полные прямоугольники ядер, не создавая плотную матрицу."""
    rows, columns, labels = [], [], []
    for z, (inputs, outputs) in enumerate(
        zip(layer.inputs, layer.outputs, strict=True)
    ):
        size = len(inputs) * len(outputs)
        rows.append(np.repeat(inputs, len(outputs)))
        columns.append(np.tile(outputs, len(inputs)))
        # Ноль зарезервирован для отсутствия связи, включая разреженное хранение.
        labels.append(np.full(size, z + 1, dtype=np.int64))
    shape = (sum(map(len, layer.inputs)), sum(map(len, layer.outputs)))
    return csr_array(
        (np.concatenate(labels), (np.concatenate(rows), np.concatenate(columns))),
        shape=shape,
    )


def BuildTopology_KernelNetwork(
    Layers: Sequence[KernelLayer], R: Sequence[IntVector]
) -> list[csr_array]:
    """Построить топологические матрицы по структуре нерегулярной сети.

    Аргументы:
        Layers: Размерности fP и fG всех ядер по слоям.
        R: Векторы связей от SparseRangMatrix2VectorRangMatrix, по одному
            на межслойный переход; номера исходных ядер начинаются с нуля.

    Возвращает:
        Разреженные CSR-матрицы [рецептор, аксон]. Ноль означает отсутствие
        связи, значение Z + 1 — принадлежность ядру с Python-номером Z.
        Терминальные поля упорядочены по ядрам, затем по локальным контактам.

    Исключения:
        ValueError: Некорректные размеры полей, число переходов, номера ядер
            или число повторений исходного ядра не совпадает с его fG.
    """
    return [_topology_matrix(layer) for layer in _network_contacts(Layers, R)]
