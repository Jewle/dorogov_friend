"""Независимые проверки адресации и суммирования путей расширенной сети."""

from itertools import product
from math import prod

import numpy as np
import pytest

from ffn import (
    Add_Topological_Extension,
    Build_Topological_Sequence,
    Cooley_Tukey_in_time_Topology,
    Execute_1D_Fast_Transform,
    Get_ExtTopologyMatrix,
    Get_Free_Degrees_RegularNet,
    Get_KernelExt_Receptor_Axon_Value,
    Get_TopologyMatrix,
    GetExtTopologyWord_Value,
    SelectTopologyInd,
    get_number_of_nodes_in_Layers,
)

TOPOLOGY = Cooley_Tukey_in_time_Topology


def _digits(number, bases):
    digits = []
    for base in bases:
        number, digit = divmod(number, base)
        digits.append(digit)
    return digits


def _address(digits, bases):
    value, stride = 0, 1
    for digit, base in zip(digits, bases, strict=True):
        value += digit * stride
        stride *= base
    return value


def _extended(digits, bases, extension, rank, position):
    return _address(
        [*digits[:position], extension, *digits[position:]],
        [*bases[:position], rank, *bases[position:]],
    )


@pytest.mark.parametrize("position", range(4))
def test_extended_word_all_positions_and_numpy_float_labels(position):
    word = [3, -1, 2]
    u, v, P, G = [1, 2, 3], [4, 1, 2], [2, 3, 4], [5, 2, 3]
    extended = np.array([*word[:position], np.nan, *word[position:]])
    for extension in range(3):
        assert GetExtTopologyWord_Value(
            u, v, extension, P, G, 3, extended
        ) == _extended([3, 4, 2], [4, 5, 3], extension, 3, position)
    assert GetExtTopologyWord_Value(u, v, 2, P, G, 3, [np.nan]) == 2


def test_insert_copies_and_uses_zero_based_positions():
    Tu, Tv = [1, 2], [-1, 2]
    a, b = Add_Topological_Extension(Tu, Tv, 0, [0, 2, 1])
    assert np.isnan(a[0]) and a[1:] == Tu
    assert b[:2] == Tv and np.isnan(b[2])
    assert Tu == [1, 2] and Tv == [-1, 2]


@pytest.mark.parametrize("A", list(product(range(3), repeat=3)))
def test_kernel_addresses_and_matrices_against_integer_arithmetic(A):
    P, G, R = [2, 3], [3, 2], [2, 3, 2]
    matrices = Get_ExtTopologyMatrix(P, G, TOPOLOGY, R, A)
    references = [np.zeros(matrix.shape, dtype=int) for matrix in matrices]
    for U, V in product(range(prod(P)), range(prod(G))):
        u, v = _digits(U, P), _digits(V, G)
        for m in range(2):
            z = _address(v[:m] + u[m + 1 :], G[:m] + P[m + 1 :])
            for eu, ev in product(range(R[m]), range(R[m + 1])):
                source = _extended(v[:m] + u[m:], G[:m] + P[m:], eu, R[m], A[m])
                target = _extended(
                    v[: m + 1] + u[m + 1 :],
                    G[: m + 1] + P[m + 1 :],
                    ev,
                    R[m + 1],
                    A[m + 1],
                )
                assert Get_KernelExt_Receptor_Axon_Value(
                    u, v, eu, ev, P, G, m, TOPOLOGY, R, A
                ) == (z, source, target)
                references[m][source, target] = z + 1
    for actual, expected in zip(matrices, references, strict=True):
        np.testing.assert_array_equal(actual.toarray(), expected)
        assert actual.format == "csr"


def _path_matrix(K, P, G, R, A, reverse=False):
    """Перебрать полные пути, не повторяя послойный алгоритм исполнителя."""
    matrix = np.zeros((prod(P) * R[0], prod(G) * R[-1]), dtype=complex)
    for U, V in product(range(prod(P)), range(prod(G))):
        u, v = _digits(U, P), _digits(V, G)
        for extensions in product(*(range(rank) for rank in R)):
            weight = 1
            for m in range(len(P)):
                z = V % prod(G[:m]) + prod(G[:m]) * (U // prod(P[: m + 1]))
                if reverse:
                    z = _address((v[:m] + u[m + 1 :])[::-1], (G[:m] + P[m + 1 :])[::-1])
                weight *= K[m][z][
                    u[m] + P[m] * extensions[m], v[m] + G[m] * extensions[m + 1]
                ]
            step = -1 if reverse else 1
            source = _extended(u[::step], P[::step], extensions[0], R[0], A[0])
            target = _extended(v[::step], G[::step], extensions[-1], R[-1], A[-1])
            matrix[source, target] += weight
    return matrix


def _reversed_topology(P, G, m):
    Tu, Tv, Tz, Ui, Vi = TOPOLOGY(P, G, m)
    return Tu[::-1], Tv[::-1], Tz[::-1], Ui, Vi


@pytest.mark.parametrize(
    ("P", "G", "R", "A"),
    [
        ([2], [3], [2, 3], [0, 1]),
        ([2, 3], [3, 1], [2, 3, 2], [0, 1, 2]),
        ([2, 1, 2], [1, 2, 2], [2, 3, 2, 3], [3, 1, 0, 2]),
    ],
)
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_transform_against_independent_sum_of_all_paths(
    P, G, R, A, complex_values, reverse
):
    rng = np.random.default_rng(10)
    kernels = []
    for m in range(len(P)):
        layer = []
        for _ in range(prod(G[:m]) * prod(P[m + 1 :])):
            W = rng.normal(size=(P[m] * R[m], G[m] * R[m + 1]))
            if complex_values:
                W = W + 1j * rng.normal(size=W.shape)
            layer.append(W)
        kernels.append(layer)
    source = rng.normal(size=prod(P) * R[0])
    if complex_values:
        source = source + 1j * rng.normal(size=source.shape)
    before = source.copy()
    weights_before = [[W.copy() for W in layer] for layer in kernels]
    topology = _reversed_topology if reverse else TOPOLOGY
    result = Execute_1D_Fast_Transform(kernels, source, P, G, topology, R=R, A=A)
    np.testing.assert_allclose(
        result, source @ _path_matrix(kernels, P, G, R, A, reverse), atol=1e-11
    )
    np.testing.assert_array_equal(source, before)
    for layer, original in zip(kernels, weights_before, strict=True):
        for W, original_W in zip(layer, original, strict=True):
            np.testing.assert_array_equal(W, original_W)
    assert np.iscomplexobj(result) == complex_values


def test_rank_one_and_default_extension_position_preserve_old_transform():
    P, G = [2, 3], [3, 2]
    K = [[np.arange(6).reshape(2, 3)] * 3, [np.arange(6).reshape(3, 2)] * 3]
    F = np.arange(6)
    expected = Execute_1D_Fast_Transform(K, F, P, G, TOPOLOGY)
    actual = Execute_1D_Fast_Transform(K, F, P, G, TOPOLOGY, R=[1, 1, 1], A=[0, 2, 1])
    np.testing.assert_array_equal(actual, expected)
    for plain, extended in zip(
        Get_TopologyMatrix(P, G, TOPOLOGY),
        Get_ExtTopologyMatrix(P, G, TOPOLOGY, [1, 1, 1], [0, 2, 1]),
        strict=True,
    ):
        np.testing.assert_array_equal(plain.toarray(), extended.toarray())
    actual = Execute_1D_Fast_Transform(
        [[np.ones((4, 6))]], [1] * 4, [2], [3], TOPOLOGY, R=[2, 2]
    )
    np.testing.assert_array_equal(actual, [4] * 6)


def test_statistics_use_literal_source_formula():
    assert get_number_of_nodes_in_Layers([2, 3, 4], [5, 2, 3]) == [12, 20, 10]
    sf, efficiency = Get_Free_Degrees_RegularNet([2, 3], [3, 2], [2, 4, 3])
    assert sf == 342
    assert efficiency == pytest.approx(0.6)
    assert Get_Free_Degrees_RegularNet([2], [3], [2, 3]) == (36, 1.0)


def test_topological_sequence_and_selector():
    words = Build_Topological_Sequence([2, 3, 4], [5, 2, 3], TOPOLOGY)
    assert words[0] == [[1, 2, 3], [-1, 2, 3], [-1, -2, 3]]
    assert words[1] == [[-1, 2, 3], [-1, -2, 3], [-1, -2, -3]]
    assert words[2] == [[2, 3], [-1, 3], [-1, -2]]
    assert words[3] == [[-2, -3], [-3], []]
    assert words[4] == [[-1], [-1, -2], [-1, -2, -3]]
    assert words[5] == [[1, 2, 3], [2, 3], [3]]
    assert SelectTopologyInd(1) is TOPOLOGY
    for index in range(2, 18):
        with pytest.raises(NotImplementedError, match="not supplied"):
            SelectTopologyInd(index)


@pytest.mark.parametrize("index", [0, 18, 1.0, True])
def test_invalid_topology_identifier(index):
    with pytest.raises(ValueError):
        SelectTopologyInd(index)


@pytest.mark.parametrize(
    "word",
    [
        [1],
        [np.nan, np.nan],
        [0, np.nan],
        [2, np.nan],
        [1, 1, np.nan],
        [1.2, np.nan],
        [np.inf, np.nan],
        [True, np.nan],
    ],
)
def test_invalid_extended_words(word):
    with pytest.raises(ValueError):
        GetExtTopologyWord_Value([0], [0], 0, [2], [2], 2, word)


@pytest.mark.parametrize("R", [[], [1], [1, 0], [1, -1], [1, 1.5], [True, 1]])
def test_invalid_ranks(R):
    with pytest.raises(ValueError):
        Get_ExtTopologyMatrix([2], [3], TOPOLOGY, R, [0, 1])


@pytest.mark.parametrize("A", [[], [0], [0, 2], [-1, 0], [1.0, 0], [False, 0]])
def test_invalid_positions(A):
    with pytest.raises(ValueError):
        Add_Topological_Extension([1], [-1], 0, A)


@pytest.mark.parametrize("extension", [-1, 2, 0.5, True])
def test_invalid_extension_values(extension):
    with pytest.raises(ValueError):
        GetExtTopologyWord_Value([0], [0], extension, [2], [3], 2, [np.nan, 1])
