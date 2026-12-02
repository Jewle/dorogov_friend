"""Контракты ранговых структур и численные примеры из теории от 10.11.26."""

import numpy as np
import pytest
from scipy.sparse import coo_array, csc_matrix, csr_array

from ffn import (
    BuildTopology_KernelNetwork,
    Execute_KernelNetwork,
    Find_Adjacent_Topology,
    KernelLayer,
    SparseRangMatrix2VectorRangMatrix,
)


def _theory_network():
    # Поля согласованы с матрицами и формулой (1), а не с опечатками рисунка 4.
    layers = [
        KernelLayer([2, 3], [2, 3]),
        KernelLayer([1, 2, 2], [2, 2, 2]),
        KernelLayer([1, 3, 2], [2, 2, 2]),
    ]
    ranks = [
        np.array([[1, 0, 1], [0, 2, 1]]),
        np.array([[1, 0, 1], [0, 2, 0], [0, 1, 1]]),
    ]
    vectors = SparseRangMatrix2VectorRangMatrix(ranks)
    return layers, ranks, vectors


def test_theory_rank_vector_and_adjacent_fields():
    _, _, vectors = _theory_network()
    np.testing.assert_array_equal(vectors[0], [0, 1, 1, 0, 1])
    np.testing.assert_array_equal(vectors[1], [0, 1, 1, 2, 0, 2])
    V, U = Find_Adjacent_Topology(vectors[0])
    np.testing.assert_array_equal(V, [0, 3, 1, 2, 4])
    np.testing.assert_array_equal(U, [0, 1, 2, 3, 4])


@pytest.mark.parametrize("factory", [np.array, csr_array, csc_matrix])
def test_dense_and_sparse_rank_formats_include_empty_columns(factory):
    ranks = factory([[0, 2, 0, 1, 0], [0, 0, 0, 3, 0]])
    actual = SparseRangMatrix2VectorRangMatrix([ranks])[0]
    np.testing.assert_array_equal(actual, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(
        ranks if isinstance(ranks, np.ndarray) else ranks.toarray(),
        [[0, 2, 0, 1, 0], [0, 0, 0, 3, 0]],
    )


def test_sparse_duplicates_zeros_and_input_preservation():
    ranks = coo_array(
        ([1.0, 2.0, 0.0, 2.0], ([1, 1, 0, 0], [1, 1, 0, 1])), shape=(2, 3)
    )
    original = ranks.data.copy()
    result = SparseRangMatrix2VectorRangMatrix([ranks])[0]
    np.testing.assert_array_equal(result, [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(ranks.data, original)
    assert ranks.nnz == 4
    for empty in [csr_array((2, 3)), np.zeros((0, 2)), np.zeros((2, 0))]:
        assert SparseRangMatrix2VectorRangMatrix([empty])[0].size == 0
    V, U = Find_Adjacent_Topology([])
    assert V.size == U.size == 0


def _theory_fields():
    return [
        ([[0, 1], [2, 3, 4]], [[0, 3], [1, 2, 4]]),
        ([[0], [1, 2], [3, 4]], [[0, 4], [1, 2], [3, 5]]),
        ([[0], [1, 2, 3], [4, 5]], [[0, 1], [2, 3], [4, 5]]),
    ]


def test_topological_matrices_against_explicit_theory_fields():
    layers, ranks, vectors = _theory_network()
    topology = BuildTopology_KernelNetwork(layers, vectors)
    for actual, (inputs, outputs) in zip(topology, _theory_fields(), strict=True):
        expected = np.zeros((sum(map(len, inputs)), sum(map(len, outputs))), dtype=int)
        for z, (rows, columns) in enumerate(zip(inputs, outputs, strict=True)):
            expected[np.ix_(rows, columns)] = z + 1
        np.testing.assert_array_equal(actual.toarray(), expected)
    # Пересечение полей соседних ядер восстанавливает каждый ранг связи.
    for m, rank_matrix in enumerate(ranks):
        previous, following = topology[m].toarray(), topology[m + 1].toarray()
        actual = np.zeros_like(rank_matrix)
        for i in range(rank_matrix.shape[0]):
            axons = set(np.flatnonzero(np.any(previous == i + 1, axis=0)))
            for j in range(rank_matrix.shape[1]):
                receptors = set(np.flatnonzero(np.any(following == j + 1, axis=1)))
                actual[i, j] = len(axons & receptors)
        np.testing.assert_array_equal(actual, rank_matrix)


def test_irregular_transform_against_explicit_dense_layers():
    layers, _, vectors = _theory_network()
    rng = np.random.default_rng(42)
    K, matrices = [], []
    for inputs, outputs in _theory_fields():
        dense = np.zeros((sum(map(len, inputs)), sum(map(len, outputs))), dtype=complex)
        layer = []
        for rows, columns in zip(inputs, outputs, strict=True):
            shape = (len(rows), len(columns))
            W = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            dense[np.ix_(rows, columns)] = W
            layer.append(W)
        matrices.append(dense)
        K.append(layer)
    F = rng.normal(size=5) + 1j * rng.normal(size=5)
    expected = F @ matrices[0] @ matrices[1] @ matrices[2]
    original = F.copy()
    actual = Execute_KernelNetwork(K, F, layers, vectors)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(F, original)


def test_single_layer_multiple_rectangular_kernels_and_integer_promotion():
    layers = [KernelLayer([1, 2], [2, 1])]
    topology = BuildTopology_KernelNetwork(layers, [])
    np.testing.assert_array_equal(
        topology[0].toarray(), [[1, 1, 0], [0, 0, 2], [0, 0, 2]]
    )
    result = Execute_KernelNetwork(
        [[[[2**30, 2**30]], [[2**30], [2**30]]]], [2**40] * 3, layers, []
    )
    np.testing.assert_array_equal(result, [float(2**70), float(2**70), float(2**71)])


@pytest.mark.parametrize(
    "ranks",
    [[[-1]], [[1.5]], [[np.nan]], [[np.inf]], [[True]], [[1 + 1j]], [["1"]], [1, 2]],
)
def test_invalid_rank_matrices(ranks):
    with pytest.raises(ValueError):
        SparseRangMatrix2VectorRangMatrix([ranks])


@pytest.mark.parametrize(
    ("p", "g"), [([], []), ([1], []), ([0], [1]), ([1], [1.5]), ([True], [1])]
)
def test_invalid_kernel_fields(p, g):
    with pytest.raises(ValueError):
        KernelLayer(p, g)


@pytest.mark.parametrize(
    "vector",
    [
        [0],
        [0, 1, 2, 0, 1],
        [0, 0, 0, 1, 1],
        [0, 1, -1, 0, 1],
        [0, 1, 1.5, 0, 1],
        [0, 1, True, 0, 1],
    ],
)
def test_inconsistent_connections(vector):
    layers, _, vectors = _theory_network()
    with pytest.raises(ValueError):
        BuildTopology_KernelNetwork(layers, [vector, vectors[1]])


def test_invalid_transition_count_and_target_fields():
    layers, _, vectors = _theory_network()
    with pytest.raises(ValueError, match="one vector"):
        BuildTopology_KernelNetwork(layers, vectors[:1])
    with pytest.raises(ValueError):
        BuildTopology_KernelNetwork([], [])
    layers[1] = KernelLayer([1, 3, 2], [2, 2, 2])
    with pytest.raises(ValueError, match="contact counts"):
        BuildTopology_KernelNetwork(layers, vectors)
