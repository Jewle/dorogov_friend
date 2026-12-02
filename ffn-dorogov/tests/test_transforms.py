"""Сравнение послойного преобразования с независимо вычисленной плотной матрицей."""

from math import prod

import numpy as np
import pytest

from ffn import Cooley_Tukey_in_time_Topology, Execute_1D_Fast_Transform
from ffn.demo import _dit_input_order, _fourier_kernels, main


def _digits(number, bases):
    result = []
    for base in bases:
        number, digit = divmod(number, base)
        result.append(digit)
    return result


def _dense_reference(K, P, G):
    """Вычислить каждый коэффициент как произведение весов единственного пути.

    Эталон не выполняет послойное вычисление и не вызывает рабочие функции
    адресации. Поэтому ошибки прямого и обратного отображений не могут
    взаимно компенсироваться в этой проверке.
    """
    matrix = np.ones((prod(P), prod(G)), dtype=complex)
    for U in range(prod(P)):
        u = _digits(U, P)
        for V in range(prod(G)):
            v = _digits(V, G)
            for m in range(len(P)):
                prefix = prod(G[:m])
                future = U // prod(P[: m + 1])
                Z = V % prefix + prefix * future
                matrix[U, V] *= K[m][Z][u[m], v[m]]
    return matrix


def _random_kernels(P, G, rng, complex_weights=False):
    kernels = []
    for m in range(len(P)):
        layer = []
        for _ in range(prod(G[:m]) * prod(P[m + 1 :])):
            W = rng.normal(size=(P[m], G[m]))
            if complex_weights:
                W = W + 1j * rng.normal(size=W.shape)
            layer.append(W)
        kernels.append(layer)
    return kernels


@pytest.mark.parametrize(
    ("P", "G"),
    [
        ([3], [2]),
        ([2, 3, 2], [3, 2, 4]),
        ([3, 2, 2], [2, 2, 2]),
        ([2, 1, 3], [1, 4, 2]),
        ([2, 3], [4, 1]),
        ([1, 1], [1, 1]),
    ],
)
@pytest.mark.parametrize(
    ("complex_input", "complex_weights"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_transform_against_dense_path_products(P, G, complex_input, complex_weights):
    rng = np.random.default_rng(20261029)
    K = _random_kernels(P, G, rng, complex_weights)
    F = rng.normal(size=prod(P))
    if complex_input:
        F = F + 1j * rng.normal(size=F.shape)
    original_F = F.copy()
    original_K = [[W.copy() for W in layer] for layer in K]
    expected = F @ _dense_reference(K, P, G)
    result = Execute_1D_Fast_Transform(K, F, P, G, Cooley_Tukey_in_time_Topology)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert result.shape == (prod(G),)
    assert np.iscomplexobj(result) == (complex_input or complex_weights)
    np.testing.assert_array_equal(F, original_F)
    for layer, original in zip(K, original_K, strict=True):
        for W, before in zip(layer, original, strict=True):
            np.testing.assert_array_equal(W, before)


def test_one_layer_row_orientation_and_no_conjugation():
    W = np.array([[1 + 2j, 3], [4, 5 - 1j], [6, 7]])
    F = np.array([1 - 1j, 2, 3])
    result = Execute_1D_Fast_Transform(
        [[W]], F, [3], [2], Cooley_Tukey_in_time_Topology
    )
    np.testing.assert_allclose(result, F @ W)


def test_integer_input_is_promoted_before_multiplication():
    W = np.array([[2**30, 0], [2**30, 0]], dtype=np.int64)
    F = np.array([2**40, 2**40], dtype=np.int64)
    result = Execute_1D_Fast_Transform(
        [[W]], F, [2], [2], Cooley_Tukey_in_time_Topology
    )
    np.testing.assert_array_equal(result, [float(2**71), 0.0])


def test_uniform_four_dimensional_kernel_array():
    H = np.array([[1, 1], [1, -1]], dtype=float) / np.sqrt(2)
    K = np.array([[H, H], [H, H]])
    F = np.arange(1, 5, dtype=float)
    result = Execute_1D_Fast_Transform(
        K, F, [2, 2], [2, 2], Cooley_Tukey_in_time_Topology
    )
    np.testing.assert_allclose(result, F @ np.kron(H, H), atol=1e-12)
    np.testing.assert_allclose(np.vdot(result, result), np.vdot(F, F))


@pytest.mark.parametrize("P", [[2], [2, 3], [3, 2], [2, 2, 2], [2, 3, 2]])
def test_fourier_example_against_numpy_fft(P):
    rng = np.random.default_rng(17)
    F = rng.normal(size=prod(P)) + 1j * rng.normal(size=prod(P))
    order = _dit_input_order(P)
    assert sorted(order) == list(range(prod(P)))
    result = Execute_1D_Fast_Transform(
        _fourier_kernels(P), F[order], P, P, Cooley_Tukey_in_time_Topology
    )
    np.testing.assert_allclose(
        result, np.fft.fft(F, norm="ortho"), rtol=1e-12, atol=1e-12
    )


def test_invalid_kernel_collections():
    rng = np.random.default_rng(0)
    for K in ([], [[np.eye(2)]], _random_kernels([2, 2], [2, 2], rng) + [[]]):
        with pytest.raises(ValueError, match="one kernel collection per layer"):
            Execute_1D_Fast_Transform(
                K, np.ones(4), [2, 2], [2, 2], Cooley_Tukey_in_time_Topology
            )


@pytest.mark.parametrize("K", [[[]], [[np.eye(2), np.eye(2)]]])
def test_invalid_kernel_count(K):
    with pytest.raises(ValueError, match="Layer 0 must contain 1 kernels"):
        Execute_1D_Fast_Transform(K, [1, 2], [2], [2], Cooley_Tukey_in_time_Topology)


@pytest.mark.parametrize("W", [np.ones((2, 3)), np.ones(2), np.ones((2, 2, 1))])
def test_invalid_kernel_shape(W):
    with pytest.raises(ValueError, match="Kernel 0 in layer 0 must have shape"):
        Execute_1D_Fast_Transform(
            [[W]], [1, 2], [2], [2], Cooley_Tukey_in_time_Topology
        )


@pytest.mark.parametrize("F", [[], [1], [[1, 2]], np.ones((2, 1)), 1])
def test_invalid_input_shape(F):
    with pytest.raises(ValueError, match="one-dimensional vector of length 2"):
        Execute_1D_Fast_Transform(
            [[np.eye(2)]], F, [2], [2], Cooley_Tukey_in_time_Topology
        )


def test_nonnumeric_values():
    with pytest.raises(ValueError, match="numeric values"):
        Execute_1D_Fast_Transform(
            [[np.eye(2)]], ["a", "b"], [2], [2], Cooley_Tukey_in_time_Topology
        )
    with pytest.raises(ValueError, match="numeric values"):
        Execute_1D_Fast_Transform(
            [[[["a"]]]], [1], [1], [1], Cooley_Tukey_in_time_Topology
        )


def test_noncompact_topology_requires_permutation():
    def noncompact(P, G, m):
        Tu, Tv, Tz, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
        if m == 1:
            Tu = Tu[::-1]
        return Tu, Tv, Tz, Ui, Vi

    with pytest.raises(ValueError, match="interlayer permutation"):
        Execute_1D_Fast_Transform(
            [[np.eye(2)] * 2] * 2, np.ones(4), [2, 2], [2, 2], noncompact
        )


def test_malformed_topology():
    def malformed(P, G, m):
        Tu, Tv, _, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
        return Tu, Tv, [], Ui, Vi

    with pytest.raises(ValueError, match="regular layer"):
        Execute_1D_Fast_Transform(
            [[np.eye(2)] * 2] * 2, np.ones(4), [2, 2], [2, 2], malformed
        )


def test_demonstration(capsys):
    main()
    output = capsys.readouterr().out
    assert "Все численные проверки демонстрации пройдены." in output
    assert output.count("Максимальная абсолютная ошибка:") == 3
