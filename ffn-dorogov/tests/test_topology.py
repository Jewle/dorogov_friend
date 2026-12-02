"""Проверка многоосновной адресации по явным целочисленным вычислениям."""

from math import prod

import numpy as np
import pytest

from ffn import (
    BuildTopologyWord,
    Cooley_Tukey_in_time_Topology,
    Get_Kernel_Receptor_Axon_Value,
    GetNumberMultyForm,
    GetTopologyWord_Value,
    TopologyRadixDecoder,
    invTopology,
)


@pytest.mark.parametrize(
    ("m", "expected"),
    [
        (0, ([1, 2, 3], [-1, 2, 3], [2, 3], [2, 3], [])),
        (1, ([-1, 2, 3], [-1, -2, 3], [-1, 3], [3], [1])),
        (2, ([-1, -2, 3], [-1, -2, -3], [-1, -2], [], [1, 2])),
    ],
)
def test_topology_words(m, expected):
    assert Cooley_Tukey_in_time_Topology([2, 3, 4], [5, 2, 3], m) == expected


@pytest.mark.parametrize("bases", [[], [1], [2, 3, 4], [1, 3, 1, 2]])
def test_number_digits_against_integer_division(bases):
    for number in range(prod(bases)):
        remaining = number
        expected = []
        for base in bases:
            remaining, digit = divmod(remaining, base)
            expected.append(digit)
        assert GetNumberMultyForm(number, bases) == expected


def test_known_matlab_order_and_numpy_integer_inputs():
    assert GetNumberMultyForm(17, [2, 3, 4]) == [1, 2, 2]
    assert GetTopologyWord_Value([1, 1], [0, 0], [2, 3], [2, 3], [1, 2]) == 3
    assert GetNumberMultyForm(np.int64(3), np.array([2, 3])) == [1, 1]
    assert Cooley_Tukey_in_time_Topology([2], [3], np.int64(0)) == (
        [1],
        [-1],
        [],
        [],
        [],
    )


@pytest.mark.parametrize("word", [[], [1], [-3], [3, -1], [-2, 1, 3], [3, 2, -1]])
def test_word_encoding_and_decoding(word):
    P, G = [2, 3, 4], [5, 2, 3]
    u, v = [1, 2, 3], [4, 1, 2]
    bases = [P[code - 1] if code > 0 else G[-code - 1] for code in word]
    digits = [u[code - 1] if code > 0 else v[-code - 1] for code in word]
    expected, weight = 0, 1
    for digit, base in zip(digits, bases, strict=True):
        expected += digit * weight
        weight *= base
    assert TopologyRadixDecoder(P, G, word) == bases
    assert GetTopologyWord_Value(u, v, P, G, word) == expected
    w, ut, vt = BuildTopologyWord(P, G, expected, word)
    assert w == digits
    assert len(ut) == len(vt) == 3
    for code, digit in zip(word, digits, strict=True):
        assert (ut[code - 1] if code > 0 else vt[-code - 1]) == digit
    for k in range(3):
        if k + 1 not in word:
            assert ut[k] == 0
        if -k - 1 not in word:
            assert vt[k] == 0


@pytest.mark.parametrize(
    ("P", "G"),
    [([2], [3]), ([2, 3, 2], [3, 2, 4]), ([1, 2, 1], [2, 1, 3])],
)
def test_all_local_contacts_against_explicit_addresses(P, G):
    for m in range(len(P)):
        prefix, suffix = prod(G[:m]), prod(P[m + 1 :])
        receptors, axons = set(), set()
        for Z in range(prefix * suffix):
            future, past = divmod(Z, prefix)
            for um in range(P[m]):
                for vm in range(G[m]):
                    u, v, Um, Vm, Ui, Vi = invTopology(
                        P, G, m, Z, um, vm, Cooley_Tukey_in_time_Topology
                    )
                    assert Um == past + prefix * (um + P[m] * future)
                    assert Vm == past + prefix * (vm + G[m] * future)
                    assert Ui == list(range(m + 2, len(P) + 1))
                    assert Vi == list(range(1, m + 1))
                    assert Get_Kernel_Receptor_Axon_Value(
                        u, v, P, G, m, Cooley_Tukey_in_time_Topology
                    ) == (Z, Um, Vm)
                    receptors.add(Um)
                    axons.add(Vm)
        assert receptors == set(range(prefix * P[m] * suffix))
        assert axons == set(range(prefix * G[m] * suffix))


def test_single_layer_empty_kernel_word():
    assert Cooley_Tukey_in_time_Topology([2], [3], 0) == ([1], [-1], [], [], [])
    assert BuildTopologyWord([2], [3], 0, []) == ([], [0], [0])
    assert invTopology([2], [3], 0, 0, 1, 2, Cooley_Tukey_in_time_Topology) == (
        [1],
        [2],
        1,
        2,
        [],
        [],
    )
    with pytest.raises(ValueError):
        BuildTopologyWord([2], [3], 1, [])


@pytest.mark.parametrize("bases", [[0], [-1], [2.5], [True]])
def test_invalid_bases(bases):
    with pytest.raises(ValueError):
        GetNumberMultyForm(0, bases)


@pytest.mark.parametrize("number", [-1, 6, 1.2, True])
def test_invalid_number(number):
    with pytest.raises(ValueError):
        GetNumberMultyForm(number, [2, 3])


@pytest.mark.parametrize("word", [[0], [3], [-3], [1, 1], [1.0]])
def test_invalid_word(word):
    with pytest.raises(ValueError):
        TopologyRadixDecoder([2, 3], [2, 3], word)


@pytest.mark.parametrize("m", [-1, 2, 3, 1.5, True])
def test_invalid_layer(m):
    with pytest.raises(ValueError):
        Cooley_Tukey_in_time_Topology([2, 3], [2, 3], m)
    with pytest.raises(ValueError):
        invTopology([2, 3], [2, 3], m, 0, 0, 0, Cooley_Tukey_in_time_Topology)
    with pytest.raises(ValueError):
        Get_Kernel_Receptor_Axon_Value(
            [0, 0], [0, 0], [2, 3], [2, 3], m, Cooley_Tukey_in_time_Topology
        )


@pytest.mark.parametrize(("P", "G"), [([], []), ([2], [2, 3]), ([0], [2])])
def test_inconsistent_dimensions(P, G):
    with pytest.raises(ValueError):
        Cooley_Tukey_in_time_Topology(P, G, 0)


@pytest.mark.parametrize(
    ("Z", "um", "vm"), [(3, 0, 0), (-1, 0, 0), (0, 2, 0), (0, 0, 2)]
)
def test_invalid_inverse_addresses(Z, um, vm):
    with pytest.raises(ValueError):
        invTopology([2, 3], [2, 3], 0, Z, um, vm, Cooley_Tukey_in_time_Topology)


@pytest.mark.parametrize(("u", "v"), [([0], [0, 0]), ([0, 0], [0]), ([2, 0], [0, 0])])
def test_invalid_component_digits(u, v):
    with pytest.raises(ValueError):
        GetTopologyWord_Value(u, v, [2, 3], [2, 3], [1, 2])
