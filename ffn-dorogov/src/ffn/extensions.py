"""Расширение регулярных топологий разрядами рангов межслойных связей."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, isnan, prod

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array

from .structure import _Fields, _LayerContacts, _topology_matrix
from .topology import (
    GetNumberMultyForm,
    GetTopologyWord_Value,
    Integer,
    IntVector,
    TopologyFunction,
    TopologyRadixDecoder,
    _address,
    _codes,
    _dimensions,
    _integer,
    _layer,
    _layer_words,
    _radices,
)

type ExtendedWord = Sequence[Integer | float] | NDArray
type _Word = tuple[int | None, ...]


def _ranks(R: IntVector | None, n: int) -> tuple[int, ...]:
    """Проверить ранги всех границ, включая терминальные поля."""
    ranks = (1,) * (n + 1) if R is None else _radices(R, "R")
    if len(ranks) != n + 1:
        raise ValueError("R must contain len(P) + 1 positive integer ranks")
    return ranks


def _positions(A: IntVector | None, n: int) -> tuple[int, ...]:
    """Проверить позиции вставки от нуля до длины обычного слова включительно."""
    positions = (n,) * (n + 1) if A is None else tuple(A)
    if len(positions) != n + 1:
        raise ValueError("A must contain len(P) + 1 insertion positions")
    return tuple(_address(value, n + 1, "A position") for value in positions)


def Add_Topological_Extension(
    Tu: IntVector, Tv: IntVector, m: Integer, A: IntVector
) -> tuple[list[int | float], list[int | float]]:
    """Вставить NaN в слова рецепторов и аксонов указанного слоя.

    Аргументы:
        Tu: Обычное слово рецепторов длины L.
        Tv: Обычное слово аксонов той же длины.
        m: Номер слоя от нуля до L - 1.
        A: L + 1 позиций вставки от 0 до L. Используются A[m] и A[m + 1].

    Возвращает:
        TuE, TvE: новые списки длины L + 1 с одним NaN; исходники не меняются.
        Позиция 0 делает расширение младшим разрядом, L — старшим.
    """
    n = len(Tu)
    if len(Tv) != n:
        raise ValueError("Tu and Tv must have the same length")
    m = _layer(m, n)
    positions = _positions(A, n)
    u, v = _codes(Tu, n), _codes(Tv, n)
    a, b = positions[m], positions[m + 1]
    return [*u[:a], np.nan, *u[a:]], [*v[:b], np.nan, *v[b:]]


def _extended_codes(T: ExtendedWord, n: int) -> _Word:
    """Нормализовать NaN и целые float-коды из массивов NumPy."""
    word = []
    for value in T:
        if isinstance(value, (float, np.floating)):
            if isnan(value):
                word.append(None)
                continue
            if not isfinite(value) or not float(value).is_integer():
                raise ValueError("Extended word labels must be integers or NaN")
            value = int(value)
        word.append(_integer(value, "T digit"))
    if word.count(None) != 1:
        raise ValueError("An extended word must contain exactly one NaN")
    _codes([code for code in word if code is not None], n)
    return tuple(word)


def GetExtTopologyWord_Value(
    u: IntVector,
    v: IntVector,
    e: Integer,
    P: IntVector,
    G: IntVector,
    r: Integer,
    T: ExtendedWord,
) -> int:
    """Вычислить адрес расширенного слова с младшим первым разрядом.

    Аргументы:
        u: Значения входных разрядов, по одному на слой, от нуля.
        v: Значения выходных разрядов, по одному на слой, от нуля.
        e: Значение дополнительного разряда в диапазоне [0, r).
        P: Входные основания регулярной сети.
        G: Выходные основания регулярной сети.
        r: Положительное целое основание дополнительного разряда.
        T: Знаковые однобазовые коды и ровно один NaN.

    Возвращает:
        Целочисленный глобальный адрес от нуля.
    """
    p, g = _dimensions(P, G)
    rank = _radices([r], "r")[0]
    extension = _address(e, rank, "e")
    word = _extended_codes(T, len(p))
    if len(u) != len(p) or len(v) != len(g):
        raise ValueError("u and v must contain one digit per layer")
    address, stride = 0, 1
    for code in word:
        if code is None:
            base, digit = rank, extension
        elif code > 0:
            base, digit = p[code - 1], u[code - 1]
        else:
            base, digit = g[-code - 1], v[-code - 1]
        address += stride * _address(digit, base, "digit")
        stride *= base
    return address


def Get_KernelExt_Receptor_Axon_Value(
    u: IntVector,
    v: IntVector,
    eu: Integer,
    ev: Integer,
    P: IntVector,
    G: IntVector,
    m: Integer,
    Topology: TopologyFunction,
    R: IntVector,
    A: IntVector,
) -> tuple[int, int, int]:
    """Получить номер ядра и адреса расширенных рецептора и аксона.

    Аргументы:
        u: Входные разряды полной длины, от нуля.
        v: Выходные разряды полной длины, от нуля.
        eu: Входное расширение в диапазоне [0, R[m]).
        ev: Выходное расширение в диапазоне [0, R[m + 1]).
        P: Входные основания, по одному на слой.
        G: Выходные основания той же длины.
        m: Номер слоя от нуля.
        Topology: Функция обычной регулярной топологии.
        R: L + 1 положительных рангов, включая терминальные поля.
        A: L + 1 позиций вставки NaN от 0 до L.

    Возвращает:
        Zm, Um, Vm: адреса от нуля. Расширения не изменяют номер ядра Zm.
    """
    p, g = _dimensions(P, G)
    m = _layer(m, len(p))
    ranks = _ranks(R, len(p))
    Tu, Tv, Tz = _layer_words(p, g, m, Topology)
    TuE, TvE = Add_Topological_Extension(Tu, Tv, m, A)
    return (
        GetTopologyWord_Value(u, v, p, g, Tz),
        GetExtTopologyWord_Value(u, v, eu, p, g, ranks[m], TuE),
        GetExtTopologyWord_Value(u, v, ev, p, g, ranks[m + 1], TvE),
    )


@dataclass(frozen=True)
class _RegularLayer(_LayerContacts):
    """Поля регулярного слоя и слова для проверки компактности и подписей."""

    input_word: _Word
    output_word: _Word


def _field_addresses(
    word: _Word,
    Tz: list[int],
    port: int,
    p: tuple[int, ...],
    g: tuple[int, ...],
    rank: int,
) -> _Fields:
    """Построить поля за число операций, пропорциональное числу контактов."""
    strides, stride = {}, 1
    for code in word:
        strides[code] = stride
        stride *= rank if code is None else (p[code - 1] if code > 0 else g[-code - 1])
    bases = TopologyRadixDecoder(p, g, Tz)
    count = p[port - 1] if port > 0 else g[-port - 1]
    fields = []
    for z in range(prod(bases)):
        digits = GetNumberMultyForm(z, bases)
        start = sum(
            strides[code] * digit for code, digit in zip(Tz, digits, strict=True)
        )
        fields.append(
            tuple(
                start + local * strides[port] + extension * strides[None]
                for extension in range(rank)
                for local in range(count)
            )
        )
    return tuple(fields)


def _regular_layers(
    p: tuple[int, ...],
    g: tuple[int, ...],
    Topology: TopologyFunction,
    R: IntVector | None = None,
    A: IntVector | None = None,
    *,
    compact: bool = False,
) -> list[_RegularLayer]:
    """Общая адресация для матриц, исполнителя и SVG; NaN сравнивается как None."""
    ranks, positions = _ranks(R, len(p)), _positions(A, len(p))
    layers = []
    for m in range(len(p)):
        Tu, Tv, Tz = _layer_words(p, g, m, Topology)
        TuE, TvE = Add_Topological_Extension(Tu, Tv, m, positions)
        u, v = _extended_codes(TuE, len(p)), _extended_codes(TvE, len(p))
        # Разряд с основанием 1 не влияет ни на адрес, ни на подпись поля.
        input_word = tuple(Tu) if ranks[m] == 1 else u
        output_word = tuple(Tv) if ranks[m + 1] == 1 else v
        if compact and layers and layers[-1].output_word != input_word:
            raise ValueError("Noncompact topology requires an interlayer permutation")
        layers.append(
            _RegularLayer(
                _field_addresses(u, Tz, m + 1, p, g, ranks[m]),
                _field_addresses(v, Tz, -(m + 1), p, g, ranks[m + 1]),
                input_word,
                output_word,
            )
        )
    return layers


def Get_ExtTopologyMatrix(
    P: IntVector, G: IntVector, Topology: TopologyFunction, R: IntVector, A: IntVector
) -> list[csr_array]:
    """Построить разреженные топологические матрицы расширенной регулярной сети.

    Аргументы:
        P: Входные основания, по одному на слой.
        G: Выходные основания той же длины.
        Topology: Функция обычной регулярной топологии.
        R: L + 1 положительных рангов, включая терминальные поля.
        A: L + 1 позиций вставки NaN от 0 до L.

    Возвращает:
        CSR-матрицы [рецептор, аксон]; 0 — отсутствие связи, Z + 1 — метка
        ядра с Python-номером Z. Для плотного представления вызовите toarray().
        Матрицы слоёв строятся и для некомпактных топологий, но исполнитель
        и SVG требуют совпадения слов смежных полей.
    """
    p, g = _dimensions(P, G)
    return [_topology_matrix(layer) for layer in _regular_layers(p, g, Topology, R, A)]


def Get_TopologyMatrix(
    P: IntVector, G: IntVector, Topology: TopologyFunction
) -> list[csr_array]:
    """Построить CSR-матрицы обычной сети; метки ядер Z + 1, фон 0."""
    p, g = _dimensions(P, G)
    return [_topology_matrix(layer) for layer in _regular_layers(p, g, Topology)]


def get_number_of_nodes_in_Layers(P: IntVector, G: IntVector) -> list[int]:
    """Получить число ядер prod(G[:m]) * prod(P[m + 1:]) для каждого слоя."""
    p, g = _dimensions(P, G)
    prefix, suffix, counts = 1, prod(p), []
    for input_base, output_base in zip(p, g, strict=True):
        suffix //= input_base
        counts.append(prefix * suffix)
        prefix *= output_base
    return counts


def Get_Free_Degrees_RegularNet(
    P: IntVector, G: IntVector, Rm: IntVector
) -> tuple[int, float]:
    """Вычислить Sf и E по буквальной формуле MATLAB-расширения от 10.11.26.

    Аргументы:
        P: Входные основания регулярной сети.
        G: Выходные основания регулярной сети.
        Rm: Ранги всех L + 1 границ, включая терминальные поля.

    Возвращает:
        Sf, E: оценка степеней свободы исходника и отношение числа умножений
        плотного преобразования к суммарному числу весов ядер Z.

    Для K[m] = prod(G[:m]) * prod(P[m + 1:]) исходник задаёт
    Z = sum(Rm[m] * P[m] * G[m] * Rm[m + 1] * K[m]),
    Trd = sum(Rm[m] * G[m] * K[m], m < L - 1), Sf = Z - Trd.
    Это перенос авторской оценки, а не вычисление ранга якобиана сети.
    """
    p, g = _dimensions(P, G)
    ranks = _ranks(Rm, len(p))
    counts = get_number_of_nodes_in_Layers(p, g)
    operations = sum(
        ranks[m] * p[m] * g[m] * ranks[m + 1] * k for m, k in enumerate(counts)
    )
    redundancy = sum(ranks[m] * g[m] * counts[m] for m in range(len(p) - 1))
    dense_operations = prod(p) * ranks[0] * prod(g) * ranks[-1]
    return operations - redundancy, dense_operations / operations
