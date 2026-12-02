"""Функции топологии и многоосновной адресации из MATLAB-кода А. Ю. Дорогова.

Слои, значения разрядов и адреса нумеруются от нуля. Знаковые коды разрядов
остаются однобазовыми, чтобы знак различал вход и выход. Первый разряд
младший (в NumPy используется ``order="F"``).
"""

from collections.abc import Callable, Sequence
from math import prod
from operator import index

import numpy as np
from numpy.typing import NDArray

type Integer = int | np.integer
type IntVector = Sequence[Integer] | NDArray[np.integer]
type TopologyFunction = Callable[
    [IntVector, IntVector, Integer],
    tuple[list[int], list[int], list[int], list[int], list[int]],
]


def _integer(value: Integer, name: str) -> int:
    """Проверить целочисленность значения, не допуская усечения дробной части."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not a boolean")
    try:
        # Результат — int Python, чтобы произведения оснований далее
        # не переполнялись из-за ограниченной разрядности типов NumPy.
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def _radices(values: IntVector, name: str) -> tuple[int, ...]:
    """Проверить положительность оснований, допуская пустое слово."""
    bases = tuple(_integer(value, name) for value in values)
    if any(base < 1 for base in bases):
        raise ValueError(f"{name} must contain positive integer bases")
    return bases


def _dimensions(P: IntVector, G: IntVector) -> tuple[tuple[int, ...], ...]:
    """Проверить входные и выходные размерности непустой сети."""
    p, g = _radices(P, "P"), _radices(G, "G")
    if not p or len(p) != len(g):
        raise ValueError("P and G must have the same nonzero length")
    return p, g


def _address(value: Integer, size: int, name: str) -> int:
    """Проверить адрес или значение разряда с нумерацией от нуля."""
    value = _integer(value, name)
    if not 0 <= value < size:
        raise ValueError(f"{name} must satisfy 0 <= {name} < {size}")
    return value


def _layer(m: Integer, n: int) -> int:
    """Проверить номер слоя с нумерацией от нуля."""
    return _address(m, n, "m")


def _codes(T: IntVector, n: int) -> list[int]:
    """Проверить знаковые номера разрядов с нумерацией от единицы."""
    codes = [_integer(code, "T digit") for code in T]
    if any(code == 0 or abs(code) > n for code in codes):
        raise ValueError(f"T must contain nonzero digit labels from -{n} to {n}")
    if len(set(codes)) != len(codes):
        raise ValueError("T must not repeat a digit label")
    return codes


def Cooley_Tukey_in_time_Topology(
    P: IntVector, G: IntVector, m: Integer
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Построить слова топологии Кули–Тьюки с прореживанием по времени для слоя.

    Аргументы:
        P: Входные основания, по одному на слой.
        G: Выходные основания, по одному на слой.
        m: Номер слоя в диапазоне [0, len(P)).

    Возвращает:
        Tu, Tv, Tz, Ui, Vi: коды слов рецепторного поля, аксонового поля
        и номера ядра, затем списки номеров входных и выходных разрядов
        в слове номера ядра. Номера разрядов начинаются с единицы.
        Положительный код j выбирает u[j - 1], отрицательный — v[-j - 1].
        Слою m соответствуют локальные коды m + 1 и -(m + 1).
        Разряды слов упорядочены от младшего к старшему.
    """
    p, _ = _dimensions(P, G)
    m = _layer(m, len(p))
    # К слою m предыдущие разряды уже преобразованы в v, а последующие
    # ещё хранят u; их сочетание задаёт ядро независимо от его контактов.
    Vi = list(range(1, m + 1))
    Ui = list(range(m + 2, len(p) + 1))
    negative = [-digit for digit in Vi]
    # Контакты одного ядра различаются только разрядом m: u_m у рецептора
    # и v_m у аксона. В Tz этот разряд опущен, поэтому номер ядра общий.
    Tu = negative + [m + 1] + Ui
    Tv = negative + [-(m + 1)] + Ui
    Tz = negative + Ui
    return Tu, Tv, Tz, Ui, Vi


def TopologyRadixDecoder(P: IntVector, G: IntVector, T: IntVector) -> list[int]:
    """Получить основания разрядов по знаковому коду топологического слова.

    Аргументы:
        P: Входные основания.
        G: Выходные основания; длина совпадает с длиной P и не равна нулю.
        T: Неповторяющиеся знаковые номера разрядов от единицы.
            Допускается пустое слово.

    Возвращает:
        Основания разрядов в порядке T.
    """
    p, g = _dimensions(P, G)
    codes = _codes(T, len(p))
    # Минус в коде означает выбор G, а не индексацию с конца списка:
    # например, код -2 соответствует основанию G[1].
    return [p[code - 1] if code > 0 else g[-code - 1] for code in codes]


def _layer_words(
    P: Sequence[int], G: Sequence[int], m: int, Topology: TopologyFunction
) -> tuple[list[int], list[int], list[int]]:
    """Проверить дополнение слова номера ядра локальными разрядами контактов."""
    Tu, Tv, Tz, _, _ = Topology(P, G, m)
    for word in (Tu, Tv, Tz):
        TopologyRadixDecoder(P, G, word)
    expected = [-digit for digit in range(1, m + 1)] + list(range(m + 2, len(P) + 1))
    if (
        sorted(Tz) != sorted(expected)
        or sorted(Tu) != sorted([*Tz, m + 1])
        or sorted(Tv) != sorted([*Tz, -(m + 1)])
    ):
        raise ValueError(f"Topology words do not describe a regular layer {m}")
    return Tu, Tv, Tz


def GetNumberMultyForm(U: Integer, P: IntVector) -> list[int]:
    """Получить представление числа в многоосновной системе счисления.

    Аргументы:
        U: Число в диапазоне [0, prod(P)).
        P: Положительные основания от младшего разряда к старшему.
            Для пустого списка допустимо только число 0.

    Возвращает:
        Значения разрядов в порядке P; пустой список для пустого P.
    """
    bases = _radices(P, "P")
    U = _address(U, prod(bases), "U")
    if not bases:
        return []
    # Координаты массива в порядке F совпадают с разрядами числа:
    # U = d[0] + bases[0] * d[1] + bases[0] * bases[1] * d[2] + ...
    return [int(digit) for digit in np.unravel_index(U, bases, order="F")]


def GetTopologyWord_Value(
    u: IntVector,
    v: IntVector,
    P: IntVector,
    G: IntVector,
    T: IntVector,
) -> int:
    """Вычислить значение топологического слова по выбранным разрядам u и v.

    Аргументы:
        u: Значения входных разрядов, по одному на слой, в диапазоне [0, P[k]).
        v: Значения выходных разрядов, по одному на слой, в диапазоне [0, G[k]).
        P: Входные основания.
        G: Выходные основания.
        T: Знаковые номера разрядов от единицы в порядке от младшего к старшему.

    Возвращает:
        Целочисленный адрес; значение пустого слова равно нулю.
    """
    bases = TopologyRadixDecoder(P, G, T)
    if len(u) != len(P) or len(v) != len(G):
        raise ValueError("u and v must contain one digit per layer")
    # Перестановка в T задаёт значимость выбранных разрядов, поэтому
    # собираем их по T, а не по порядку слоёв в u и v.
    w = [u[code - 1] if code > 0 else v[-code - 1] for code in T]
    digits = tuple(
        _address(digit, base, "digit") for digit, base in zip(w, bases, strict=True)
    )
    if not bases:
        return 0
    # Тот же порядок F делает свёртку адреса обратной GetNumberMultyForm.
    return int(np.ravel_multi_index(digits, tuple(bases), order="F"))


def BuildTopologyWord(
    P: IntVector, G: IntVector, Wr: Integer, T: IntVector
) -> tuple[list[int], list[int], list[int]]:
    """Восстановить слово и его входные и выходные разрядные компоненты.

    Аргументы:
        P: Входные основания.
        G: Выходные основания.
        Wr: Значение слова с нумерацией от нуля.
        T: Знаковые номера разрядов с нумерацией от единицы.

    Возвращает:
        w, ut, vt: значения разрядов слова и списки значений входных и выходных
        разрядов полной длины. Разряды, отсутствующие в T, заполнены нулями;
        эти заполнители не несут информации.
    """
    bases = TopologyRadixDecoder(P, G, T)
    w = GetNumberMultyForm(Wr, bases)
    ut, vt = [0] * len(P), [0] * len(G)
    # Позиция в w задаёт вес разряда, а abs(code) - 1 — исходный слой;
    # раскладываем значения по слоям, выбирая u или v по знаку кода.
    for code, digit in zip(T, w, strict=True):
        if code > 0:
            ut[code - 1] = digit
        else:
            vt[-code - 1] = digit
    return w, ut, vt


def Get_Kernel_Receptor_Axon_Value(
    u: IntVector,
    v: IntVector,
    P: IntVector,
    G: IntVector,
    m: Integer,
    Topology: TopologyFunction,
) -> tuple[int, int, int]:
    """Получить номера ядра, рецептора и аксона по разрядным компонентам.

    Аргументы:
        u: Список значений входных разрядов полной длины.
        v: Список значений выходных разрядов полной длины.
        P: Входные основания.
        G: Выходные основания.
        m: Номер слоя в диапазоне [0, len(P)).
        Topology: Функция, принимающая номер слоя от нуля
            и возвращающая Tu, Tv, Tz, Ui, Vi.

    Возвращает:
        Zm, Um, Vm: номер ядра и глобальные номера контактов слоя
        с нумерацией от нуля.
    """
    p, g = _dimensions(P, G)
    m = _layer(m, len(p))
    Tu, Tv, Tz, _, _ = Topology(p, g, m)
    # Tu и Tv включают локальный разряд контакта, а Tz — только общие
    # разряды ядра: один набор u, v позволяет получить все три адреса.
    Um = GetTopologyWord_Value(u, v, p, g, Tu)
    Vm = GetTopologyWord_Value(u, v, p, g, Tv)
    Zm = GetTopologyWord_Value(u, v, p, g, Tz)
    return Zm, Um, Vm


def invTopology(
    P: IntVector,
    G: IntVector,
    m: Integer,
    Z: Integer,
    um: Integer,
    vm: Integer,
    Topology: TopologyFunction,
) -> tuple[list[int], list[int], int, int, list[int], list[int]]:
    """Получить глобальные адреса слоя по номеру ядра и его локальным контактам.

    Аргументы:
        P: Входные основания.
        G: Выходные основания.
        m: Номер слоя в диапазоне [0, len(P)).
        Z: Номер ядра в слое с нумерацией от нуля.
        um: Локальный номер рецептора от нуля до P[m] - 1.
        vm: Локальный номер аксона от нуля до G[m] - 1.
        Topology: Функция, принимающая номер слоя от нуля
            и возвращающая Tu, Tv, Tz, Ui, Vi.

    Возвращает:
        u, v, Um, Vm, Ui, Vi: списки разрядных компонент полной длины,
        глобальные адреса с нумерацией от нуля и номера разрядов в слове
        номера ядра с нумерацией от единицы. Неиспользуемые разряды компонент
        заполнены нулями.
    """
    p, g = _dimensions(P, G)
    m = _layer(m, len(p))
    _, _, Tz, Ui, Vi = Topology(p, g, m)
    # Z восстанавливает только общие разряды ядра; локальные контакты
    # в слове Tz не закодированы и задаются отдельно ниже.
    _, u, v = BuildTopologyWord(p, g, Z, Tz)
    u[m] = _address(um, p[m], "um")
    v[m] = _address(vm, g[m], "vm")
    # Дополнение разрядов ядра локальными контактами позволяет вычислить
    # их глобальные адреса по полным словам Tu и Tv.
    _, Um, Vm = Get_Kernel_Receptor_Axon_Value(u, v, p, g, m, Topology)
    return u, v, Um, Vm, Ui, Vi


def Build_Topological_Sequence(
    P: IntVector, G: IntVector, Topology: TopologyFunction
) -> tuple[list[list[int]], ...]:
    """Построить последовательности кодов слов для всех слоёв.

    Аргументы:
        P: Входные основания регулярной сети.
        G: Выходные основания регулярной сети.
        Topology: Функция, возвращающая Tu, Tv, Tz, Ui, Vi для слоя от нуля.

    Возвращает:
        TuM, TvM, TzM, TqM, TsM, TpM: шесть списков по слоям. Первые три
        содержат слова рецепторов, аксонов и ядер; остальные — коды плоскости
        (будущие выходные разряды), сечения (выходные коды Tv) и дополнительных
        входов (входные коды Tu). Знаковые коды остаются однобазовыми.
    """
    p, g = _dimensions(P, G)
    TuM, TvM, TzM, TqM, TsM, TpM = [], [], [], [], [], []
    for m in range(len(p)):
        Tu, Tv, Tz = _layer_words(p, g, m, Topology)
        TuM.append(list(Tu))
        TvM.append(list(Tv))
        TzM.append(list(Tz))
        TqM.append([-code for code in range(m + 2, len(p) + 1)])
        TsM.append([code for code in Tv if code < 0])
        TpM.append([code for code in Tu if code > 0])
    return TuM, TvM, TzM, TqM, TsM, TpM


def SelectTopologyInd(index: Integer) -> TopologyFunction:
    """Выбрать реализованную топологию по исходному MATLAB-идентификатору.

    Аргументы:
        index: Идентификатор от 1 до 17; это значение перечисления, не индекс
            Python. В предоставленных исходниках реализован вариант 1.

    Возвращает:
        Cooley_Tukey_in_time_Topology для index=1.

    Исключения:
        ValueError: Идентификатор вне диапазона или не является целым числом.
        NotImplementedError: Варианты 2–17 перечислены в селекторе MATLAB,
            но их реализации в предоставленных исходниках отсутствуют.
    """
    choice = _integer(index, "index")
    if choice == 1:
        return Cooley_Tukey_in_time_Topology
    if not 2 <= choice <= 17:
        raise ValueError("Topology identifier must be between 1 and 17")
    raise NotImplementedError(
        f"Topology {choice} is listed in MATLAB but its implementation is not supplied"
    )
