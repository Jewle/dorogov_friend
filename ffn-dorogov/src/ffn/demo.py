"""Воспроизводимые примеры переведённых функций с проверкой по эталонам."""

from collections.abc import Sequence
from math import prod

import numpy as np
from numpy.typing import NDArray

from ffn.topology import (
    BuildTopologyWord,
    Cooley_Tukey_in_time_Topology,
    Get_Kernel_Receptor_Axon_Value,
    GetNumberMultyForm,
    GetTopologyWord_Value,
    TopologyRadixDecoder,
    invTopology,
)
from ffn.transforms import Execute_1D_Fast_Transform


def _repeat_kernels(
    P: Sequence[int], G: Sequence[int], matrices: Sequence[NDArray]
) -> list[list[NDArray]]:
    """Повторить матрицу примера для всех ядер соответствующего слоя."""
    return [
        [W.copy() for _ in range(prod(G[:m]) * prod(P[m + 1 :]))]
        for m, W in enumerate(matrices)
    ]


def _fourier_kernels(P: Sequence[int]) -> list[list[NDArray]]:
    """Создать нормированные ядра Фурье для данной демонстрации.

    Используется схема с прореживанием по времени. Формула фазы взята
    из MATLAB-примера CreateFourierKernels.m. Для нормировки каждого слоя
    используется его собственное входное основание.
    """
    kernels = []
    for m, base in enumerate(P):
        prefix = prod(P[:m])
        u = np.arange(base)[:, None]
        v = np.arange(base)[None, :]
        layer = []
        for Z in range(prod(P) // base):
            previous_frequency = Z % prefix
            phase = u * (v / base + previous_frequency / (prefix * base))
            layer.append(np.exp(-2j * np.pi * phase) / np.sqrt(base))
        kernels.append(layer)
    return kernels


def _dit_input_order(P: Sequence[int]) -> list[int]:
    """Получить входные адреса с обращением порядка разрядов для ядер Фурье."""
    order = []
    for address in range(prod(P)):
        remaining, time = address, 0
        for base in P:
            remaining, digit = divmod(remaining, base)
            time = time * base + digit
        order.append(time)
    return order


def _show_addressing() -> None:
    """Показать все функции топологии и многоосновного представления чисел."""
    P, G, m = [2, 3, 2], [3, 2, 2], 1
    Tu, Tv, Tz, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
    print("1. Топология и адресация")
    print(f"   P={P}, G={G}, слой m={m}")
    print(f"   Tu={Tu}, Tv={Tv}, Tz={Tz}; Ui={Ui}, Vi={Vi}")
    print(f"   Основания Tz: {TopologyRadixDecoder(P, G, Tz)}")
    print(f"   Число 17 при основаниях [2, 3, 4]: {GetNumberMultyForm(17, [2, 3, 4])}")
    w, _, _ = BuildTopologyWord(P, G, 2, Tz)
    u, v, Um, Vm, _, _ = invTopology(P, G, m, 2, 1, 1, Cooley_Tukey_in_time_Topology)
    addresses = Get_Kernel_Receptor_Axon_Value(
        u, v, P, G, m, Cooley_Tukey_in_time_Topology
    )
    np.testing.assert_equal(addresses, (2, Um, Vm))
    np.testing.assert_equal(GetTopologyWord_Value(u, v, P, G, Tz), 2)
    print(f"   Ядро Z=2: слово w={w}, при um=1, vm=1 получены u={u}, v={v}")
    print(f"   Глобальные адреса: Um={Um}, Vm={Vm}; обратная проверка Z={addresses[0]}")


def _show_transform(
    title: str,
    K: Sequence[Sequence[NDArray]],
    F: NDArray,
    P: Sequence[int],
    G: Sequence[int],
    expected: NDArray,
) -> NDArray:
    """Выполнить преобразование и выдать ошибку при расхождении с эталоном."""
    result = Execute_1D_Fast_Transform(K, F, P, G, Cooley_Tukey_in_time_Topology)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    print(f"\n{title}")
    print(
        f"   Размерности: {prod(P)} → {prod(G)}; ядер по слоям: {[len(L) for L in K]}"
    )
    print(f"   Вход: {F}")
    print(f"   Результат: {result}")
    print(f"   Максимальная абсолютная ошибка: {np.max(np.abs(result - expected)):.3e}")
    return result


def main() -> None:
    """Показать адресацию, преобразования Адамара, Фурье и прямоугольный пример."""
    with np.printoptions(precision=6, suppress=True):
        _show_addressing()
        H = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
        P = [2, 2, 2]
        F = np.arange(1, 9, dtype=float)
        K = _repeat_kernels(P, P, [H, H, H])
        result = _show_transform(
            "2. Нормированное преобразование Адамара",
            K,
            F,
            P,
            P,
            F @ np.kron(H, np.kron(H, H)),
        )
        print(
            f"   Энергия: вход {np.vdot(F, F).real:.6f}, "
            f"выход {np.vdot(result, result).real:.6f}"
        )

        P = [2, 3]
        F = np.array([1 + 1j, 2, 0, -1j, 3, 4 - 2j])
        order = _dit_input_order(P)
        print(f"\n   Перестановка входа Фурье: {order}")
        _show_transform(
            "3. Комплексное преобразование Фурье, основания [2, 3]",
            _fourier_kernels(P),
            F[order],
            P,
            P,
            np.fft.fft(F, norm="ortho"),
        )

        P, G = [3, 2, 2], [2, 2, 2]
        A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        F = np.arange(1, 13, dtype=float)
        K = _repeat_kernels(P, G, [A, H, H])
        _show_transform(
            "4. Прямоугольное преобразование с ядром 3 × 2",
            K,
            F,
            P,
            G,
            F @ np.kron(H, np.kron(H, A)),
        )
        print("\nВсе численные проверки демонстрации пройдены.")


if __name__ == "__main__":
    main()
