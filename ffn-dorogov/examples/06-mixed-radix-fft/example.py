"""Выполнить комплексное БПФ для шести отсчётов с основаниями 2 и 3."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ffn import (
    Cooley_Tukey_in_time_Topology,
    Execute_1D_Fast_Transform,
    Get_TopologyMatrix,
    save_svg,
)


def main(output: Path) -> None:
    """Задать фазы ядер и проверить результат по нормированному БПФ NumPy."""
    P = G = [2, 3]
    topology = Cooley_Tukey_in_time_Topology
    signal = np.array([1 + 1j, 2, 0, -1j, 3, 4 - 2j])
    # Первому слою нужны пары отсчётов (0, 3), (1, 4), (2, 5).
    reordered = signal.reshape(2, 3).T.ravel()
    first = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    u = np.arange(3)[:, None]
    # k — частотный разряд, уже вычисленный первым слоем.
    second = [
        np.exp(-2j * np.pi * u * (u.T / 3 + k / 6)) / np.sqrt(3) for k in range(2)
    ]
    result = Execute_1D_Fast_Transform([[first] * 3, second], reordered, P, G, topology)
    np.testing.assert_allclose(result, np.fft.fft(signal, norm="ortho"), atol=1e-12)
    print(f"Спектр {result}")

    title = "Топология БПФ с основаниями 2 и 3"
    for mode in ("contacts", "modules"):
        print(save_svg(P, G, output / f"{mode}.svg", topology, mode=mode, title=title))
    matrices = Get_TopologyMatrix(P, G, topology)
    description = {
        "type": "regular",
        "P": P,
        "G": G,
        "topology": topology.__name__,
        "matrices": [matrix.toarray().tolist() for matrix in matrices],
    }
    path = output / "topology.json"
    path.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", nargs="?", type=Path, default=Path(__file__).parent
    )
    main(parser.parse_args().output_dir)
