"""Преобразовать шесть отсчётов в четыре с помощью прямоугольных ядер."""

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
    """Уменьшить размер поля первым слоем и проверить полный оператор."""
    P, G = [3, 2], [2, 2]
    topology = Cooley_Tukey_in_time_Topology
    projection = np.array([[1, 0], [0, 1], [1, -1]])
    mixing = np.array([[1, 1], [1, -1]])
    K = [[projection, projection], [mixing, mixing]]
    signal = np.arange(1, 7)
    result = Execute_1D_Fast_Transform(K, signal, P, G, topology)
    np.testing.assert_array_equal(result, signal @ np.kron(mixing, projection))
    print(f"{signal} → {result}")

    title = "Прямоугольная сеть 6 → 4"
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
