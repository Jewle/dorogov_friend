"""Вычислить выходы сети с одним ядром 2 × 2."""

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
    """Проверить умножение вектора на матрицу ядра и сохранить топологию."""
    P = G = [2]
    topology = Cooley_Tukey_in_time_Topology
    weights = np.array([[1, 2], [1, -1]])
    signal = np.array([2, 3])
    result = Execute_1D_Fast_Transform([[weights]], signal, P, G, topology)
    np.testing.assert_array_equal(result, signal @ weights)
    print(f"{signal} → {result}")

    title = "Одно ядро 2 × 2"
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
