"""Выполнить нормированное преобразование Адамара для четырёх отсчётов."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ffn import (
    Cooley_Tukey_in_time_Topology,
    Execute_1D_Fast_Transform,
    Get_TopologyMatrix,
    get_number_of_nodes_in_Layers,
    save_svg,
)


def main(output: Path) -> None:
    """Сравнить два слоя одинаковых ядер с произведением Кронекера."""
    P = G = [2, 2]
    topology = Cooley_Tukey_in_time_Topology
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    K = [[H] * count for count in get_number_of_nodes_in_Layers(P, G)]
    signal = np.arange(1, 5)
    result = Execute_1D_Fast_Transform(K, signal, P, G, topology)
    np.testing.assert_allclose(result, signal @ np.kron(H, H), atol=1e-12)
    with np.printoptions(precision=6, suppress=True):
        print(f"{signal} → {result}")

    title = "Топология преобразования Адамара"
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
