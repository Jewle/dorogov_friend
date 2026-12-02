"""Сохранение графа контактов и схемы модулей трёхслойной регулярной сети."""

import json
from argparse import ArgumentParser
from pathlib import Path

from ffn import Cooley_Tukey_in_time_Topology, Get_TopologyMatrix, save_svg


def main(output: Path) -> None:
    """Создать оба рисунка и JSON со структурными связями сети."""
    P = G = [2, 2, 2]
    topology = Cooley_Tukey_in_time_Topology
    for mode in ("contacts", "modules"):
        print(save_svg(P, G, output / f"{mode}.svg", topology, mode=mode))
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
