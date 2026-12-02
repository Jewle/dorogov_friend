"""Перейти от локальных портов ядра к адресам в смешанных основаниях."""

import json
from argparse import ArgumentParser
from pathlib import Path

from ffn import (
    Build_Topological_Sequence,
    BuildTopologyWord,
    Cooley_Tukey_in_time_Topology,
    Get_TopologyMatrix,
    TopologyRadixDecoder,
    invTopology,
    save_svg,
)


def main(output: Path) -> None:
    """Проверить адреса связи и сохранить слова и матрицы всех слоёв."""
    P, G = [2, 3, 2], [3, 2, 2]
    topology = Cooley_Tukey_in_time_Topology
    m, z, um, vm = 1, 2, 1, 1
    _, _, Um, Vm, _, _ = invTopology(P, G, m, z, um, vm, topology)
    Tu, Tv, Tz, *_ = Build_Topological_Sequence(P, G, topology)
    _, input_digits, _ = BuildTopologyWord(P, G, Um, Tu[m])
    _, _, output_digits = BuildTopologyWord(P, G, Vm, Tv[m])
    assert (input_digits[m], output_digits[m]) == (um, vm)
    matrices = Get_TopologyMatrix(P, G, topology)
    assert (Um, Vm) == (5, 5) and matrices[m][Um, Vm] == z + 1
    print(f"Основания слова ядра в слое {m} — {TopologyRadixDecoder(P, G, Tz[m])}")
    print(f"Ядро {z}, локальные порты {(um, vm)} → глобальные адреса {(Um, Vm)}")

    title = "Адресация в смешанных основаниях"
    for mode in ("contacts", "modules"):
        print(save_svg(P, G, output / f"{mode}.svg", topology, mode=mode, title=title))
    description = {
        "type": "regular",
        "P": P,
        "G": G,
        "topology": topology.__name__,
        "words": {"Tu": Tu, "Tv": Tv, "Tz": Tz},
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
