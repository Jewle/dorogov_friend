"""Вычислить регулярную сеть с межслойным рангом 2."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ffn import (
    Cooley_Tukey_in_time_Topology,
    Execute_1D_Fast_Transform,
    Get_ExtTopologyMatrix,
    Get_Free_Degrees_RegularNet,
    get_number_of_nodes_in_Layers,
    save_svg,
)


def main(output: Path) -> None:
    """Расширить поля ядер по R, выполнить преобразование и сохранить структуру."""
    P, G, R, A = [2, 2, 2], [2, 2, 1], [1, 2, 1, 1], [3, 1, 3, 3]
    topology = Cooley_Tukey_in_time_Topology
    counts = get_number_of_nodes_in_Layers(P, G)
    K = [
        [np.ones((P[m] * R[m], G[m] * R[m + 1])) for _ in range(count)]
        for m, count in enumerate(counts)
    ]
    result = Execute_1D_Fast_Transform(K, np.ones(8), P, G, topology, R=R, A=A)
    np.testing.assert_array_equal(result, np.full(4, 16.0))
    print(f"Регулярная сеть даёт {result}")
    print(f"Sf, E по формуле MATLAB — {Get_Free_Degrees_RegularNet(P, G, R)}")
    matrices = Get_ExtTopologyMatrix(P, G, topology, R, A)
    print(f"Формы матриц {[matrix.shape for matrix in matrices]}")

    title = "Регулярная сеть с рангом связи 2"
    for mode in ("contacts", "modules"):
        print(
            save_svg(
                P, G, output / f"{mode}.svg", topology, R=R, A=A, mode=mode, title=title
            )
        )
    description = {
        "type": "regular",
        "P": P,
        "G": G,
        "topology": topology.__name__,
        "R": R,
        "A": A,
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
