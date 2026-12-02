"""Подставить свою компактную топологию с обратным порядком разрядов."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ffn import (
    Build_Topological_Sequence,
    Cooley_Tukey_in_time_Topology,
    Execute_1D_Fast_Transform,
    Get_TopologyMatrix,
    save_svg,
)


def reversed_words(P, G, m):
    """Обратить все слова и сохранить совпадение слов на смежных границах."""
    Tu, Tv, Tz, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
    return Tu[::-1], Tv[::-1], Tz[::-1], Ui[::-1], Vi[::-1]


def main(output: Path) -> None:
    """Выполнить сеть в новом порядке координат и записать её слова."""
    P = G = [2, 3]
    first = np.array([[1, 2], [0, 1]])
    second = np.diag([1, 2, 3])
    # Во входном слове сначала меняется разряд u₁ с основанием 3.
    signal = np.arange(1, 7).reshape(3, 2).T.ravel()
    result = Execute_1D_Fast_Transform(
        [[first] * 3, [second] * 2], signal, P, G, reversed_words
    )
    np.testing.assert_array_equal(result, signal @ np.kron(first, second))
    print(f"{signal} → {result}")

    title = "Топология с обратным порядком разрядов"
    for mode in ("contacts", "modules"):
        print(
            save_svg(
                P, G, output / f"{mode}.svg", reversed_words, mode=mode, title=title
            )
        )
    Tu, Tv, Tz, *_ = Build_Topological_Sequence(P, G, reversed_words)
    matrices = Get_TopologyMatrix(P, G, reversed_words)
    description = {
        "type": "regular",
        "P": P,
        "G": G,
        "topology": reversed_words.__name__,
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
