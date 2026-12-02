"""Вычислить нерегулярную сеть с двумя ядрами в первом слое и тремя во втором."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ffn import (
    BuildTopology_KernelNetwork,
    Execute_KernelNetwork,
    KernelLayer,
    SparseRangMatrix2VectorRangMatrix,
    save_kernel_network_svg,
)


def main(output: Path) -> None:
    """Получить вектор связей из ранговой матрицы и проверить выходы сети."""
    # Суммы строк и столбцов ранговой матрицы определяют смежные поля.
    layers = [KernelLayer([2, 3], [2, 3]), KernelLayer([1, 2, 2], [1, 3, 2])]
    ranks = [[[1, 0, 1], [0, 2, 1]]]
    vectors = SparseRangMatrix2VectorRangMatrix(ranks)
    weights = [
        [np.ones((p, g)) for p, g in zip(layer.fP, layer.fG, strict=True)]
        for layer in layers
    ]
    result = Execute_KernelNetwork(weights, np.ones(5), layers, vectors)
    np.testing.assert_array_equal(result, [2, 6, 6, 6, 5, 5])
    print(f"Нерегулярная сеть даёт {result}")

    for mode in ("contacts", "modules"):
        print(
            save_kernel_network_svg(layers, vectors, output / f"{mode}.svg", mode=mode)
        )
    matrices = BuildTopology_KernelNetwork(layers, vectors)
    description = {
        "type": "irregular",
        "layers": [{"fP": layer.fP, "fG": layer.fG} for layer in layers],
        "rank_matrices": ranks,
        "connection_vectors": [vector.tolist() for vector in vectors],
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
