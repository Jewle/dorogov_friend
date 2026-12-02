"""Собрать три нерегулярных слоя из двух разреженных ранговых матриц."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

from ffn import (
    BuildTopology_KernelNetwork,
    Execute_KernelNetwork,
    Find_Adjacent_Topology,
    KernelLayer,
    SparseRangMatrix2VectorRangMatrix,
    save_kernel_network_svg,
)


def main(output: Path) -> None:
    """Вычислить поля из рангов, проследить смежные адреса и выполнить сеть."""
    # Каждая CSR-матрица задана рангами и парами (исходное ядро, целевое ядро).
    first = csr_array(([1, 1, 2, 1], ([0, 0, 1, 1], [0, 2, 1, 2])), shape=(2, 3))
    second = csr_array(([1, 1, 2, 2], ([0, 0, 1, 2], [0, 1, 0, 1])), shape=(3, 2))
    ranks = [first, second]
    layers = [
        KernelLayer([2, 1], first.sum(axis=1)),
        KernelLayer(first.sum(axis=0), second.sum(axis=1)),
        KernelLayer(second.sum(axis=0), [1, 2]),
    ]
    vectors = SparseRangMatrix2VectorRangMatrix(ranks)
    V, U = Find_Adjacent_Topology(vectors[1])
    print(f"Переход 1 → 2, адреса аксонов {V}, рецепторов {U}")
    weights = [
        [np.ones((p, g)) for p, g in zip(layer.fP, layer.fG, strict=True)]
        for layer in layers
    ]
    result = Execute_KernelNetwork(weights, [1, 2, 4], layers, vectors)
    # Последний слой суммирует группы [3, 8, 8] и [3, 7, 7].
    np.testing.assert_array_equal(result, [19, 17, 17])
    print(f"Выходы сети {result}")

    title = "Три слоя с разреженными ранговыми матрицами"
    for mode in ("contacts", "modules"):
        print(
            save_kernel_network_svg(
                layers, vectors, output / f"{mode}.svg", mode=mode, title=title
            )
        )
    matrices = BuildTopology_KernelNetwork(layers, vectors)
    description = {
        "type": "irregular",
        "layers": [{"fP": layer.fP, "fG": layer.fG} for layer in layers],
        "rank_matrices": [matrix.toarray().tolist() for matrix in ranks],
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
