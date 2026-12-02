"""Проверки рисунков расширенной и нерегулярной сети по адресам и рангам."""

from collections import Counter
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ffn import (
    KernelLayer,
    SparseRangMatrix2VectorRangMatrix,
    render_kernel_network_svg,
    render_svg,
    save_kernel_network_svg,
    save_svg,
)

NS = {"s": "http://www.w3.org/2000/svg"}


def _edge_set(root):
    keys = (
        "layer",
        "module",
        "input-port",
        "output-port",
        "input-address",
        "output-address",
    )
    return {
        tuple(int(line.attrib[f"data-{key}"]) for key in keys)
        for line in root.findall("s:g[@id='connections']/s:line", NS)
    }


def _check_ports_and_ranks(root, rank_matrices):
    ports = {}
    for node in root.findall("s:g[@id='modules']/s:g", NS):
        m, z = int(node.attrib["data-layer"]), int(node.attrib["data-module"])
        rectangle = node.find("s:rect", NS)
        assert rectangle is not None
        top = float(rectangle.attrib["y"])
        bottom = top + float(rectangle.attrib["height"])
        for circle in node.findall("s:circle", NS):
            key = m, z, circle.attrib["data-kind"], int(circle.attrib["data-port"])
            x, y = float(circle.attrib["cx"]), float(circle.attrib["cy"])
            assert top < y < bottom
            ports[key] = (x, y)
    counts = Counter()
    for line in root.findall("s:g[@id='connections']/s:line", NS):
        boundary = int(line.attrib["data-boundary"])
        if not 0 < boundary <= len(rank_matrices):
            continue
        source = int(line.attrib["data-from-module"])
        target = int(line.attrib["data-to-module"])
        counts[boundary - 1, source, target] += 1
        for end, m, z, direction, prefix in [
            (1, boundary - 1, source, "output", "from"),
            (2, boundary, target, "input", "to"),
        ]:
            port = int(line.attrib[f"data-{prefix}-port"])
            point = float(line.attrib[f"x{end}"]), float(line.attrib[f"y{end}"])
            assert point == pytest.approx(ports[m, z, direction, port])
    for m, matrix in enumerate(rank_matrices):
        for i, row in enumerate(matrix):
            for j, rank in enumerate(row):
                assert counts[m, i, j] == rank


def test_extended_regular_svg_against_explicit_addresses(tmp_path):
    R, A = [2, 3, 2], [0, 1, 2]
    expected = set()
    for z in range(2):
        for u in range(2):
            for v in range(2):
                for eu in range(2):
                    for ev in range(3):
                        expected.add(
                            (
                                0,
                                z,
                                u + 2 * eu,
                                v + 2 * ev,
                                eu + 2 * u + 4 * z,
                                v + 2 * ev + 6 * z,
                            )
                        )
                for eu in range(3):
                    for ev in range(2):
                        expected.add(
                            (
                                1,
                                z,
                                u + 2 * eu,
                                v + 2 * ev,
                                z + 2 * eu + 6 * u,
                                z + 2 * v + 4 * ev,
                            )
                        )
    svg = render_svg([2, 2], [2, 2], R=R, A=A)
    root = ET.fromstring(svg)
    assert _edge_set(root) == expected
    assert "Входов: 8 · Выходов: 8" in svg
    assert "⟨e₋₁u₀u₁⟩ → ⟨v₀e₀u₁⟩ → ⟨v₀v₁e₁⟩" in svg
    path = save_svg([2, 2], [2, 2], tmp_path / "ranked.svg", R=R, A=A)
    assert path.read_text(encoding="utf-8") == svg
    root = ET.fromstring(render_svg([2, 2], [2, 2], mode="modules", R=R, A=A))
    _check_ports_and_ranks(root, [[[3, 3], [3, 3]]])


@pytest.mark.parametrize("mode", ["contacts", "modules"])
def test_irregular_svg_variable_fields_and_saved_artifact(tmp_path, mode):
    layers = [KernelLayer([2, 3], [2, 3]), KernelLayer([1, 2, 2], [1, 3, 2])]
    ranks = [[[1, 0, 1], [0, 2, 1]]]
    vectors = SparseRangMatrix2VectorRangMatrix(ranks)
    svg = render_kernel_network_svg(layers, vectors, mode=mode, title="Ядра <2 & 3>")
    root = ET.fromstring(svg)
    assert root.findtext("s:title", namespaces=NS) == "Ядра <2 & 3>"
    assert "Входов: 5 · Выходов: 6" in svg
    if mode == "modules":
        _check_ports_and_ranks(root, ranks)
    else:
        expected = set()
        fields = [
            ([[0, 1], [2, 3, 4]], [[0, 3], [1, 2, 4]]),
            ([[0], [1, 2], [3, 4]], [[0], [1, 2, 3], [4, 5]]),
        ]
        for m, (inputs, outputs) in enumerate(fields):
            for z, (rows, columns) in enumerate(zip(inputs, outputs, strict=True)):
                for u, source in enumerate(rows):
                    for v, target in enumerate(columns):
                        expected.add((m, z, u, v, source, target))
        assert _edge_set(root) == expected
    path = save_kernel_network_svg(
        layers,
        vectors,
        tmp_path / "nested" / f"{mode}.svg",
        mode=mode,
        title="Ядра <2 & 3>",
    )
    assert path.read_text(encoding="utf-8") == svg


@pytest.mark.parametrize(
    "options", [{"mode": "wrong"}, {"scale": np.nan}, {"scale": 0}]
)
def test_irregular_svg_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        render_kernel_network_svg([KernelLayer([1], [2])], [], **options)


def test_irregular_svg_rejects_invalid_structure(tmp_path):
    layer = KernelLayer([1], [2])
    with pytest.raises(ValueError):
        render_kernel_network_svg([layer, layer], [[0]])
    with pytest.raises(ValueError, match=".svg"):
        save_kernel_network_svg([layer], [], tmp_path / "image.png")
