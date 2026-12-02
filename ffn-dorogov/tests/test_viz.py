"""Проверки SVG по независимым формулам адресации и фактическим координатам портов."""

from math import prod
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ffn import Cooley_Tukey_in_time_Topology, invTopology, render_svg, save_svg

NS = {"s": "http://www.w3.org/2000/svg"}
DIMENSIONS = [
    ([2, 2, 2], [2, 2, 2]),
    ([2, 3, 2], [3, 2, 4]),
    ([2], [3]),
    ([1, 2, 1], [2, 1, 3]),
    ([1], [1]),
]


def _expected_contacts(P, G):
    """Построить связи Кули–Тьюки целочисленной арифметикой без функций проекта."""
    edges = set()
    for m, (p, g) in enumerate(zip(P, G, strict=True)):
        prefix, suffix = prod(G[:m]), prod(P[m + 1 :])
        for z in range(prefix * suffix):
            future, past = divmod(z, prefix)
            for u in range(p):
                for v in range(g):
                    source = past + prefix * (u + p * future)
                    target = past + prefix * (v + g * future)
                    edges.add((m, z, u, v, source, target))
    return edges


def _contact_edges(root):
    keys = (
        "layer",
        "module",
        "input-port",
        "output-port",
        "input-address",
        "output-address",
    )
    return [
        tuple(int(line.attrib[f"data-{key}"]) for key in keys)
        for line in root.findall("s:g[@id='connections']/s:line", NS)
    ]


@pytest.mark.parametrize(("P", "G"), DIMENSIONS)
def test_contact_graph_against_independent_addresses(P, G):
    root = ET.fromstring(render_svg(P, G))
    actual = _contact_edges(root)
    assert set(actual) == _expected_contacts(P, G)
    assert len(actual) == len(set(actual))
    nodes = root.findall("s:g[@id='contacts']/s:g", NS)
    expected = {
        (boundary, address)
        for boundary in range(len(P) + 1)
        for address in range(prod(G[:boundary]) * prod(P[boundary:]))
    }
    assert {
        (int(node.attrib["data-boundary"]), int(node.attrib["data-address"]))
        for node in nodes
    } == expected
    for node in nodes:
        label = node.find("s:text", NS)
        assert label is not None
        assert label.attrib["fill"] == "black"
    assert f"Слой {len(P) - 1}" in [node.text for node in root.findall("s:text", NS)]


@pytest.mark.parametrize("mode", ["contacts", "modules"])
def test_zero_based_layer_labels(mode):
    root = ET.fromstring(render_svg([2, 2, 2], [2, 2, 2], mode=mode))
    labels = [node.text or "" for node in root.findall("s:text", NS)]
    assert [label for label in labels if label.startswith("Слой ")] == [
        "Слой 0",
        "Слой 1",
        "Слой 2",
    ]
    assert "⟨u₀u₁u₂⟩ → ⟨v₀u₁u₂⟩ → ⟨v₀v₁u₂⟩ → ⟨v₀v₁v₂⟩" in labels
    assert not any(label.startswith("Модуль: слой, номер") for label in labels)
    description = root.findtext("s:desc", namespaces=NS)
    assert description is not None
    assert "Слои, модули и контакты нумеруются от 0." in description


@pytest.mark.parametrize("mode", ["contacts", "modules"])
def test_small_diagram_uses_space_below_layer_heading(mode):
    root = ET.fromstring(render_svg([2], [2], mode=mode))
    heading = next(node for node in root.findall("s:text", NS) if node.text == "Слой 0")
    contacts = root.findall("s:g[@id='contacts']/s:g/s:circle", NS)
    first_contact_top = min(
        float(contact.attrib["cy"]) - float(contact.attrib["r"]) for contact in contacts
    )
    heading_bottom = float(heading.attrib["y"]) + float(heading.attrib["font-size"]) / 2
    assert 0 < first_contact_top - heading_bottom <= 24


@pytest.mark.parametrize(("P", "G"), DIMENSIONS)
def test_module_connections_and_port_positions(P, G):
    root = ET.fromstring(render_svg(P, G, mode="modules"))
    expected_inputs, expected_outputs = {}, {}
    for m, z, u, v, source, target in _expected_contacts(P, G):
        expected_inputs[m, source] = z, u
        expected_outputs[m, target] = z, v
    modules = {
        (int(node.attrib["data-layer"]), int(node.attrib["data-module"])): node
        for node in root.findall("s:g[@id='modules']/s:g", NS)
    }
    assert len(modules) == sum(prod(G[:m]) * prod(P[m + 1 :]) for m in range(len(P)))
    assert {m for m, _ in modules} == set(range(len(P)))
    ports = {}
    for (m, z), node in modules.items():
        assert node.attrib["id"] == f"m{m}-{z}"
        assert node.findtext("s:text", namespaces=NS) == f"{m}, {z}"
        title = node.findtext("s:title", namespaces=NS)
        assert title is not None
        assert title.startswith(f"Слой {m}, модуль {z}:")
        for circle in node.findall("s:circle", NS):
            kind = circle.attrib["data-kind"]
            port = int(circle.attrib["data-port"])
            address = int(circle.attrib["data-address"])
            expected = expected_inputs if kind == "input" else expected_outputs
            assert expected[m, address] == (z, port)
            ports[m, z, kind, port] = (
                float(circle.attrib["cx"]),
                float(circle.attrib["cy"]),
            )
    lines = root.findall("s:g[@id='connections']/s:line", NS)
    sizes = [prod(G[:b]) * prod(P[b:]) for b in range(len(P) + 1)]
    assert len(lines) == sum(sizes)
    assert {
        (int(line.attrib["data-boundary"]), int(line.attrib["data-address"]))
        for line in lines
    } == {(b, address) for b, count in enumerate(sizes) for address in range(count)}
    for line in lines:
        b, address = int(line.attrib["data-boundary"]), int(line.attrib["data-address"])
        for source in (True, False):
            if (source and b == 0) or (not source and b == len(P)):
                contact = root.find(
                    f"s:g[@id='contacts']/s:g[@id='b{b}-{address}']/s:circle", NS
                )
                assert contact is not None
                point = float(contact.attrib["cx"]), float(contact.attrib["cy"])
            else:
                m, kind = (b - 1, "output") if source else (b, "input")
                expected = expected_outputs if source else expected_inputs
                z, port = expected[m, address]
                prefix = "from" if source else "to"
                assert int(line.attrib[f"data-{prefix}-module"]) == z
                assert int(line.attrib[f"data-{prefix}-port"]) == port
                point = ports[m, z, kind, port]
            suffix = "1" if source else "2"
            actual = float(line.attrib[f"x{suffix}"]), float(line.attrib[f"y{suffix}"])
            assert actual == pytest.approx(point)


def _reversed_topology(P, G, m):
    """Задать компактную топологию с обратным порядком разрядов во всех словах."""
    Tu, Tv, Tz, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
    return Tu[::-1], Tv[::-1], Tz[::-1], Ui, Vi


def test_custom_compact_topology_against_inverse_mapping():
    P, G = [2, 3, 2], [3, 2, 4]
    expected = set()
    for m in range(len(P)):
        for z in range(prod(G[:m]) * prod(P[m + 1 :])):
            for u in range(P[m]):
                for v in range(G[m]):
                    _, _, source, target, _, _ = invTopology(
                        P, G, m, z, u, v, _reversed_topology
                    )
                    expected.add((m, z, u, v, source, target))
    root = ET.fromstring(render_svg(P, G, _reversed_topology))
    assert set(_contact_edges(root)) == expected
    assert expected != _expected_contacts(P, G)
    modules = ET.fromstring(render_svg(P, G, _reversed_topology, mode="modules"))
    for node in modules.findall("s:g[@id='modules']/s:g", NS):
        m, z = int(node.attrib["data-layer"]), int(node.attrib["data-module"])
        for port in node.findall("s:circle", NS):
            index = int(port.attrib["data-port"])
            kind = port.attrib["data-kind"]
            matching = {
                edge[4 if kind == "input" else 5]
                for edge in expected
                if edge[:2] == (m, z) and edge[2 if kind == "input" else 3] == index
            }
            assert matching == {int(port.attrib["data-address"])}


@pytest.mark.parametrize("mode", ["contacts", "modules"])
def test_scale_preserves_geometry_and_xml_escapes_titles(mode):
    title = 'Сеть <2 × 3> & "ядра"\nПример'
    root = ET.fromstring(render_svg([2], [3], mode=mode, title=title))
    scaled = ET.fromstring(render_svg([2], [3], mode=mode, title=title, scale=2.5))
    for key in ("width", "height"):
        assert float(scaled.attrib.pop(key)) == 2.5 * float(root.attrib.pop(key))
    assert ET.tostring(root) == ET.tostring(scaled)
    label = root.find("s:title", NS)
    assert label is not None
    assert label.text == 'Сеть <2 × 3> & "ядра" Пример'
    assert root.attrib["aria-label"] == label.text


def test_numpy_dimensions_and_input_preservation():
    P, G = np.array([2, 3]), np.array([3, 2])
    before_p, before_g = P.copy(), G.copy()
    root = ET.fromstring(render_svg(P, G))
    assert set(_contact_edges(root)) == _expected_contacts(P.tolist(), G.tolist())
    np.testing.assert_array_equal(P, before_p)
    np.testing.assert_array_equal(G, before_g)


def test_long_header_has_an_explicit_svg_text_width():
    title = "W" * 150
    root = ET.fromstring(render_svg([2], [3], title=title))
    heading = root.find("s:text", NS)
    assert heading is not None
    assert heading.text == title
    assert heading.attrib["lengthAdjust"] == "spacingAndGlyphs"
    assert float(heading.attrib["textLength"]) == float(root.attrib["width"]) - 48


@pytest.mark.parametrize("mode", ["contacts", "modules"])
def test_invalid_topologies_are_not_drawn(mode):
    def malformed(P, G, m):
        Tu, Tv, _, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
        return Tu, Tv, [], Ui, Vi

    def noncompact(P, G, m):
        Tu, Tv, Tz, Ui, Vi = Cooley_Tukey_in_time_Topology(P, G, m)
        return (Tu[::-1] if m == 1 else Tu), Tv, Tz, Ui, Vi

    with pytest.raises(ValueError, match="regular layer"):
        render_svg([2, 2], [2, 2], malformed, mode=mode)
    with pytest.raises(ValueError, match="interlayer permutation"):
        render_svg([2, 2], [2, 2], noncompact, mode=mode)


@pytest.mark.parametrize(
    ("P", "G"), [([], []), ([2], [2, 3]), ([0], [2]), ([True], [2])]
)
def test_invalid_dimensions(P, G):
    with pytest.raises(ValueError):
        render_svg(P, G)


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf"), 1e308, True, "2"])
def test_invalid_scales(scale):
    with pytest.raises(ValueError, match="scale"):
        render_svg([2], [3], scale=scale)


@pytest.mark.parametrize("mode", ["other", None, 1])
def test_invalid_mode(mode):
    with pytest.raises(ValueError, match="mode"):
        render_svg([2], [3], mode=mode)


def test_save_svg_creates_directories_and_preserves_utf8(tmp_path):
    output = tmp_path / "рисунки" / "сеть.SVG"
    assert save_svg([2], [3], output, mode="modules") == output
    assert output.read_text(encoding="utf-8") == render_svg([2], [3], mode="modules")
    save_svg([2], [3], output)
    assert output.read_text(encoding="utf-8") == render_svg([2], [3])
    with pytest.raises(ValueError, match=".svg"):
        save_svg([2], [3], tmp_path / "image.png")
    invalid = tmp_path / "не создавать" / "сеть.svg"
    with pytest.raises(ValueError):
        save_svg([0], [3], invalid)
    assert not invalid.parent.exists()
