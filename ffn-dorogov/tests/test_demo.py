"""Проверка способов запуска демонстрации в отдельных процессах Python."""

import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["src/ffn/demo.py"], id="script"),
        pytest.param(["-m", "ffn"], id="module"),
    ],
)
def test_demonstration_entry_points(arguments):
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert "Все численные проверки демонстрации пройдены." in result.stdout
    assert "P=[2, 3, 2], G=[3, 2, 2], слой m=1" in result.stdout
    assert result.stdout.count("Максимальная абсолютная ошибка:") == 3


@pytest.mark.parametrize(
    "script",
    sorted(EXAMPLES.glob("[0-9][0-9]-*/example.py")),
    ids=lambda script: script.parent.name,
)
def test_gallery_example_reproduces_topology(script, tmp_path):
    output = tmp_path / "artifacts"
    subprocess.run(
        [sys.executable, str(script), str(output)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        timeout=30,
    )
    for name in ("contacts.svg", "modules.svg", "topology.json"):
        assert (output / name).read_text(encoding="utf-8") == (
            script.parent / name
        ).read_text(encoding="utf-8")

    matrices = json.loads((output / "topology.json").read_text(encoding="utf-8"))[
        "matrices"
    ]
    expected = {
        (layer, source, target, label - 1)
        for layer, matrix in enumerate(matrices)
        for source, row in enumerate(matrix)
        for target, label in enumerate(row)
        if label
    }
    graph = ET.parse(output / "contacts.svg")
    lines = graph.findall("./{*}g[@id='connections']/{*}line")
    keys = ("data-layer", "data-input-address", "data-output-address", "data-module")
    assert len(lines) == len(expected)
    assert {tuple(int(line.attrib[key]) for key in keys) for line in lines} == expected
