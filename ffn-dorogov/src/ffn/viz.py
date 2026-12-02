"""Граф контактов и схема ядер регулярной или нерегулярной сети в формате SVG."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real
from pathlib import Path
from typing import Literal
from xml.etree.ElementTree import Element, SubElement, indent, tostring

from .extensions import _positions, _ranks, _regular_layers
from .structure import KernelLayer, _LayerContacts, _network_contacts
from .topology import (
    Cooley_Tukey_in_time_Topology,
    IntVector,
    TopologyFunction,
    _dimensions,
)

__all__ = [
    "render_svg",
    "save_svg",
    "render_kernel_network_svg",
    "save_kernel_network_svg",
]

_TEXT = "#24384c"
_INPUT = "#087f8c"
_OUTPUT = "#c56535"
_LAYER_HEADING_Y = 136
_CONTACT_RADIUS = 14
_TERMINAL_RADIUS = 5.5
_PORT_RADIUS = 4
_CONTACT_FONT_SIZE = 12
_SUBSCRIPTS = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def _module_size(m: int, layer: _LayerContacts) -> tuple[float, float]:
    """Оставить место для подписи и различимых портов прямоугольного ядра."""
    label_length = len(f"{m}, {len(layer.inputs) - 1}")
    return max(76, 8.4 * label_length + 16), max(
        34, 11 * (max(map(len, (*layer.inputs, *layer.outputs))) + 1)
    )


@dataclass(frozen=True)
class _Layout:
    """Размеры в координатах SVG, не зависящие от масштаба документа."""

    width: float
    height: float
    plot_height: float
    spacing: float
    plot_top: float
    diagram_bottom: float

    def point(self, column: int, row: int, count: int) -> tuple[float, float]:
        """Разместить контакт или центр модуля равномерно по высоте столбца."""
        return 70 + column * self.spacing, self.plot_top + (
            row + 0.5
        ) * self.plot_height / count


def _layout(layers: Sequence[_LayerContacts], sizes: list[int], mode: str) -> _Layout:
    plot_height = max(384, max(sizes) * 32)
    spacing, columns = 220, len(layers)
    if mode == "modules":
        boxes = [_module_size(m, layer) for m, layer in enumerate(layers)]
        module_columns = [
            (len(layer.inputs), box_height)
            for layer, (_, box_height) in zip(layers, boxes, strict=True)
        ]
        plot_height = max(
            plot_height, max(count * (height + 18) for count, height in module_columns)
        )
        column_items = [
            (sizes[0], _CONTACT_FONT_SIZE),
            *module_columns,
            (sizes[-1], _CONTACT_FONT_SIZE),
        ]
        spacing = max(185, max(box[0] for box in boxes) + 80)
        columns += 1
    else:
        column_items = [(size, 2 * _CONTACT_RADIUS) for size in sizes]
    # Половина крайней ячейки в редком столбце может быть намного выше объекта.
    # Убираем общий пустой участок, оставляя 1 единицу для обводки.
    inset = min(
        (plot_height / count - item_height) / 2 - 1
        for count, item_height in column_items
    )
    plot_top = _LAYER_HEADING_Y + 22 - inset
    diagram_bottom = plot_top + plot_height - inset
    return _Layout(
        width=140 + columns * spacing,
        height=diagram_bottom + (44 if mode == "modules" else 24),
        plot_height=plot_height,
        spacing=spacing,
        plot_top=plot_top,
        diagram_bottom=diagram_bottom,
    )


def _add(parent: Element, tag: str, **attributes: str | float | int) -> Element:
    """Создать SVG-элемент; экранирование текста и атрибутов выполняет ElementTree."""
    return SubElement(
        parent,
        tag,
        {
            key.replace("_", "-"): f"{value:g}"
            if isinstance(value, float)
            else str(value)
            for key, value in attributes.items()
        },
    )


def _text(
    parent: Element, x: float, y: float, text: str, **attributes: str | float | int
) -> Element:
    """Добавить текст с вертикальным выравниванием по центру строки."""
    node = _add(parent, "text", x=x, y=y, dominant_baseline="middle", **attributes)
    node.text = text
    return node


def _word(word: tuple[int | None, ...], boundary: int) -> str:
    """Представить коды разрядов символами с номерами слоёв от нуля."""
    return (
        "⟨"
        + "".join(
            (
                f"e{boundary - 1}"
                if code is None
                else f"{'u' if code > 0 else 'v'}{abs(code) - 1}"
            ).translate(_SUBSCRIPTS)
            for code in word
        )
        + "⟩"
    )


def _header(
    svg: Element,
    layout: _Layout,
    layers: Sequence[_LayerContacts],
    sizes: list[int],
    dimensions: str,
    fields: str,
    mode: str,
    title: str,
) -> None:
    """Добавить название, размерности, слова и подписи слоёв без обрезки текста."""
    kind = "Граф контактов" if mode == "contacts" else "Схема модулей"
    lines = [
        (28, title, 18),
        (53, f"{kind} · Входов: {sizes[0]} · Выходов: {sizes[-1]}", 12),
        (77, dimensions, 12),
        (101, fields, 12),
    ]
    for y, text, size in lines:
        font_size = min(size, (layout.width - 48) / (0.65 * max(1, len(text))))
        label = _text(svg, 24, y, text, font_size=font_size)
        if font_size < size:
            # Оценка по числу символов не учитывает широкие глифы вроде W.
            label.set("textLength", f"{layout.width - 48:g}")
            label.set("lengthAdjust", "spacingAndGlyphs")
    headings = [(70, "Вход"), (layout.width - 70, "Выход")]
    headings.extend(
        (70 + (m + (0.5 if mode == "contacts" else 1)) * layout.spacing, f"Слой {m}")
        for m in range(len(layers))
    )
    for x, label in headings:
        _text(
            svg,
            x,
            _LAYER_HEADING_Y,
            label,
            text_anchor="middle",
            font_size=14,
            font_weight="bold",
            fill="#264d75",
        )


def _line(
    parent: Element,
    source: tuple[float, float],
    target: tuple[float, float],
    **attributes: str | float | int,
) -> None:
    """Соединить две точки с сохранением адресных атрибутов связи."""
    _add(
        parent,
        "line",
        x1=source[0],
        y1=source[1],
        x2=target[0],
        y2=target[1],
        **attributes,
    )


def _contact_edges(
    parent: Element, layout: _Layout, layers: Sequence[_LayerContacts], sizes: list[int]
) -> None:
    """Показать все P[m] × G[m] связей каждого модуля, обрезая их по окружностям."""
    for m, layer in enumerate(layers):
        for z, (inputs, outputs) in enumerate(
            zip(layer.inputs, layer.outputs, strict=True)
        ):
            for u, source in enumerate(inputs):
                x1, y1 = layout.point(m, source, sizes[m])
                for v, target in enumerate(outputs):
                    x2, y2 = layout.point(m + 1, target, sizes[m + 1])
                    distance = hypot(x2 - x1, y2 - y1)
                    trim = _CONTACT_RADIUS / distance
                    dx, dy = (x2 - x1) * trim, (y2 - y1) * trim
                    _line(
                        parent,
                        (x1 + dx, y1 + dy),
                        (x2 - dx, y2 - dy),
                        data_layer=m,
                        data_module=z,
                        data_input_port=u,
                        data_output_port=v,
                        data_input_address=source,
                        data_output_address=target,
                    )


def _port(
    layout: _Layout, m: int, z: int, port: int, layer: _LayerContacts, *, output: bool
) -> tuple[float, float]:
    """Вычислить точку на боковой стороне модуля для линии и кружка порта."""
    x, y = layout.point(m + 1, z, len(layer.inputs))
    width, height = _module_size(m, layer)
    count = len(layer.outputs[z] if output else layer.inputs[z])
    return x + (width / 2 if output else -width / 2), y - height / 2 + (
        port + 1
    ) * height / (count + 1)


def _module_edges(
    parent: Element, layout: _Layout, layers: Sequence[_LayerContacts], sizes: list[int]
) -> None:
    """Соединить внешние контакты и порты соседних слоёв по глобальному адресу."""
    for z, inputs in enumerate(layers[0].inputs):
        for u, address in enumerate(inputs):
            _line(
                parent,
                layout.point(0, address, sizes[0]),
                _port(layout, 0, z, u, layers[0], output=False),
                data_boundary=0,
                data_address=address,
                data_to_module=z,
                data_to_port=u,
            )
    for m, (layer, next_layer) in enumerate(zip(layers, layers[1:], strict=False)):
        destinations = {
            address: (z, u)
            for z, inputs in enumerate(next_layer.inputs)
            for u, address in enumerate(inputs)
        }
        for z, outputs in enumerate(layer.outputs):
            for v, address in enumerate(outputs):
                target, u = destinations[address]
                _line(
                    parent,
                    _port(layout, m, z, v, layer, output=True),
                    _port(layout, m + 1, target, u, next_layer, output=False),
                    data_boundary=m + 1,
                    data_address=address,
                    data_from_module=z,
                    data_from_port=v,
                    data_to_module=target,
                    data_to_port=u,
                )
    for z, outputs in enumerate(layers[-1].outputs):
        for v, address in enumerate(outputs):
            _line(
                parent,
                _port(layout, len(layers) - 1, z, v, layers[-1], output=True),
                layout.point(len(layers) + 1, address, sizes[-1]),
                data_boundary=len(layers),
                data_address=address,
                data_from_module=z,
                data_from_port=v,
            )


def _contacts(svg: Element, layout: _Layout, sizes: list[int], mode: str) -> None:
    """Нарисовать контакты с адресами в центре либо снаружи схемы модулей."""
    group = _add(
        svg, "g", id="contacts", fill="white", stroke="#396a9c", stroke_width=1.3
    )
    fields = (
        list(enumerate(sizes))
        if mode == "contacts"
        else [(0, sizes[0]), (len(sizes), sizes[-1])]
    )
    for column, count in fields:
        for address in range(count):
            x, y = layout.point(column, address, count)
            boundary = (
                column if mode == "contacts" else (0 if column == 0 else len(sizes) - 1)
            )
            node = _add(
                group,
                "g",
                id=f"b{boundary}-{address}",
                data_boundary=boundary,
                data_address=address,
            )
            _add(node, "title").text = f"Контакт {address}, граница {boundary}"
            radius = _CONTACT_RADIUS if mode == "contacts" else _TERMINAL_RADIUS
            _add(node, "circle", cx=x, cy=y, r=radius)
            offset = 0 if mode == "contacts" else (-12 if column == 0 else 12)
            anchor = (
                "middle" if mode == "contacts" else ("end" if column == 0 else "start")
            )
            label = str(address)
            _text(
                node,
                x + offset,
                y,
                label,
                text_anchor=anchor,
                font_size=min(_CONTACT_FONT_SIZE, 24 / (0.65 * len(label))),
                fill="black" if mode == "contacts" else _TEXT,
                stroke="none",
            )


def _modules(svg: Element, layout: _Layout, layers: Sequence[_LayerContacts]) -> None:
    """Нарисовать модули, их номера и отдельные входные и выходные порты."""
    group = _add(svg, "g", id="modules")
    for m, layer in enumerate(layers):
        width, height = _module_size(m, layer)
        for z, (inputs, outputs) in enumerate(
            zip(layer.inputs, layer.outputs, strict=True)
        ):
            x, y = layout.point(m + 1, z, len(layer.inputs))
            node = _add(group, "g", id=f"m{m}-{z}", data_layer=m, data_module=z)
            _add(
                node, "title"
            ).text = f"Слой {m}, модуль {z}: {len(inputs)} → {len(outputs)}"
            _add(
                node,
                "rect",
                x=x - width / 2,
                y=y - height / 2,
                width=width,
                height=height,
                fill="#edf3fa",
                stroke="#76527e",
                stroke_width=1.4,
            )
            _text(
                node,
                x,
                y,
                f"{m}, {z}",
                text_anchor="middle",
                font_size=14,
                font_family="DejaVu Sans Mono, monospace",
            )
            for output, addresses in ((False, inputs), (True, outputs)):
                for port, address in enumerate(addresses):
                    px, py = _port(layout, m, z, port, layer, output=output)
                    circle = _add(
                        node,
                        "circle",
                        cx=px,
                        cy=py,
                        r=_PORT_RADIUS,
                        fill=_OUTPUT if output else _INPUT,
                        data_kind="output" if output else "input",
                        data_port=port,
                        data_address=address,
                    )
                    kind = "Выход" if output else "Вход"
                    _add(circle, "title").text = f"{kind} {port}, контакт {address}"
    y = layout.diagram_bottom + 20
    for x, color, label in (
        (70, _INPUT, "Вход модуля"),
        (255, _OUTPUT, "Выход модуля"),
    ):
        _add(svg, "circle", cx=x, cy=y, r=_PORT_RADIUS, fill=color)
        _text(svg, x + 10, y, label, font_size=12)


def render_svg(
    P: IntVector,
    G: IntVector,
    Topology: TopologyFunction = Cooley_Tukey_in_time_Topology,
    *,
    R: IntVector | None = None,
    A: IntVector | None = None,
    mode: Literal["contacts", "modules"] = "contacts",
    scale: float = 1.0,
    title: str = "Регулярная сеть",
) -> str:
    """Представить компактную регулярную сеть самостоятельным SVG-документом.

    Аргументы:
        P: Положительные входные основания, по одному на слой.
        G: Положительные выходные основания той же длины, что и P.
        Topology: Функция, возвращающая Tu, Tv, Tz, Ui, Vi для слоя от 0.
        R: L + 1 рангов границ; без аргумента все равны 1.
        A: L + 1 позиций расширения от 0 до L; без аргумента равны L.
        mode: «contacts» — контакты и все внутренние связи модулей;
            «modules» — прямоугольные модули, порты и межслойные связи.
        scale: Положительный конечный масштаб ширины и высоты документа.
            Координаты viewBox и пропорции рисунка сохраняются.
        title: Заголовок рисунка; переводы строк заменяются пробелами.

    Возвращает:
        SVG-текст с адресами и слоями от 0 и русскими подписями.
        Веса ядер не требуются; изображается структура всех возможных связей.

    Исключения:
        ValueError: Некорректные размерности, режим, масштаб, слова слоя
            или некомпактная топология, требующая межслойной перестановки.
    """
    p, g = _dimensions(P, G)
    layers = _regular_layers(p, g, Topology, R, A, compact=True)
    words = [layers[0].input_word, *(layer.output_word for layer in layers)]
    dimensions = f"P = {list(p)},  G = {list(g)}"
    if R is not None or A is not None:
        dimensions += (
            f",  R = {list(_ranks(R, len(p)))},  A = {list(_positions(A, len(p)))}"
        )
    return _render_network(
        layers,
        dimensions,
        " → ".join(_word(word, b) for b, word in enumerate(words)),
        "регулярной",
        mode,
        scale,
        title,
    )


def _render_network(
    layers: Sequence[_LayerContacts],
    dimensions: str,
    fields: str,
    network_kind: str,
    mode: str,
    scale: float,
    title: str,
) -> str:
    """Нарисовать общую контактную модель с уже проверенной адресацией."""
    if mode not in ("contacts", "modules"):
        raise ValueError("mode must be 'contacts' or 'modules'")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, Real)
        or not isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("scale must be a positive finite number")
    sizes = [
        sum(map(len, layers[0].inputs)),
        *(sum(map(len, layer.outputs)) for layer in layers),
    ]
    layout = _layout(layers, sizes, mode)
    if not all(isfinite(value * scale) for value in (layout.width, layout.height)):
        raise ValueError("scale produces nonfinite SVG dimensions")
    title = " ".join(title.split())
    svg = Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "version": "1.1",
            "width": f"{layout.width * scale:g}",
            "height": f"{layout.height * scale:g}",
            "viewBox": f"0 0 {layout.width:g} {layout.height:g}",
            "role": "img",
            "aria-label": title,
            "font-family": "DejaVu Sans, sans-serif",
            "fill": _TEXT,
        },
    )
    _add(svg, "title").text = title
    kind = "Граф контактов" if mode == "contacts" else "Схема модулей"
    _add(svg, "desc").text = (
        f"{kind} {network_kind} сети; "
        f"слоёв: {len(layers)}, входов: {sizes[0]}, выходов: {sizes[-1]}. "
        "Слои, модули и контакты нумеруются от 0."
    )
    _add(svg, "rect", width="100%", height="100%", fill="white")
    _header(svg, layout, layers, sizes, dimensions, fields, mode, title)
    connections = _add(
        svg,
        "g",
        id="connections",
        stroke="#183b62" if mode == "contacts" else "#255c83",
        stroke_width=1,
        stroke_opacity=0.9,
        fill="none",
    )
    if mode == "contacts":
        _contact_edges(connections, layout, layers, sizes)
    else:
        _module_edges(connections, layout, layers, sizes)
        _modules(svg, layout, layers)
    _contacts(svg, layout, sizes, mode)
    indent(svg)
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + tostring(svg, encoding="unicode")
        + "\n"
    )


def save_svg(
    P: IntVector,
    G: IntVector,
    output: str | Path,
    Topology: TopologyFunction = Cooley_Tukey_in_time_Topology,
    *,
    R: IntVector | None = None,
    A: IntVector | None = None,
    mode: Literal["contacts", "modules"] = "contacts",
    scale: float = 1.0,
    title: str = "Регулярная сеть",
) -> Path:
    """Сохранить результат render_svg в UTF-8, создавая отсутствующие каталоги.

    Аргументы:
        P: Входные основания сети.
        G: Выходные основания сети.
        output: Путь с расширением .svg; существующий файл перезаписывается.
        Topology: Функция компактной регулярной топологии.
        R: L + 1 рангов границ, включая терминальные поля.
        A: L + 1 позиций разряда расширения от 0 до L.
        mode: Граф контактов «contacts» или схема модулей «modules».
        scale: Положительный конечный масштаб документа.
        title: Заголовок рисунка.

    Возвращает:
        Путь к записанному SVG-файлу.

    Исключения:
        ValueError: Расширение отличается от .svg либо неверны параметры render_svg.
        OSError: Не удалось создать каталог или записать файл.
    """
    svg = render_svg(P, G, Topology, R=R, A=A, mode=mode, scale=scale, title=title)
    return _save_svg(output, svg)


def _save_svg(output: str | Path, svg: str) -> Path:
    """Записать готовый рисунок, сохраняя единый контракт путей и кодировки."""
    destination = Path(output)
    if destination.suffix.lower() != ".svg":
        raise ValueError("output must have the .svg extension")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(svg, encoding="utf-8")
    return destination


def render_kernel_network_svg(
    Layers: Sequence[KernelLayer],
    R: Sequence[IntVector],
    *,
    mode: Literal["contacts", "modules"] = "contacts",
    scale: float = 1.0,
    title: str = "Нерегулярная ядерная сеть",
) -> str:
    """Представить нерегулярную сеть самостоятельным SVG-документом.

    Аргументы:
        Layers: Размерности fP и fG всех ядер по слоям.
        R: Векторы связей с номерами исходных ядер от нуля.
        mode: «contacts» — все связи ядер; «modules» — ядра с портами.
            Каждая единица ранга изображается отдельной межслойной связью.
        scale: Положительный конечный масштаб документа.
        title: Заголовок рисунка; текст экранируется для XML.

    Возвращает:
        SVG-текст. Адреса совпадают с BuildTopology_KernelNetwork;
        переменные размеры ядер учитываются при размещении портов.

    Исключения:
        ValueError: Неверные структура, векторы связей, режим или масштаб.
    """
    layers = _network_contacts(Layers, R)
    dimensions = "Ядер по слоям: " + " → ".join(str(len(layer.fP)) for layer in Layers)
    fields = "fP / fG: " + " → ".join(
        f"{list(layer.fP)} / {list(layer.fG)}" for layer in Layers
    )
    return _render_network(
        layers, dimensions, fields, "нерегулярной", mode, scale, title
    )


def save_kernel_network_svg(
    Layers: Sequence[KernelLayer],
    R: Sequence[IntVector],
    output: str | Path,
    *,
    mode: Literal["contacts", "modules"] = "contacts",
    scale: float = 1.0,
    title: str = "Нерегулярная ядерная сеть",
) -> Path:
    """Сохранить render_kernel_network_svg в UTF-8 по пути output с суффиксом .svg.

    Аргументы Layers, R, mode, scale и title совпадают с одноимёнными
    аргументами render_kernel_network_svg. Недостающие каталоги создаются,
    существующий файл перезаписывается. Возвращается путь записанного файла.
    """
    svg = render_kernel_network_svg(Layers, R, mode=mode, scale=scale, title=title)
    return _save_svg(output, svg)
