import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

METHODS = (
    ("gnn_trainable_fusion", "Fine-tuned GNN", "blue!70!black, very thick"),
    ("original_gnn", "Original GNN", "red!75!black, thick, densely dashed"),
    ("group_mean", "Twin-probe mean", "black!65, thick, densely dotted"),
    ("SOFTS_STAR_adapter", "SOFTS STAR", "violet!85!black, thick, dash dot"),
    ("iTransformer_adapter", "iTransformer", "orange!85!black, thick, dashed"),
    ("reliability_weighted", "Reliability fusion", "teal!75!black, thick"),
    ("gnn_statistics_weights", "Frozen GNN, weights only", "brown!85!black, thick, dash dot dot"),
    ("gnn_cnn_statistics_fusion", "Frozen GNN, full head", "magenta!65!black, thick, densely dotted"),
)


CHANNELS = (
    ("temperature_mae_c", "Temperature (°C)"),
    ("humidity_mae_pp", "Relative humidity (pp)"),
    ("soil_moisture_mae_pp", "Soil moisture (pp)"),
    ("light_mae_lux", "Illuminance (lux)"),
)

csv_path = Path(__file__).resolve().parent / "results/validation_mae_30_epochs/validation_mae.csv"
curves = defaultdict(list)
with csv_path.open(newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        curves[row["method"]].append(row)
assert len(curves) == 8

parts = [r"\begin{tikzpicture}[x=1mm,y=1mm,font=\footnotesize]"]
for panel, (key, label) in enumerate(CHANNELS):
    x_offset = (panel % 2) * 85 + 8
    y_offset = (1 - panel // 2) * 53
    values = [float(row[key]) for method in curves.values() for row in method]
    assert min(values) > 0 and all(map(math.isfinite, values))
    low = math.log10(min(values)) - .09
    high = math.log10(max(values)) + .10
    width, height = 69, 36
    def y(value):
        return (math.log10(value) - low) / (high - low) * height
    parts.append(rf"\begin{{scope}}[shift={{({x_offset},{y_offset})}}]")
    parts.append(rf"\node[font=\small\bfseries] at (34.5,41) {{{label.replace(chr(176), r'$^\circ$')}}};")
    for exponent in range(math.floor(low), math.ceil(high) + 1):
        for multiplier in (1, 2, 5):
            value = multiplier * 10.0**exponent
            position = y(value)
            if 0 <= position <= height:
                color = "black!20" if multiplier == 1 else "black!9"
                parts.append(rf"\draw[{color}] (0,{position:.3f}) -- ({width},{position:.3f});")
                parts.append(rf"\node[left] at (0,{position:.3f}) {{{value:g}}};")
    parts.append(rf"\draw[black!70] (0,{height}) -- (0,0) -- ({width},0);")
    for epoch in (1, 5, 10, 15, 20, 25, 30):
        x = epoch / 30 * width
        parts.append(rf"\draw[black!70] ({x:.3f},0) -- ({x:.3f},-1);")
        parts.append(rf"\node[below] at ({x:.3f},-1) {{{epoch}}};")
    for method, _, style in reversed(METHODS):
        history = curves[method]
        assert [int(row["epoch"]) for row in history] == list(range(1, 31))
        points = " ".join(f'({int(row["epoch"]) / 30 * width:.3f},{y(float(row[key])):.3f})'
                          for row in history)
        parts.append(rf"\draw[{style}] plot coordinates {{{points}}};")
    parts.append(r"\end{scope}")

parts.append(r"\node at (85,-11) {Epoch};")
for index, (_, label, style) in enumerate(METHODS):
    x = (index % 3) * 55 + 4
    y = -18 - (index // 3) * 4.5
    parts.append(rf"\draw[{style}] ({x:g},{y:g}) -- ({x+7:g},{y:g});")
    parts.append(rf"\node[right] at ({x+7:g},{y:g}) {{{label}}};")
parts.append(r"\end{tikzpicture}")
Path(sys.argv[1]).write_text("\n".join(parts) + "\n", encoding="utf-8")
