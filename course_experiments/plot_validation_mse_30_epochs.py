"""Render the verified 30-epoch histories as a report-ready TikZ figure."""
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

histories = defaultdict(list)
with (Path(__file__).resolve().parent / "results/validation_mse_30_epochs/validation_mse.csv").open() as f:
    for row in csv.DictReader(f):
        histories[row["method"]].append((int(row["epoch"]), float(row["validation_mse"])))

output = [r"\begin{tikzpicture}[x=.027\textwidth,y=14mm,font=\small]"]
output.extend([
    r"\foreach \y/\label in {-4/{10^{-4}},-3/{10^{-3}},-2/{10^{-2}},-1/{10^{-1}}}{",
    r"  \draw[black!17] (0,\y) -- (31,\y);",
    r"  \node[left] at (0,\y) {$\label$};",
    "}",
    r"\draw[black!70] (0,-1) -- (0,-4) -- (31,-4);",
    r"\foreach \x in {1,5,10,15,20,25,30}{",
    r"  \draw[black!70] (\x,-4) -- (\x,-4.07);",
    r"  \node[below] at (\x,-4.07) {\x};",
    "}",
    r"\node[below] at (15.5,-4.38) {Epoch};",
    r"\node[rotate=90] at (-3.6,-2.5) {Normalized validation MSE};",
])
for index, (method, label, style) in enumerate(METHODS):
    values = histories[method]
    assert [epoch for epoch, _ in values] == list(range(1, 31)), method
    assert all(1e-4 <= value <= 1e-1 for _, value in values), method
    coordinates = " ".join(f"({epoch},{math.log10(value):.6f})" for epoch, value in values)
    output.append(rf"\draw[{style}] plot coordinates {{{coordinates}}};")
    x = (index % 3) * 10.4
    y = -.66 + (2 - index // 3) * .31
    output.append(rf"\draw[{style}] ({x:g},{y:g}) -- ({x + 1.45:g},{y:g});")
    output.append(rf"\node[right,font=\footnotesize] at ({x + 1.45:g},{y:g}) {{{label}}};")
output.append(r"\end{tikzpicture}")
Path(sys.argv[1]).write_text("\n".join(output) + "\n", encoding="utf-8")