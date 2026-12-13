import csv
from pathlib import Path

input_file = Path("results/cloud_threshold_comparison.csv")
output_file = Path("results/cloud_threshold_graph.svg")

with input_file.open() as f:
    rows = list(csv.DictReader(f))

width, height = 900, 520
left, right, top, bottom = 90, 40, 80, 90
plot_w = width - left - right
plot_h = height - top - bottom

def x_pos(index):
    return left + index * plot_w / (len(rows) - 1)

def y_pos(value):
    return top + (1 - value) * plot_h

series = [
    ("hit_rate", "Hit Rate"),
    ("precision", "Precision"),
    ("wrong_hit_rate", "False Hit Rate")
]

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="450" y="35" text-anchor="middle" font-size="23" font-family="Arial">Semantic Cache Threshold Evaluation</text>'
]

for tick in range(0, 11, 2):
    value = tick / 10
    y = y_pos(value)
    svg.append(f'<line x1="{left}" y1="{y}" x2="{width-right}" y2="{y}" stroke="#dddddd"/>')
    svg.append(f'<text x="{left-15}" y="{y+5}" text-anchor="end" font-size="13" font-family="Arial">{value:.1f}</text>')

for i, row in enumerate(rows):
    x = x_pos(i)
    svg.append(f'<text x="{x}" y="{height-bottom+28}" text-anchor="middle" font-size="13" font-family="Arial">{row["threshold"]}</text>')

colors = ["#2563eb", "#16a34a", "#dc2626"]

for (key, label), color in zip(series, colors):
    points = []
    for i, row in enumerate(rows):
        x = x_pos(i)
        y = y_pos(float(row[key]))
        points.append(f"{x},{y}")
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
    svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')

svg.append(f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-size="15" font-family="Arial">Similarity Threshold</text>')
svg.append(f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-size="15" font-family="Arial">Metric Value</text>')

for i, ((key, label), color) in enumerate(zip(series, colors)):
    x = 170 + i * 220
    svg.append(f'<line x1="{x}" y1="65" x2="{x+25}" y2="65" stroke="{color}" stroke-width="3"/>')
    svg.append(f'<text x="{x+32}" y="70" font-size="13" font-family="Arial">{label}</text>')

svg.append("</svg>")

output_file.write_text("\n".join(svg))

print("Graph created successfully:", output_file)
print("Source data:", input_file)
