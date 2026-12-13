import csv
from pathlib import Path

with open("results/cloud_baseline_comparison.csv") as f:
    rows = list(csv.DictReader(f))

width, height = 900, 520
left, right, top, bottom = 100, 50, 80, 100
plot_w = width - left - right
plot_h = height - top - bottom

maximum = 10000

def y_pos(value):
    return top + (1 - value / maximum) * plot_h

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="450" y="35" text-anchor="middle" font-size="22" font-family="Arial">Baseline vs Semantic Cache</text>'
]

for tick in range(0, 10001, 2000):
    y = y_pos(tick)
    svg.append(f'<line x1="{left}" y1="{y}" x2="{width-right}" y2="{y}" stroke="#dddddd"/>')
    svg.append(f'<text x="{left-12}" y="{y+5}" text-anchor="end" font-size="13" font-family="Arial">{tick}</text>')

group_width = plot_w / len(rows)
bar_width = 45

for i, row in enumerate(rows):
    center = left + (i + 0.5) * group_width

    baseline = int(row["baseline_llm_calls"])
    cache = int(row["cache_llm_calls"])

    for offset, value, color in [
        (-bar_width/2, baseline, "#64748b"),
        (bar_width/2, cache, "#2563eb")
    ]:
        x = center + offset - bar_width/2
        y = y_pos(value)
        h = top + plot_h - y
        svg.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{h}" fill="{color}"/>')
        svg.append(f'<text x="{x+bar_width/2}" y="{y-8}" text-anchor="middle" font-size="11" font-family="Arial">{value}</text>')

    svg.append(f'<text x="{center}" y="{height-bottom+25}" text-anchor="middle" font-size="13" font-family="Arial">{row["threshold"]}</text>')

svg.append('<rect x="290" y="65" width="15" height="15" fill="#64748b"/>')
svg.append('<text x="312" y="78" font-size="13" font-family="Arial">Baseline calls</text>')
svg.append('<rect x="470" y="65" width="15" height="15" fill="#2563eb"/>')
svg.append('<text x="492" y="78" font-size="13" font-family="Arial">Cache-assisted calls</text>')
svg.append(f'<text x="{width/2}" y="{height-25}" text-anchor="middle" font-size="15" font-family="Arial">Similarity Threshold</text>')
svg.append(f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-size="15" font-family="Arial">Number of calls</text>')
svg.append('</svg>')

Path("results/cloud_baseline_graph.svg").write_text("\n".join(svg))

print("Baseline comparison graph created successfully.")
