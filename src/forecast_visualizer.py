"""Standalone SVG renderers for virtual reward/P&L projections."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

WIDTH, HEIGHT = 1080, 760


def _polyline(values: list[float], x0: float, y0: float, width: float, height: float,
              *, low: float | None = None, high: float | None = None) -> str:
    if not values:
        return ""
    floor = min(values) if low is None else low
    ceiling = max(values) if high is None else high
    span = max(ceiling - floor, 1e-9)
    return " ".join(
        f"{x0 + width * i / max(1, len(values) - 1):.2f},{y0 + height - ((value-floor)/span)*height:.2f}"
        for i, value in enumerate(values)
    )


def write_forecast_svg(result: dict[str, Any], path: str | Path) -> Path:
    if result.get("kind") != "virtual_learning_economy_forecast" or not result.get("is_prediction"):
        raise ValueError("input must be a virtual learning economy forecast")
    points = result.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("forecast points are missing")
    x0, graph_w = 100, 900
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<style>text{font-family:system-ui,sans-serif;fill:#172033}.title{font-size:26px;font-weight:700}.label{font-size:16px}.small{font-size:12px}.axis{stroke:#aab4c4;stroke-width:1}.line1{fill:none;stroke:#2563eb;stroke-width:3}.line2{fill:none;stroke:#08916e;stroke-width:3}.line3{fill:none;stroke:#c17b18;stroke-width:3}.line4{fill:none;stroke:#8b5cf6;stroke-width:3}</style>',
        '<text x="50" y="42" class="title">DC-M01 virtual learning forecast (not measured outcome)</text>',
    ]
    panels = [
        ("Net P/L balance", 85, 145),
        ("Reward balance and operating cost", 315, 145),
        ("Learning weight and expected accuracy", 545, 145),
    ]
    for title, top, height in panels:
        parts.append(f'<text x="50" y="{top - 18}" class="label">{html.escape(title)}</text>')
        parts.append(f'<line x1="{x0}" y1="{top+height}" x2="{x0+graph_w}" y2="{top+height}" class="axis"/>')
        if top == 85:
            values = [float(row["balance"]) for row in points]
            low, high = min(0.0, min(values)), max(0.0, max(values))
            parts.append(f'<polyline points="{_polyline(values,x0,top,graph_w,height,low=low,high=high)}" class="line1"/>')
            parts.append(f'<text x="50" y="{top+height+22}" class="small">range {low:.3f} to {high:.3f}</text>')
        elif top == 315:
            reward = [float(row["reward_balance"]) for row in points]
            costs = [float(row["total_cost"]) for row in points]
            low, high = min(0.0, min(reward), min(costs)), max(0.0, max(reward), max(costs))
            parts.append(f'<polyline points="{_polyline(reward,x0,top,graph_w,height,low=low,high=high)}" class="line2"/>')
            parts.append(f'<polyline points="{_polyline(costs,x0,top,graph_w,height,low=low,high=high)}" class="line3"/>')
            parts.append('<text x="820" y="290" class="small">green: reward / amber: cost (shared scale)</text>')
        else:
            weight = [float(row["learning_weight"]) for row in points]
            accuracy = [row["expected_accuracy"] for row in points]
            parts.append(f'<polyline points="{_polyline(weight,x0,top,graph_w,height,low=1.0,high=1.5)}" class="line4"/>')
            if all(value is not None for value in accuracy):
                parts.append(f'<polyline points="{_polyline([float(v) for v in accuracy],x0,top,graph_w,height,low=0.0,high=1.0)}" class="line2"/>')
                parts.append('<text x="820" y="520" class="small">purple: learning weight (1.0..1.5) / green: accuracy (0..1)</text>')
            else:
                parts.append('<text x="820" y="520" class="small">purple: learning weight / accuracy unavailable</text>')
    final = result.get("final", {})
    legacy = result.get("legacy_attempt_balance")
    legacy_text = "not available" if legacy is None else f"{float(legacy):.3f} (separate legacy attempt account)"
    parts.append(
        f'<text x="50" y="740" class="small">scenarios={len(points)-1} | projected tasks={result.get("projected_task_count",0)} | task P/L={float(final.get("balance",0)):.3f} | reward={float(final.get("reward_balance",0)):.3f} | cost={float(final.get("total_cost",0)):.3f} | legacy attempt P/L={legacy_text}</text>'
    )
    parts.append("</svg>")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return destination


def write_forecast_comparison_svg(comparison: dict[str, Any], path: str | Path) -> Path:
    if comparison.get("kind") != "dc_m01_forecast_scenario_comparison":
        raise ValueError("input must be a DC-M01 scenario comparison")
    curves = comparison.get("balance_curves")
    x_values = comparison.get("x_new_tasks")
    if not isinstance(curves, dict) or not isinstance(x_values, list) or not x_values:
        raise ValueError("comparison curves or x values are missing")
    names = [("conservative", "Conservative", "line1"),
             ("moderate", "Moderate", "line2"),
             ("optimistic", "Optimistic", "line3")]
    selected = []
    for key, label, css in names:
        values = curves.get(key)
        if not isinstance(values, list) or len(values) != len(x_values):
            raise ValueError(f"invalid {key} curve")
        selected.append((label, css, [float(value) for value in values]))
    low = min(0.0, *(min(values) for _, _, values in selected))
    high = max(0.0, *(max(values) for _, _, values in selected))
    x0, y0, graph_w, graph_h = 110, 120, 900, 470
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<style>text{font-family:system-ui,sans-serif;fill:#172033}.title{font-size:26px;font-weight:700}.label{font-size:15px}.small{font-size:12px}.axis{stroke:#aab4c4;stroke-width:1}.line1{fill:none;stroke:#2563eb;stroke-width:3}.line2{fill:none;stroke:#08916e;stroke-width:3}.line3{fill:none;stroke:#c17b18;stroke-width:3}</style>',
        '<text x="50" y="42" class="title">DC-M01 task-level P/L — conditional scenarios</text>',
        f'<text x="50" y="75" class="small">150,000 future tasks | measured starting accuracy={float(comparison["measured_baseline"]["accuracy"])*100:.2f}% | break-even={float(comparison["measured_baseline"]["break_even_accuracy"])*100:.2f}%</text>',
    ]
    zero_y = y0 + graph_h - ((0.0 - low) / max(high - low, 1e-9)) * graph_h
    parts.append(f'<line x1="{x0}" y1="{zero_y:.2f}" x2="{x0+graph_w}" y2="{zero_y:.2f}" class="axis"/>')
    for label, css, values in selected:
        parts.append(f'<polyline points="{_polyline(values,x0,y0,graph_w,graph_h,low=low,high=high)}" class="{css}"/>')
    for index, value in enumerate(x_values):
        x = x0 + graph_w * index / max(1, len(x_values) - 1)
        parts.append(f'<text x="{x-18:.2f}" y="{y0+graph_h+24}" class="small">{int(value/1000)}k</text>')
    for index, (label, css, values) in enumerate(selected):
        y = 112 + index * 24
        parts.append(f'<line x1="790" y1="{y}" x2="830" y2="{y}" class="{css}"/>')
        parts.append(f'<text x="840" y="{y+5}" class="small">{html.escape(label)}: {values[-1]:+.1f}</text>')
    baseline = comparison["measured_baseline"]
    legacy = baseline.get("legacy_attempt_balance")
    parts.append(
        f'<text x="50" y="710" class="small">Task-level terminal reward (+1/-1) minus operating cost. Legacy per-attempt P/L={float(legacy):.2f} is kept separate; no live ledger mutation.</text>'
    )
    parts.append("</svg>")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return destination
