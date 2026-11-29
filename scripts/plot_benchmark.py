#!/usr/bin/env python3
"""Generate publication-ready SVG + PNG charts and Markdown summary from benchmark CSV."""

import argparse
import csv
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def load_medians(csv_path: Path):
    """Return dict[impl][size] -> row dict with median_kernel_ms, median_total_ms, final_alive, steps."""
    data = defaultdict(dict)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            impl = row["impl"]
            size = int(row["size"])
            data[impl][size] = {
                "steps": int(row["steps"]),
                "warmup": int(row["warmup"]),
                "reps": int(row["reps"]),
                "median_kernel_ms": float(row["median_kernel_ms"]),
                "median_total_ms": float(row["median_total_ms"]),
                "final_alive": int(row["final_alive"]),
            }
    return data


def svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def svg_header(width: int, height: int, title: str, subtitle: str):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'svg { overflow: hidden; margin: 0; padding: 0; }'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #0f172a; }'
        '.title { font-size: 18px; font-weight: 700; }'
        '.subtitle { font-size: 13px; fill: #475569; }'
        '.axis-label { font-size: 13px; font-weight: 600; }'
        '.tick { font-size: 12px; fill: #334155; }'
        '.bar-val { font-size: 11.5px; font-weight: 600; fill: #1e293b; }'
        '.legend { font-size: 12.5px; fill: #1e293b; font-weight: 500; }'
        '</style>',
        f'<text x="{width/2}" y="28" text-anchor="middle" class="title">{svg_escape(title)}</text>',
        f'<text x="{width/2}" y="48" text-anchor="middle" class="subtitle">{svg_escape(subtitle)}</text>',
    ]


def render_log_runtime_svg(sizes, data, out_path: Path):
    width, height = 880, 540
    ml, mr, mt, mb = 98, 42, 92, 72
    pw, ph = width - ml - mr, height - mt - mb

    series_cfg = [
        ("cpu", "CPU (Single-Thread)", "#334155", "median_total_ms", "circle"),
        ("gpu_naive", "GPU Naive (End-to-End)", "#2563eb", "median_total_ms", "rect"),
        ("gpu_shared", "GPU Shared 16x16 (End-to-End)", "#16a34a", "median_total_ms", "diamond"),
    ]
    active_series = [s for s in series_cfg if s[0] in data]

    vals = [
        data[impl][sz][field]
        for impl, _, _, field, _ in active_series
        for sz in sizes
        if sz in data[impl]
    ]
    min_exp = math.floor(math.log10(min(vals)))
    max_exp = math.ceil(math.log10(max(vals)))

    pad_x = 42.0

    def x_pos(idx: int) -> float:
        if len(sizes) <= 1:
            return ml + pw / 2.0
        return ml + pad_x + (idx / (len(sizes) - 1)) * (pw - 2 * pad_x)

    def y_pos(val: float) -> float:
        lv = math.log10(val)
        frac = (lv - min_exp) / max(1e-9, (max_exp - min_exp))
        return mt + ph - frac * ph

    lines = svg_header(
        width,
        height,
        "Execution Time vs. Grid Size (1,000 Generations, Log Scale)",
        "Median of 5 runs after warm-up on same Slurm node",
    )

    # Top centered horizontal legend
    total_leg_w = sum(len(lbl) * 7.2 + 48 for _, lbl, _, _, _ in active_series)
    cur_x = (width - total_leg_w) / 2.0
    leg_y = 70
    for _, label, color, _, _ in active_series:
        lines.append(f'<line x1="{cur_x:.1f}" y1="{leg_y}" x2="{cur_x+22:.1f}" y2="{leg_y}" stroke="{color}" stroke-width="2.6"/>')
        lines.append(f'<circle cx="{cur_x+11:.1f}" cy="{leg_y}" r="4" fill="{color}"/>')
        lines.append(f'<text x="{cur_x+28:.1f}" y="{leg_y+4}" class="legend">{svg_escape(label)}</text>')
        cur_x += len(label) * 7.2 + 48

    for exp in range(min_exp, max_exp + 1):
        val = 10 ** exp
        y = y_pos(val)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        label = f"{val:,} ms" if exp >= 0 else f"{val:g} ms"
        lines.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{label}</text>')

    for i, sz in enumerate(sizes):
        x = x_pos(i)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt+ph+24}" text-anchor="middle" class="tick">{sz}x{sz}</text>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml + pw/2}" y="{height-18}" text-anchor="middle" class="axis-label">Grid Dimensions (Width x Height)</text>')
    lines.append(f'<text x="22" y="{mt + ph/2}" text-anchor="middle" transform="rotate(-90 22 {mt + ph/2})" class="axis-label">Median Time (ms, log10 scale)</text>')

    for impl, _, color, field, shape in active_series:
        pts = [(x_pos(i), y_pos(data[impl][sz][field]), data[impl][sz][field]) for i, sz in enumerate(sizes) if sz in data[impl]]
        if not pts:
            continue
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{poly}"/>')
        for x, y, _ in pts:
            if shape == "circle":
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
            elif shape == "rect":
                lines.append(f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{color}"/>')
            else:
                lines.append(f'<polygon points="{x:.1f},{y-5.5:.1f} {x+5.5:.1f},{y:.1f} {x:.1f},{y+5.5:.1f} {x-5.5:.1f},{y:.1f}" fill="{color}"/>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return width, height


def render_speedup_svg(sizes, data, out_path: Path):
    if "cpu" not in data:
        return None
    width, height = 880, 540
    ml, mr, mt, mb = 86, 42, 92, 72
    pw, ph = width - ml - mr, height - mt - mb

    gpu_series = [
        ("gpu_naive", "GPU Naive vs. CPU", "#2563eb"),
        ("gpu_shared", "GPU Shared vs. CPU", "#16a34a"),
    ]
    active = [s for s in gpu_series if s[0] in data]
    if not active:
        return None

    speedups = {
        impl: [
            data["cpu"][sz]["median_total_ms"] / data[impl][sz]["median_total_ms"]
            for sz in sizes
            if sz in data["cpu"] and sz in data[impl]
        ]
        for impl, _, _ in active
    }
    max_sp = max(max(v) for v in speedups.values())
    y_max = math.ceil((max_sp * 1.12) / 20.0) * 20.0

    def y_pos(val: float) -> float:
        return mt + ph - (val / max(1.0, y_max)) * ph

    lines = svg_header(
        width,
        height,
        "End-to-End GPU Speedup Over Same-Node CPU",
        "Includes Host-to-Device and Device-to-Host Transfers (1,000 Generations)",
    )

    total_leg_w = sum(len(lbl) * 7.2 + 44 for _, lbl, _ in active)
    cur_x = (width - total_leg_w) / 2.0
    leg_y = 64
    for _, label, color in active:
        lines.append(f'<rect x="{cur_x:.1f}" y="{leg_y}" width="14" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{cur_x+20:.1f}" y="{leg_y+10}" class="legend">{svg_escape(label)}</text>')
        cur_x += len(label) * 7.2 + 44

    steps_y = int(round(y_max / 20.0))
    steps_y = max(4, min(8, steps_y))
    for k in range(steps_y + 1):
        val = (y_max / steps_y) * k
        y = y_pos(val)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{val:.0f}x</text>')

    group_w = pw / len(sizes)
    bar_w = min(44.0, group_w * 0.32)

    for i, sz in enumerate(sizes):
        gx = ml + (i + 0.5) * group_w
        lines.append(f'<text x="{gx:.1f}" y="{mt+ph+24}" text-anchor="middle" class="tick">{sz}x{sz}</text>')
        for j, (impl, _, color) in enumerate(active):
            if sz not in data["cpu"] or sz not in data[impl]:
                continue
            sp = data["cpu"][sz]["median_total_ms"] / data[impl][sz]["median_total_ms"]
            offset = (j - (len(active) - 1) / 2.0) * (bar_w + 8)
            bx = gx + offset - bar_w / 2.0
            by = y_pos(sp)
            bh = (mt + ph) - by
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="bar-val">{sp:.1f}x</text>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml + pw/2}" y="{height-18}" text-anchor="middle" class="axis-label">Grid Dimensions (Width x Height)</text>')
    lines.append(f'<text x="24" y="{mt + ph/2}" text-anchor="middle" transform="rotate(-90 24 {mt + ph/2})" class="axis-label">Speedup Factor (CPU Time / GPU Total Time)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return width, height


def render_kernel_comparison_svg(sizes, data, out_path: Path):
    if "gpu_naive" not in data or "gpu_shared" not in data:
        return None
    width, height = 880, 540
    ml, mr, mt, mb = 90, 42, 92, 72
    pw, ph = width - ml - mr, height - mt - mb

    active = [
        ("gpu_naive", "GPU Naive (Kernel)", "#2563eb"),
        ("gpu_shared", "GPU Shared 16x16 (Kernel)", "#16a34a"),
    ]
    max_ms = max(
        max(data[impl][sz]["median_kernel_ms"] for sz in sizes if sz in data[impl])
        for impl, _, _ in active
    )
    y_max = math.ceil((max_ms * 1.15) / 250.0) * 250.0 if max_ms > 500 else max_ms * 1.18

    def y_pos(val: float) -> float:
        return mt + ph - (val / max(1e-6, y_max)) * ph

    lines = svg_header(
        width,
        height,
        "GPU Kernel Execution Time: Naive vs. Shared Memory",
        "CUDA Event Kernel Timing Across Grid Sizes (1,000 Generations, Lower is Faster)",
    )

    total_leg_w = sum(len(lbl) * 7.2 + 44 for _, lbl, _ in active)
    cur_x = (width - total_leg_w) / 2.0
    leg_y = 64
    for _, label, color in active:
        lines.append(f'<rect x="{cur_x:.1f}" y="{leg_y}" width="14" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{cur_x+20:.1f}" y="{leg_y+10}" class="legend">{svg_escape(label)}</text>')
        cur_x += len(label) * 7.2 + 44

    steps_y = 5
    for k in range(steps_y + 1):
        val = (y_max / steps_y) * k
        y = y_pos(val)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{val:,.0f} ms</text>')

    group_w = pw / len(sizes)
    bar_w = min(44.0, group_w * 0.32)

    for i, sz in enumerate(sizes):
        gx = ml + (i + 0.5) * group_w
        lines.append(f'<text x="{gx:.1f}" y="{mt+ph+24}" text-anchor="middle" class="tick">{sz}x{sz}</text>')
        for j, (impl, _, color) in enumerate(active):
            if sz not in data[impl]:
                continue
            kms = data[impl][sz]["median_kernel_ms"]
            offset = (j - 0.5) * (bar_w + 8)
            bx = gx + offset - bar_w / 2.0
            by = y_pos(kms)
            bh = max(2.0, (mt + ph) - by)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            lbl = f"{kms:.1f}" if kms < 100 else f"{kms:.0f}"
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="bar-val">{lbl}</text>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml + pw/2}" y="{height-18}" text-anchor="middle" class="axis-label">Grid Dimensions (Width x Height)</text>')
    lines.append(f'<text x="24" y="{mt + ph/2}" text-anchor="middle" transform="rotate(-90 24 {mt + ph/2})" class="axis-label">Median Kernel Time (ms)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return width, height


def write_summary_markdown(sizes, data, csv_path: Path, out_md: Path):
    lines = [
        f"# Benchmark Summary (`{csv_path.name}`)",
        "",
        "| Grid Size | CPU Median (ms) | Naive Kernel (ms) | Naive Total (ms) | Shared Kernel (ms) | Shared Total (ms) | CPU / Naive (Total) | CPU / Shared (Total) | Naive / Shared (Kernel) | Alive Cells |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sz in sizes:
        cpu_ms = data.get("cpu", {}).get(sz, {}).get("median_total_ms")
        nk_ms = data.get("gpu_naive", {}).get(sz, {}).get("median_kernel_ms")
        nt_ms = data.get("gpu_naive", {}).get(sz, {}).get("median_total_ms")
        sk_ms = data.get("gpu_shared", {}).get(sz, {}).get("median_kernel_ms")
        st_ms = data.get("gpu_shared", {}).get(sz, {}).get("median_total_ms")
        alive = (
            data.get("gpu_shared", {}).get(sz, {}).get("final_alive")
            or data.get("gpu_naive", {}).get(sz, {}).get("final_alive")
            or data.get("cpu", {}).get(sz, {}).get("final_alive")
            or 0
        )

        fmt = lambda v: f"{v:.3f}" if v is not None else "-"
        sp_n = f"{(cpu_ms / nt_ms):.2f}x" if (cpu_ms and nt_ms) else "-"
        sp_s = f"{(cpu_ms / st_ms):.2f}x" if (cpu_ms and st_ms) else "-"
        sp_ns = f"{(nk_ms / sk_ms):.2f}x" if (nk_ms and sk_ms) else "-"

        lines.append(
            f"| {sz}×{sz} | {fmt(cpu_ms)} | {fmt(nk_ms)} | {fmt(nt_ms)} | "
            f"{fmt(sk_ms)} | {fmt(st_ms)} | {sp_n} | {sp_s} | {sp_ns} | {alive:,} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def convert_svg_to_png(svg_path: Path, width: int, height: int):
    chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    png_path = svg_path.with_suffix(".png")
    if chrome.exists():
        html_tmp = svg_path.with_suffix(".tmp.html")
        html_tmp.write_text(
            f"<!doctype html><html><body style='margin:0;padding:0;background:#fff;overflow:hidden;'>"
            f"{svg_path.read_text(encoding='utf-8')}</body></html>",
            encoding="utf-8",
        )
        try:
            subprocess.run(
                [
                    str(chrome),
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    "--force-device-scale-factor=2",
                    f"--window-size={width},{height}",
                    f"--screenshot={png_path.resolve()}",
                    f"file://{html_tmp.resolve()}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        finally:
            html_tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Plot benchmark CSV results.")
    parser.add_argument("csv", type=Path, help="Input benchmark CSV file")
    parser.add_argument("--outdir", type=Path, default=None, help="Output directory (defaults to results/plots)")
    args = parser.parse_args()

    data = load_medians(args.csv)
    all_sizes = sorted({sz for impl_map in data.values() for sz in impl_map.keys()})
    outdir = args.outdir or (args.csv.parent / "plots")
    outdir.mkdir(parents=True, exist_ok=True)
    stem = args.csv.stem

    rt_svg = outdir / f"runtime_{stem}.svg"
    sp_svg = outdir / f"speedup_{stem}.svg"
    kc_svg = outdir / f"kernel_time_{stem}.svg"
    md_out = outdir / f"summary_{stem}.md"

    dims_rt = render_log_runtime_svg(all_sizes, data, rt_svg)
    dims_sp = render_speedup_svg(all_sizes, data, sp_svg)
    dims_kc = render_kernel_comparison_svg(all_sizes, data, kc_svg)
    write_summary_markdown(all_sizes, data, args.csv, md_out)

    for svg, dims in ((rt_svg, dims_rt), (sp_svg, dims_sp), (kc_svg, dims_kc)):
        if dims and svg.exists():
            convert_svg_to_png(svg, dims[0], dims[1])

    print(f"Generated plots and summary in: {outdir}")
    for p in sorted(outdir.glob(f"*{stem}*")):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
