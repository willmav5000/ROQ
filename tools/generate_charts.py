#!/usr/bin/env python3
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
"""Generate clean, GitHub-native SVG benchmark charts from measured ROQ evaluation logs."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
CHARTS = BENCH / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def esc(s: str) -> str:
    return (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;"))


def load_eval_matrix():
    specs = [
        ("bf16",  "Original BF16", "16.00 bpw · 113.65 GB", 113.65, 16.00, "#64748b"),
        ("max",   "ROQ-Max",       "4.21 bpw · 29.94 GB",   29.94,  4.21, "#e11d48"),
        ("turbo", "ROQ-Turbo",     "3.54 bpw · 25.17 GB",   25.17,  3.54, "#f97316"),
        ("pro",   "ROQ-Pro",       "3.64 bpw · 25.88 GB",   25.88,  3.64, "#0ea5e9"),
        ("ultra", "ROQ-Ultra",     "2.52 bpw · 17.92 GB",   17.92,  2.52, "#8b5cf6"),
    ]
    data = {k: json.loads((BENCH / f"qwen4_{k}_eval.json").read_text()) for k, *_ in specs}
    suites5 = ["humaneval", "gsm8k", "mmlu_pro", "gpqa_diamond", "aime2025"]
    suites = suites5 + ["tools"]
    ref_ids = {s: {d["id"] for d in data["bf16"]["suites"][s]["details"]} for s in suites}

    rows = []
    for key, name, sub, gb, bpw, color in specs:
        ms = data[key]["suites"]
        scores = {}
        tot_tok = 0
        tot_s = 0.0
        p5 = t5 = 0
        for s in suites:
            matched = [d for d in ms[s]["details"] if d["id"] in ref_ids[s]]
            p = sum(1 for d in matched if d["passed"])
            n = len(matched)
            scores[s] = (p, n, 100.0 * p / n)
            tot_tok += ms[s]["total_tokens"]
            tot_s += ms[s]["elapsed_s"]
            if s != "tools":
                p5 += p
                t5 += n
        mean5_pct = sum(scores[s][2] for s in suites5) / len(suites5)
        mean_pct = sum(scores[s][2] for s in suites) / len(suites)
        rows.append({
            "key": key, "name": name, "sub": sub, "gb": gb, "bpw": bpw,
            "color": color, "scores": scores, "mean": mean5_pct, "mean6": mean_pct,
            "pooled5": 100.0 * p5 / max(1, t5),
            "agg_tps": tot_tok / max(0.1, tot_s),
        })
    return rows


def load_multidomain_kl():
    txt = (BENCH / "multidomain_kl_vs_bf16.txt").read_text()
    blocks = {}
    cur_tier = None
    for line in txt.splitlines():
        m = re.match(r"=== Multi-Domain Held-Out Quality: qwen4-35b-a3b-(\w+)\.roq", line)
        if m:
            cur_tier = m.group(1)
            blocks[cur_tier] = {}
            continue
        if cur_tier:
            m2 = re.match(
                r"^(Tools|Code|Math|Science|MMLU-Pro|WikiText-2|MEAN \(ALL\))\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-]?[\d.]+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%",
                line.strip()
            )
            if m2:
                dom = m2.group(1)
                blocks[cur_tier][dom] = {
                    "toks": int(m2.group(2)),
                    "ref_ppl": float(m2.group(3)),
                    "qnt_ppl": float(m2.group(4)),
                    "dppl": float(m2.group(5)),
                    "kl": float(m2.group(6)),
                    "top1": float(m2.group(7)),
                    "top5": float(m2.group(8)),
                }
    return blocks


def make_capability_chart(rows):
    W, H = 1120, 650
    suites = [
        ("humaneval",    "HumanEval (50)"),
        ("gsm8k",        "GSM8K (50)"),
        ("mmlu_pro",     "MMLU-Pro (50)"),
        ("gpqa_diamond", "GPQA-Diamond (20)"),
        ("aime2025",     "AIME 2025 (10)"),
        ("mean",         "5-Suite Mean"),
        ("tools",        "Tools (6)*"),
    ]
    bf16 = rows[0]
    rmax = rows[1]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .cat { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .val { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1f2937; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · AMD RDNA 4 (GFX1201) · HEAD-TO-HEAD CAPABILITY BENCHMARK</text>',
        '<text x="36" y="64" class="title">Qwen4-35B-A3B — All 4 ROQ Quants vs Original BF16 (113.65 GB)</text>',
        '<text x="36" y="86" class="subtitle">Identical task IDs, prompts, official Qwen4 chat template &amp; roq-serve OpenAI harness on 2× AMD Radeon AI PRO R9700 · Zero crashes</text>',
    ]

    # 4 KPI Cards
    kpis = [
        ("ROQ-MAX 5-SUITE RAW", f"{rmax['mean']:.1f}%", f"vs {bf16['mean']:.1f}% BF16 · {rmax['pooled5']:.1f}% pooled", True),
        ("COMPRESSION (MAX / ULTRA)", "3.80× / 6.34×", "29.94 GB (4.21 bpw) · 17.92 GB (2.52 bpw)", False),
        ("LIVE BATCHED SPEEDUP", f"{rmax['agg_tps']/bf16['agg_tps']:.1f}× Faster", f"{rmax['agg_tps']:.1f} vs {bf16['agg_tps']:.1f} tok/s (BF16)", False),
        ("MTP-3 SINGLE-STREAM", "209–226 tok/s", "91% MTP accept on ROQ-Max · Full 1M ctx", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    # Main grouped bar card
    cx, cy, cwid, chgt = 36, 206, W - 72, 398
    svg.append(f'<rect x="{cx}" y="{cy}" width="{cwid}" height="{chgt}" class="card"/>')

    # Legend (cleanly centered inside card with generous margin)
    lx = cx + 20
    ly = cy + 28
    leg_steps = {"bf16": 220, "max": 200, "turbo": 205, "pro": 195, "ultra": 195}
    for r in rows:
        lbl = f"{r['name']} ({r['sub']})"
        svg.append(f'<rect x="{lx}" y="{ly-9}" width="10" height="10" rx="2" fill="{r["color"]}"/>')
        svg.append(f'<text x="{lx+14}" y="{ly}" class="leg" style="font-size:10.5px">{esc(lbl)}</text>')
        lx += leg_steps[r["key"]]

    # Plot area
    px0, py0, pw, ph = cx + 56, cy + 56, cwid - 84, 286
    for pct in [0, 20, 40, 60, 80, 100]:
        y = py0 + ph - (pct / 100.0) * ph
        stroke = "#d1d5db" if pct > 0 else "#9ca3af"
        dash = ' stroke-dasharray="3,3"' if pct > 0 else ""
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    grp_w = pw / len(suites)
    bar_w = 20
    gap = 4
    total_bw = len(rows) * bar_w + (len(rows) - 1) * gap

    for gi, (sk, slbl) in enumerate(suites):
        gx = px0 + gi * grp_w + (grp_w - total_bw) / 2.0
        if sk == "mean":
            svg.append(f'<rect x="{px0 + gi * grp_w + 4:.1f}" y="{py0}" width="{grp_w - 8:.1f}" height="{ph}" fill="#fef2f2" opacity="0.65"/>')
        if sk == "tools":
            dx_sep = px0 + gi * grp_w
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{py0}" x2="{dx_sep:.1f}" y2="{py0+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        for ri, r in enumerate(rows):
            val = r["mean"] if sk == "mean" else r["scores"][sk][2]
            bh = (val / 100.0) * ph
            bx = gx + ri * (bar_w + gap)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{r["color"]}"/>')
            if ri in (0, 1) or sk == "mean":
                svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.0f}</text>')
        tx = px0 + gi * grp_w + grp_w / 2.0
        svg.append(f'<text x="{tx:.1f}" y="{py0 + ph + 24}" text-anchor="middle" class="cat">{esc(slbl)}</text>')

    svg.append(f'<text x="36" y="{H-18}" class="foot">Ref: Qwen4-35B-A3B BF16 (113.65 GB) · Raw acc (truncations = wrong) · *Tools (6) excl. from 5-suite mean</text>')
    svg.append(f'<text x="{W-36}" y="{H-18}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "qwen4_capability_vs_bf16.svg").write_text("\n".join(svg))


def make_kl_ppl_chart(kl_blocks):
    W, H = 1120, 620
    doms = ["Code", "Science", "MMLU-Pro", "WikiText-2", "Math", "Tools"]
    tiers = [
        ("max",   "ROQ-Max (4.21 bpw · 29.94 GB)",   "#e11d48"),
        ("pro",   "ROQ-Pro (3.64 bpw · 25.88 GB)",   "#0ea5e9"),
        ("turbo", "ROQ-Turbo (3.54 bpw · 25.17 GB)", "#f97316"),
        ("ultra", "ROQ-Ultra (2.52 bpw · 17.92 GB)", "#8b5cf6"),
    ]
    m_max = kl_blocks["max"]["MEAN (ALL)"]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .dom { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .num { font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #374151; }',
        '  .axis { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · EXACT FULL-VOCABULARY (248,320) HELD-OUT LOGIT FIDELITY</text>',
        '<text x="36" y="64" class="title">Qwen4-35B-A3B — Per-Domain KL Divergence &amp; Perplexity Drift vs Official BF16</text>',
        '<text x="36" y="86" class="subtitle">6 held-out domains (6,132 tokens, zero calibration overlap, BF16 KV cache, zero NaNs across all 4 tiers)</text>',
    ]

    kpis = [
        ("ROQ-MAX MEAN KL", f"{m_max['kl']:.5f}", "4.21 bpw · 29.94 GB (3.80× smaller)", True),
        ("ROQ-MAX TOKEN MATCH", f"{m_max['top1']:.2f}%", f"Top-1 match · {m_max['top5']:.2f}% Ref Top-1 in Top-5", False),
        ("ROQ-MAX PPL DRIFT", f"{m_max['dppl']:+.2f}%", f"Mean PPL {m_max['ref_ppl']:.4f} → {m_max['qnt_ppl']:.4f}", False),
        ("ALL-TIER LADDER (KL)", "0.059 → 0.231", "Max 0.059 · Pro 0.112 · Turbo 0.146 · Ultra 0.231", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    # Legend bar
    lx, ly = 44, 212
    for tk, tlbl, col in tiers:
        svg.append(f'<rect x="{lx}" y="{ly-10}" width="11" height="11" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx+16}" y="{ly}" class="leg">{esc(tlbl)}</text>')
        lx += 262

    # Left panel: Per-Domain KL Divergence (Lower is Better)
    lx0, ly0, lw, lh = 36, 226, 560, 352
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Per-Domain KL Divergence vs BF16 (Lower is Better)</text>')
    svg.append(f'<text x="{lx0+lw-18}" y="{ly0+28}" text-anchor="end" class="axis">ROQ-Max Top-1 / Top-5</text>')

    plot_x, plot_w = lx0 + 104, 315
    max_kl = 0.36
    for tick in [0.0, 0.10, 0.20, 0.30]:
        tx = plot_x + (tick / max_kl) * plot_w
        svg.append(f'<line x1="{tx:.1f}" y1="{ly0+42}" x2="{tx:.1f}" y2="{ly0+lh-32}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{tx:.1f}" y="{ly0+lh-14}" text-anchor="middle" class="axis">{tick:.2f}</text>')

    row_h = 46
    for di, dom in enumerate(doms):
        ry = ly0 + 50 + di * row_h
        svg.append(f'<text x="{plot_x-10}" y="{ry+21}" text-anchor="end" class="dom">{esc(dom)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            v = kl_blocks[tk][dom]["kl"]
            bw = min(plot_w, (v / max_kl) * plot_w)
            by = ry + ti * 8
            svg.append(f'<rect x="{plot_x}" y="{by}" width="{bw:.1f}" height="6.5" rx="2" fill="{col}"/>')
        mx = kl_blocks["max"][dom]
        svg.append(f'<text x="{plot_x + plot_w + 10}" y="{ry+21}" class="num">{mx["top1"]:5.2f}% / {mx["top5"]:5.2f}%</text>')

    # Right panel: Per-Domain %ΔPPL for ROQ-Max & ROQ-Pro + Tier Summary Table
    rx0, ry0, rw, rh = 612, 226, 472, 352
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Perplexity Drift vs BF16 (% ΔPPL, Lower is Better)</text>')

    zero_x = rx0 + 150
    scale_x = 13.5  # px per 1%
    for pct in [-5, 0, 5, 10, 15]:
        tx = zero_x + pct * scale_x
        col = "#6b7280" if pct == 0 else "#e5e7eb"
        dash = "" if pct == 0 else ' stroke-dasharray="3,3"'
        svg.append(f'<line x1="{tx:.1f}" y1="{ry0+42}" x2="{tx:.1f}" y2="{ry0+rh-32}" stroke="{col}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{tx:.1f}" y="{ry0+rh-14}" text-anchor="middle" class="axis">{pct:+}%</text>')

    for di, dom in enumerate(doms):
        ry = ry0 + 50 + di * row_h
        svg.append(f'<text x="{rx0+88}" y="{ry+21}" text-anchor="end" class="dom">{esc(dom)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            dp = kl_blocks[tk][dom]["dppl"]
            clamped = max(-9.0, min(18.5, dp))
            bx = zero_x if clamped >= 0 else zero_x + clamped * scale_x
            bw = abs(clamped) * scale_x
            by = ry + ti * 8
            bar_col = "#0d9488" if dp < 0 else col
            svg.append(f'<rect x="{bx:.1f}" y="{by}" width="{max(1.5, bw):.1f}" height="6.5" rx="2" fill="{bar_col}"/>')
        m_dp = kl_blocks["max"][dom]["dppl"]
        svg.append(f'<text x="{rx0+rw-14}" y="{ry+21}" text-anchor="end" class="num">{m_dp:+.2f}%</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Max (4.21 bpw): 0.0594 KL · 93.87% Top-1 · 99.69% Top-5 · +1.52% ΔPPL · 2× AMD R9700</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "qwen4_kl_and_ppl_vs_bf16.svg").write_text("\n".join(svg))


def make_frontier_chart(rows):
    W, H = 1120, 480
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .lbl { font: 700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .sub { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #4b5563; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · SIZE, QUALITY &amp; THROUGHPUT FRONTIER (2× AMD RADEON AI PRO R9700)</text>',
        '<text x="36" y="62" class="title">Compression vs Accuracy &amp; Live Decode Throughput vs Original BF16</text>',
    ]

    # Left panel: Size (GB) vs 5-Suite Raw Accuracy (%)
    lx0, ly0, lw, lh = 36, 84, 510, 356
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Disk Footprint (GB) vs 5-Suite Raw Accuracy (%, 180 Tasks)</text>')

    px0, py0, pw, ph = lx0 + 58, ly0 + 48, lw - 84, 256
    for yv in [70, 75, 80, 85, 90, 95]:
        y = py0 + ph - ((yv - 70) / 25.0) * ph
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}%</text>')
    for xv in [0, 25, 50, 75, 100, 125]:
        x = px0 + (xv / 125.0) * pw
        svg.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" class="axis">{xv} GB</text>')

    # Horizontal BF16 reference line
    bf_y = py0 + ph - ((rows[0]["mean"] - 70) / 25.0) * ph
    svg.append(f'<line x1="{px0}" y1="{bf_y:.1f}" x2="{px0+pw}" y2="{bf_y:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,4"/>')

    offsets = {
        "bf16":  (-134, -14),
        "max":   (12, -12),
        "turbo": (12, -10),
        "pro":   (12, 8),
        "ultra": (12, 4),
    }
    for r in rows:
        x = px0 + (r["gb"] / 125.0) * pw
        y = py0 + ph - ((r["mean"] - 70) / 25.0) * ph
        rad = 9 if r["key"] == "max" else 7
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{r["color"]}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy = offsets[r["key"]]
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" class="lbl">{esc(r["name"])} ({r["mean"]:.1f}%)</text>')
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy+13:.1f}" class="sub">{esc(r["sub"])}</text>')

    # Right panel: Live Decode Throughput (tok/s on 2× R9700)
    rx0, ry0, rw, rh = 566, 84, 518, 356
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Live Throughput on 2× AMD R9700 (tok/s)</text>')

    bars = [
        ("Original BF16 (113.65 GB · B=4)",        45.5,  "#64748b"),
        ("ROQ-Max (4.21 bpw · 29.94 GB · Raw)",   151.6,  "#fb7185"),
        ("ROQ-Turbo (3.54 bpw · 25.17 GB · Raw)", 182.6,  "#fb923c"),
        ("ROQ-Max (4.21 bpw · 29.94 GB · MTP-3)", 209.1,  "#e11d48"),
        ("ROQ-Turbo (3.54 bpw · 25.17 GB · MTP-3)",226.5, "#ea580c"),
        ("ROQ-Turbo (25.17 GB · Batched B=32)",   555.8,  "#f97316"),
        ("ROQ-Max (29.94 GB · Batched B=32)",     598.8,  "#be123c"),
    ]
    bx0, bw_max = rx0 + 230, 232
    max_tps = 620.0
    for i, (lbl, tps, col) in enumerate(bars):
        y = ry0 + 54 + i * 40
        w = (tps / max_tps) * bw_max
        svg.append(f'<text x="{bx0-10}" y="{y+16}" text-anchor="end" class="sub">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w:.1f}" height="20" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx0+w+6:.1f}" y="{y+16}" class="lbl">{tps:.1f}</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Max (29.94 GB): 3.80× smaller · 5.0× faster batched · 87.4% vs 85.6% BF16 5-suite raw (89.4% vs 90.0% pooled)</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "qwen4_size_speed_quality.svg").write_text("\n".join(svg))


def load_mistral5_eval_matrix():
    specs = [
        ("native", "Official Native", "5.05 bpw · 59.98 GB", 59.98, 5.05, "#64748b"),
        ("max",    "ROQ-Max",         "4.45 bpw · 54.87 GB", 54.87, 4.45, "#e11d48"),
        ("pro",    "ROQ-Pro",         "3.95 bpw · 48.68 GB", 48.68, 3.95, "#0ea5e9"),
        ("turbo",  "ROQ-Turbo",       "3.02 bpw · 37.24 GB", 37.24, 3.02, "#f97316"),
        ("ultra",  "ROQ-Ultra",       "2.53 bpw · 31.21 GB", 31.21, 2.53, "#8b5cf6"),
    ]
    data = {k: json.loads((BENCH / f"mistral5_{k}_eval.json").read_text()) for k, *_ in specs}
    suites5 = ["humaneval", "gsm8k", "mmlu_pro", "gpqa_diamond", "aime2025"]
    suites = suites5 + ["tools"]
    rows = []
    for key, name, sub, gb, bpw, color in specs:
        ms = data[key]["suites"]
        scores = {}
        fin_scores = {}
        tot_tok = 0
        tot_s = 0.0
        p5 = t5 = 0
        for s in suites:
            sv = ms[s]
            scores[s] = (sv["passed"], sv["total"], sv["accuracy_pct"])
            fin_scores[s] = (sv["finished_passed"], sv["finished"], sv["finished_accuracy_pct"])
            tot_tok += sv["total_tokens"]
            tot_s += sv["elapsed_s"]
            if s != "tools":
                p5 += sv["passed"]
                t5 += sv["total"]
        mean5_pct = sum(scores[s][2] for s in suites5) / len(suites5)
        mean_pct = sum(scores[s][2] for s in suites) / len(suites)
        fin_mean = sum(fin_scores[s][2] for s in suites) / len(suites)
        rows.append({
            "key": key, "name": name, "sub": sub, "gb": gb, "bpw": bpw,
            "color": color, "scores": scores, "fin_scores": fin_scores,
            "mean": mean5_pct, "mean6": mean_pct, "fin_mean": fin_mean,
            "pooled5": 100.0 * p5 / max(1, t5),
            "agg_tps": tot_tok / max(0.1, tot_s),
        })
    return rows


def load_mistral5_multidomain_kl():
    txt = (BENCH / "mistral5_multidomain_kl_vs_native.txt").read_text()
    blocks = {}
    cur_tier = None
    for line in txt.splitlines():
        m = re.match(r"=== Multi-Domain Held-Out Quality: nemochonk-nano-95b-(\w+)\.roq", line)
        if m:
            cur_tier = m.group(1)
            blocks[cur_tier] = {}
            continue
        if cur_tier:
            m2 = re.match(
                r"^(Tools|Code|Math|Science|MMLU-Pro|WikiText-2|MEAN \(ALL\))\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-]?[\d.]+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%",
                line.strip()
            )
            if m2:
                dom = m2.group(1)
                blocks[cur_tier][dom] = {
                    "toks": int(m2.group(2)),
                    "ref_ppl": float(m2.group(3)),
                    "qnt_ppl": float(m2.group(4)),
                    "dppl": float(m2.group(5)),
                    "kl": float(m2.group(6)),
                    "top1": float(m2.group(7)),
                    "top5": float(m2.group(8)),
                }
    return blocks


def make_mistral5_capability_chart(rows):
    W, H = 1120, 650
    suites = [
        ("humaneval",    "HumanEval (50)"),
        ("gsm8k",        "GSM8K (50)"),
        ("mmlu_pro",     "MMLU-Pro (50)"),
        ("gpqa_diamond", "GPQA-Diamond (20)"),
        ("aime2025",     "AIME 2025 (10)"),
        ("mean",         "5-Suite Mean"),
        ("tools",        "Tools (6)*"),
    ]
    nat = rows[0]
    rmax = rows[1]
    rpro = rows[2]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .cat { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .val { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1f2937; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · AMD RDNA 4 (GFX1201) · HEAD-TO-HEAD CAPABILITY BENCHMARK</text>',
        '<text x="36" y="64" class="title">Mistral-5 Nano 95B-A7B — All 4 ROQ Quants vs Native MXFP4/BF16 (59.98 GB)</text>',
        '<text x="36" y="86" class="subtitle">Identical 186 matched tasks, official Tekken v15 chat &amp; tool encoding via roq-serve on 2× AMD Radeon AI PRO R9700 · Zero NaNs</text>',
    ]

    kpis = [
        ("ROQ-MAX 5-SUITE RAW", f"{rmax['mean']:.1f}%", f"{rmax['pooled5']:.1f}% pooled (tie vs Native) · 0.007 KL", True),
        ("ROQ-PRO 5-SUITE RAW", f"{rpro['mean']:.1f}%", f"vs {nat['mean']:.1f}% Native · {rpro['pooled5']:.1f}% pooled · 0.025 KL", False),
        ("FOOTPRINT (TURBO / ULTRA)", "34.7 / 29.1 GiB", "Turbo < OXIL 34.9 GiB · Ultra fits 1× 32GB R9700", False),
        ("LIVE BATCHED SPEED", "822.3 tok/s", "B=32 Ultra · 120.5 Raw / 143.6 MTP-2 · Full 1M ctx", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    cx, cy, cwid, chgt = 36, 206, W - 72, 398
    svg.append(f'<rect x="{cx}" y="{cy}" width="{cwid}" height="{chgt}" class="card"/>')

    lx = cx + 16
    ly = cy + 28
    leg_steps = {"native": 226, "max": 200, "pro": 200, "turbo": 205, "ultra": 195}
    for r in rows:
        lbl = f"{r['name']} ({r['sub']})"
        svg.append(f'<rect x="{lx}" y="{ly-9}" width="10" height="10" rx="2" fill="{r["color"]}"/>')
        svg.append(f'<text x="{lx+14}" y="{ly}" class="leg" style="font-size:10.3px">{esc(lbl)}</text>')
        lx += leg_steps[r["key"]]

    px0, py0, pw, ph = cx + 56, cy + 56, cwid - 84, 286
    for pct in [0, 20, 40, 60, 80, 100]:
        y = py0 + ph - (pct / 100.0) * ph
        stroke = "#d1d5db" if pct > 0 else "#9ca3af"
        dash = ' stroke-dasharray="3,3"' if pct > 0 else ""
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    grp_w = pw / len(suites)
    bar_w = 20
    gap = 4
    total_bw = len(rows) * bar_w + (len(rows) - 1) * gap

    for gi, (sk, slbl) in enumerate(suites):
        gx = px0 + gi * grp_w + (grp_w - total_bw) / 2.0
        if sk == "mean":
            svg.append(f'<rect x="{px0 + gi * grp_w + 4:.1f}" y="{py0}" width="{grp_w - 8:.1f}" height="{ph}" fill="#fef2f2" opacity="0.65"/>')
        if sk == "tools":
            dx_sep = px0 + gi * grp_w
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{py0}" x2="{dx_sep:.1f}" y2="{py0+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        for ri, r in enumerate(rows):
            val = r["mean"] if sk == "mean" else r["scores"][sk][2]
            bh = (val / 100.0) * ph
            bx = gx + ri * (bar_w + gap)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{r["color"]}"/>')
            if ri in (0, 1) or sk == "mean":
                svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.0f}</text>')
        tx = px0 + gi * grp_w + grp_w / 2.0
        svg.append(f'<text x="{tx:.1f}" y="{py0 + ph + 24}" text-anchor="middle" class="cat">{esc(slbl)}</text>')

    svg.append(f'<text x="36" y="{H-18}" class="foot">Ref: NemoChonk-Nano-95B (59.98 GB) · Raw acc (truncations = wrong) · *Tools (6) excl. from 5-suite mean</text>')
    svg.append(f'<text x="{W-36}" y="{H-18}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "mistral5_capability_vs_native.svg").write_text("\n".join(svg))


def make_mistral5_kl_ppl_chart(kl_blocks):
    W, H = 1120, 620
    doms = ["Code", "Science", "MMLU-Pro", "WikiText-2", "Math", "Tools"]
    tiers = [
        ("max",   "ROQ-Max (4.45 bpw · 54.87 GB)",   "#e11d48"),
        ("pro",   "ROQ-Pro (3.95 bpw · 48.68 GB)",   "#0ea5e9"),
        ("turbo", "ROQ-Turbo (3.02 bpw · 37.24 GB)", "#f97316"),
        ("ultra", "ROQ-Ultra (2.53 bpw · 31.21 GB)", "#8b5cf6"),
    ]
    m_max = kl_blocks["max"]["MEAN (ALL)"]
    m_pro = kl_blocks["pro"]["MEAN (ALL)"]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .dom { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .num { font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #374151; }',
        '  .axis { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · EXACT FULL-VOCABULARY (262,144) HELD-OUT LOGIT FIDELITY</text>',
        '<text x="36" y="64" class="title">Mistral-5 Nano 95B-A7B — Per-Domain KL Divergence &amp; Perplexity Drift vs Native</text>',
        '<text x="36" y="86" class="subtitle">6 held-out domains (6,132 tokens, zero calibration overlap, BF16 DSA KV cache, zero NaNs across all 4 tiers)</text>',
    ]

    kpis = [
        ("ROQ-MAX MEAN KL", f"{m_max['kl']:.5f}", "10.0× lower than OXIL 0.070 · 100.00% Top-5", True),
        ("ROQ-PRO MEAN KL", f"{m_pro['kl']:.5f}", f"{m_pro['top1']:.2f}% Top-1 · {m_pro['top5']:.2f}% Top-5 · +0.69% ΔPPL", False),
        ("ROQ-MAX TOKEN MATCH", f"{m_max['top1']:.2f}%", "Top-1 match · 6,132/6,132 Ref Top-1 in Top-5", False),
        ("ROQ-TURBO (34.68 GiB)", "91.34% Top-1", "Smaller than OXIL 34.9 GiB · 99.54% Top-5", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    lx, ly = 44, 212
    for tk, tlbl, col in tiers:
        svg.append(f'<rect x="{lx}" y="{ly-10}" width="11" height="11" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx+16}" y="{ly}" class="leg">{esc(tlbl)}</text>')
        lx += 262

    lx0, ly0, lw, lh = 36, 226, 560, 352
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Per-Domain KL Divergence vs Native (Lower is Better)</text>')
    svg.append(f'<text x="{lx0+lw-18}" y="{ly0+28}" text-anchor="end" class="axis">ROQ-Max Top-1 / Top-5</text>')

    plot_x, plot_w = lx0 + 104, 315
    max_kl = 0.55
    for tick in [0.0, 0.10, 0.25, 0.40, 0.55]:
        tx = plot_x + (tick / max_kl) * plot_w
        svg.append(f'<line x1="{tx:.1f}" y1="{ly0+42}" x2="{tx:.1f}" y2="{ly0+lh-32}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{tx:.1f}" y="{ly0+lh-14}" text-anchor="middle" class="axis">{tick:.2f}</text>')

    row_h = 46
    for di, dom in enumerate(doms):
        ry = ly0 + 50 + di * row_h
        svg.append(f'<text x="{plot_x-10}" y="{ry+21}" text-anchor="end" class="dom">{esc(dom)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            v = kl_blocks[tk][dom]["kl"]
            bw = max(2.0, min(plot_w, (v / max_kl) * plot_w))
            by = ry + ti * 8
            svg.append(f'<rect x="{plot_x}" y="{by}" width="{bw:.1f}" height="6.5" rx="2" fill="{col}"/>')
        mx = kl_blocks["max"][dom]
        svg.append(f'<text x="{plot_x + plot_w + 10}" y="{ry+21}" class="num">{mx["top1"]:5.2f}% / {mx["top5"]:6.2f}%</text>')

    rx0, ry0, rw, rh = 612, 226, 472, 352
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Perplexity Drift vs Native (% ΔPPL, Lower is Better)</text>')

    zero_x = rx0 + 125
    scale_x = 4.6
    for pct in [0, 10, 25, 45, 65]:
        tx = zero_x + pct * scale_x
        col = "#6b7280" if pct == 0 else "#e5e7eb"
        dash = "" if pct == 0 else ' stroke-dasharray="3,3"'
        svg.append(f'<line x1="{tx:.1f}" y1="{ry0+42}" x2="{tx:.1f}" y2="{ry0+rh-32}" stroke="{col}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{tx:.1f}" y="{ry0+rh-14}" text-anchor="middle" class="axis">{pct:+}%</text>')

    for di, dom in enumerate(doms):
        ry = ry0 + 50 + di * row_h
        svg.append(f'<text x="{rx0+88}" y="{ry+21}" text-anchor="end" class="dom">{esc(dom)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            dp = kl_blocks[tk][dom]["dppl"]
            clamped = max(-5.0, min(65.0, dp))
            bx = zero_x if clamped >= 0 else zero_x + clamped * scale_x
            bw = abs(clamped) * scale_x
            by = ry + ti * 8
            bar_col = "#0d9488" if dp < 0 else col
            svg.append(f'<rect x="{bx:.1f}" y="{by}" width="{max(2.0, bw):.1f}" height="6.5" rx="2" fill="{bar_col}"/>')
        m_dp = kl_blocks["max"][dom]["dppl"]
        svg.append(f'<text x="{rx0+rw-14}" y="{ry+21}" text-anchor="end" class="num">{m_dp:+.2f}%</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Max (4.45 bpw): 0.00699 KL · 97.23% Top-1 · 100.00% Top-5 · +0.26% ΔPPL · 2× AMD R9700</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "mistral5_kl_and_ppl_vs_native.svg").write_text("\n".join(svg))


def make_mistral5_frontier_chart(rows):
    W, H = 1120, 480
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .lbl { font: 700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .sub { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #4b5563; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · MISTRAL-5 NANO 95B-A7B SIZE, QUALITY &amp; THROUGHPUT FRONTIER (AMD R9700)</text>',
        '<text x="36" y="62" class="title">Compression vs Raw 5-Suite Accuracy &amp; Live Throughput on 1× and 2× AMD R9700</text>',
    ]

    lx0, ly0, lw, lh = 36, 84, 510, 356
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Disk Size (GB) vs 5-Suite Raw Accuracy (%, 180 Tasks)</text>')

    px0, py0, pw, ph = lx0 + 58, ly0 + 48, lw - 84, 256
    for yv in [78, 82, 86, 90, 94]:
        y = py0 + ph - ((yv - 78) / 16.0) * ph
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}%</text>')
    for xv in [25, 35, 45, 55, 65]:
        x = px0 + ((xv - 25) / 40.0) * pw
        svg.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" class="axis">{xv} GB</text>')

    nat_y = py0 + ph - ((rows[0]["mean"] - 78) / 16.0) * ph
    svg.append(f'<line x1="{px0}" y1="{nat_y:.1f}" x2="{px0+pw}" y2="{nat_y:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,4"/>')

    offsets = {
        "native": (-134, -20),
        "max":    (-134, 16),
        "pro":    (-128, -4),
        "turbo":  (12, -16),
        "ultra":  (12, 12),
    }
    for r in rows:
        x = px0 + ((r["gb"] - 25) / 40.0) * pw
        y = py0 + ph - ((r["mean"] - 78) / 16.0) * ph
        rad = 9 if r["key"] in ("max", "pro") else 7
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{r["color"]}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy = offsets[r["key"]]
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" class="lbl">{esc(r["name"])} ({r["mean"]:.1f}%)</text>')
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy+13:.1f}" class="sub">{esc(r["sub"])}</text>')

    rx0, ry0, rw, rh = 566, 84, 518, 356
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Live Decode Throughput on AMD R9700 (tok/s)</text>')

    bars = [
        ("Native MXFP4/BF16 (59.98 GB · 2×)",    64.1,  "#64748b"),
        ("ROQ-Ultra (31.21 GB · 1× R9700 MTP)",  97.1,  "#a78bfa"),
        ("TensorFold EXL3 3.25b (Plain, 2×)",   102.7,  "#94a3b8"),
        ("ROQ-Max (54.87 GB · Raw / MTP-2)",    122.0,  "#e11d48"),
        ("ROQ-Turbo (37.24 GB · Raw / MTP-2)",  128.1,  "#f97316"),
        ("ROQ-Ultra (31.21 GB · Raw / MTP-2)",  143.6,  "#8b5cf6"),
        ("ROQ-Ultra (31.21 GB · Batched B=32)", 822.3,  "#6d28d9"),
    ]
    bx0, bw_max = rx0 + 232, 230
    max_tps = 850.0
    for i, (lbl, tps, col) in enumerate(bars):
        y = ry0 + 54 + i * 40
        w = max(8.0, (tps / max_tps) * bw_max)
        svg.append(f'<text x="{bx0-10}" y="{y+16}" text-anchor="end" class="sub">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w:.1f}" height="20" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx0+w+6:.1f}" y="{y+16}" class="lbl">{tps:.1f}</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Max (0.00699 KL · 100% T5 · 90.0% pooled raw) · ROQ-Ultra (1× R9700 @ 97.1 tok/s · 2× B=32 @ 822.3)</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "mistral5_size_speed_quality.svg").write_text("\n".join(svg))


def load_inkling2_eval_matrix():
    specs = [
        ("native", "Official Native", "5.79 bpw · 18.85 GB", 18.85, 5.79, "#64748b"),
        ("max",    "ROQ-Max",         "5.35 bpw · 17.43 GB", 17.43, 5.35, "#e11d48"),
        ("pro",    "ROQ-Pro",         "4.40 bpw · 14.33 GB", 14.33, 4.40, "#0ea5e9"),
        ("turbo",  "ROQ-Turbo",       "3.36 bpw · 10.95 GB", 10.95, 3.36, "#f97316"),
        ("ultra",  "ROQ-Ultra",       "2.72 bpw · 8.85 GB",   8.85, 2.72, "#8b5cf6"),
    ]
    data = {k: json.loads((BENCH / f"inkling2_{k}_eval.json").read_text()) for k, *_ in specs}
    suites5 = ["humaneval", "gsm8k", "mmlu_pro", "gpqa_diamond", "aime2025"]
    suites = suites5 + ["tools"]
    rows = []
    for key, name, sub, gb, bpw, color in specs:
        ms = data[key]["suites"]
        scores = {}
        fin_scores = {}
        tot_tok = 0
        tot_s = 0.0
        p5 = t5 = 0
        for s in suites:
            sv = ms[s]
            scores[s] = (sv["passed"], sv["total"], sv["accuracy_pct"])
            fin_scores[s] = (sv["finished_passed"], sv["finished"], sv["finished_accuracy_pct"])
            tot_tok += sv["total_tokens"]
            tot_s += sv["elapsed_s"]
            if s != "tools":
                p5 += sv["passed"]
                t5 += sv["total"]
        mean5_pct = sum(scores[s][2] for s in suites5) / len(suites5)
        mean_pct = sum(scores[s][2] for s in suites) / len(suites)
        fin_mean = sum(fin_scores[s][2] for s in suites) / len(suites)
        rows.append({
            "key": key, "name": name, "sub": sub, "gb": gb, "bpw": bpw,
            "color": color, "scores": scores, "fin_scores": fin_scores,
            "mean": mean5_pct, "mean6": mean_pct, "fin_mean": fin_mean,
            "pooled5": 100.0 * p5 / max(1, t5),
            "agg_tps": tot_tok / max(0.1, tot_s),
        })
    return rows


def load_inkling2_multidomain_kl():
    txt = (BENCH / "inkling2_multidomain_kl_vs_native.txt").read_text()
    blocks = {}
    cur_tier = None
    for line in txt.splitlines():
        m = re.match(r"=== Multi-Domain Held-Out Quality: inkling2-mini-(\w+)\.roq", line)
        if m:
            cur_tier = m.group(1)
            blocks[cur_tier] = {}
            continue
        if cur_tier:
            m2 = re.match(
                r"^(Tools|Code|Math|Science|MMLU-Pro|WikiText-2|MEAN \(ALL\))\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-]?[\d.]+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%",
                line.strip()
            )
            if m2:
                dom = m2.group(1)
                blocks[cur_tier][dom] = {
                    "toks": int(m2.group(2)),
                    "ref_ppl": float(m2.group(3)),
                    "qnt_ppl": float(m2.group(4)),
                    "dppl": float(m2.group(5)),
                    "kl": float(m2.group(6)),
                    "top1": float(m2.group(7)),
                    "top5": float(m2.group(8)),
                }
    return blocks


def make_inkling2_capability_chart(rows):
    W, H = 1120, 650
    suites = [
        ("humaneval",    "HumanEval (50)"),
        ("gsm8k",        "GSM8K (50)"),
        ("mmlu_pro",     "MMLU-Pro (50)"),
        ("gpqa_diamond", "GPQA-Diamond (20)"),
        ("aime2025",     "AIME 2025 (10)"),
        ("mean",         "5-Suite Mean"),
        ("tools",        "Tools (6)*"),
    ]
    nat = rows[0]
    rmax = rows[1]
    rult = rows[4]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .cat { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .val { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1f2937; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · AMD RDNA 4 (GFX1201) · HEAD-TO-HEAD CAPABILITY BENCHMARK</text>',
        '<text x="36" y="64" class="title">Inkling-2-Mini (26B Looped MoE) — All 4 ROQ Quants vs Native NVFP4/MXFP8</text>',
        '<text x="36" y="86" class="subtitle">Identical 186 matched tasks, bit-exact o200k_base &amp; Inkling-2 chat/tool protocol via roq-serve on 2× AMD R9700 · Zero NaNs</text>',
    ]

    kpis = [
        ("ROQ-MAX 5-SUITE RAW", f"{rmax['mean']:.1f}%", f"vs {nat['mean']:.1f}% Native ({rmax['mean']-nat['mean']:+.1f} pt) · 0.0042 KL", True),
        ("ROQ-ULTRA (8.85 GB)", f"{rult['mean']:.1f}%", f"2.21× smaller · {rult['pooled5']:.1f}% pooled raw (141/180)", False),
        ("FOOTPRINT (PRO / ULTRA)", "14.3 / 8.85 GB", "Pro fits 1M ctx on 1× 32GB · Ultra < 9GB", False),
        ("LIVE BATCHED SPEED", "413.2 tok/s", "B=32 Ultra · 96.3 TP=2 / 84.4 TP=1 · 1M ctx", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    cx, cy, cwid, chgt = 36, 206, W - 72, 398
    svg.append(f'<rect x="{cx}" y="{cy}" width="{cwid}" height="{chgt}" class="card"/>')

    lx = cx + 16
    ly = cy + 28
    leg_steps = {"native": 226, "max": 200, "pro": 200, "turbo": 205, "ultra": 195}
    for r in rows:
        lbl = f"{r['name']} ({r['sub']})"
        svg.append(f'<rect x="{lx}" y="{ly-9}" width="10" height="10" rx="2" fill="{r["color"]}"/>')
        svg.append(f'<text x="{lx+14}" y="{ly}" class="leg" style="font-size:10.3px">{esc(lbl)}</text>')
        lx += leg_steps[r["key"]]

    px0, py0, pw, ph = cx + 56, cy + 56, cwid - 84, 286
    for pct in [0, 20, 40, 60, 80, 100]:
        y = py0 + ph - (pct / 100.0) * ph
        stroke = "#d1d5db" if pct > 0 else "#9ca3af"
        dash = ' stroke-dasharray="3,3"' if pct > 0 else ""
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    grp_w = pw / len(suites)
    bar_w = 20
    gap = 4
    total_bw = len(rows) * bar_w + (len(rows) - 1) * gap

    for gi, (sk, slbl) in enumerate(suites):
        gx = px0 + gi * grp_w + (grp_w - total_bw) / 2.0
        if sk == "mean":
            svg.append(f'<rect x="{px0 + gi * grp_w + 4:.1f}" y="{py0}" width="{grp_w - 8:.1f}" height="{ph}" fill="#fef2f2" opacity="0.65"/>')
        if sk == "tools":
            dx_sep = px0 + gi * grp_w
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{py0}" x2="{dx_sep:.1f}" y2="{py0+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        for ri, r in enumerate(rows):
            val = r["mean"] if sk == "mean" else r["scores"][sk][2]
            bh = (val / 100.0) * ph
            bx = gx + ri * (bar_w + gap)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{r["color"]}"/>')
            if ri in (0, 1) or sk == "mean":
                svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.0f}</text>')
        tx = px0 + gi * grp_w + grp_w / 2.0
        svg.append(f'<text x="{tx:.1f}" y="{py0 + ph + 24}" text-anchor="middle" class="cat">{esc(slbl)}</text>')

    svg.append(f'<text x="36" y="{H-18}" class="foot">Ref: Inkling-2-Mini (18.85 GB) · Raw acc (truncations = wrong) · *Tools (6) excl. from 5-suite mean</text>')
    svg.append(f'<text x="{W-36}" y="{H-18}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "inkling2_capability_vs_native.svg").write_text("\n".join(svg))


def make_inkling2_kl_ppl_chart(kl_blocks):
    W, H = 1120, 620
    doms = ["Code", "Science", "Math", "MMLU-Pro", "WikiText-2", "Tools"]
    tiers = [
        ("max",   "ROQ-Max (5.35 bpw · 17.43 GB)",   "#e11d48"),
        ("pro",   "ROQ-Pro (4.40 bpw · 14.33 GB)",   "#0ea5e9"),
        ("turbo", "ROQ-Turbo (3.36 bpw · 10.95 GB)", "#f97316"),
        ("ultra", "ROQ-Ultra (2.72 bpw · 8.85 GB)",  "#8b5cf6"),
    ]
    m_max = kl_blocks["max"]["MEAN (ALL)"]
    m_pro = kl_blocks["pro"]["MEAN (ALL)"]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 24px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .dom { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .num { font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #374151; }',
        '  .axis { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · EXACT FULL-VOCABULARY (200,058) HELD-OUT LOGIT FIDELITY</text>',
        '<text x="36" y="64" class="title">Inkling-2-Mini — Per-Domain KL Divergence &amp; Perplexity Drift vs Native</text>',
        '<text x="36" y="86" class="subtitle">6 held-out domains (1,530 scored tokens, bit-exact o200k_base, FP16 KV cache, zero NaNs across all 4 tiers)</text>',
    ]

    kpis = [
        ("ROQ-MAX MEAN KL", f"{m_max['kl']:.5f}", f"{m_max['top1']:.2f}% Top-1 · {m_max['top5']:.2f}% Top-5 · {m_max['dppl']:+.2f}% ΔPPL", True),
        ("ROQ-PRO MEAN KL", f"{m_pro['kl']:.5f}", f"{m_pro['top1']:.2f}% Top-1 · {m_pro['top5']:.2f}% Top-5 · {m_pro['dppl']:+.2f}% ΔPPL", False),
        ("ROQ-TURBO (10.95 GB)", f"{kl_blocks['turbo']['MEAN (ALL)']['kl']:.5f}", f"93.27% Top-1 · 99.48% Top-5 · 44% smaller", False),
        ("ROQ-ULTRA (8.85 GB)", f"{kl_blocks['ultra']['MEAN (ALL)']['kl']:.5f}", f"90.33% Top-1 · 98.69% Top-5 · 55% smaller", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    lx, ly = 44, 212
    for tk, tlbl, col in tiers:
        svg.append(f'<rect x="{lx}" y="{ly-10}" width="11" height="11" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx+16}" y="{ly}" class="leg">{esc(tlbl)}</text>')
        lx += 262

    lx0, ly0, lw, lh = 36, 226, 560, 352
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Per-Domain KL Divergence vs Native (Lower is Better)</text>')
    svg.append(f'<text x="{lx0+lw-18}" y="{ly0+28}" text-anchor="end" class="axis">ROQ-Max Top-1 / Top-5</text>')

    plot_x, plot_w = lx0 + 104, 315
    max_kl = 0.20
    for tick in [0.0, 0.05, 0.10, 0.15, 0.20]:
        tx = plot_x + (tick / max_kl) * plot_w
        svg.append(f'<line x1="{tx:.1f}" y1="{ly0+42}" x2="{tx:.1f}" y2="{ly0+lh-32}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{tx:.1f}" y="{ly0+lh-14}" text-anchor="middle" class="axis">{tick:.2f}</text>')

    row_h = 46
    for di, dom in enumerate(doms):
        ry = ly0 + 50 + di * row_h
        svg.append(f'<text x="{plot_x-10}" y="{ry+21}" text-anchor="end" class="dom">{esc(dom)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            v = kl_blocks[tk][dom]["kl"]
            bw = max(2.0, min(plot_w, (v / max_kl) * plot_w))
            by = ry + ti * 8
            svg.append(f'<rect x="{plot_x}" y="{by}" width="{bw:.1f}" height="6.5" rx="2" fill="{col}"/>')
        mx = kl_blocks["max"][dom]
        svg.append(f'<text x="{plot_x + plot_w + 10}" y="{ry+21}" class="num">{mx["top1"]:5.2f}% / {mx["top5"]:6.2f}%</text>')

    rx0, ry0, rw, rh = 612, 226, 472, 352
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Perplexity Drift vs Native (% ΔPPL, Lower is Better)</text>')

    zero_x = rx0 + 185
    scale_x = 8.2
    for pct in [-10, 0, 10, 20, 25]:
        tx = zero_x + pct * scale_x
        col = "#6b7280" if pct == 0 else "#e5e7eb"
        dash = "" if pct == 0 else ' stroke-dasharray="3,3"'
        svg.append(f'<line x1="{tx:.1f}" y1="{ry0+42}" x2="{tx:.1f}" y2="{ry0+rh-32}" stroke="{col}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{tx:.1f}" y="{ry0+rh-14}" text-anchor="middle" class="axis">{pct:+}%</text>')

    for di, dom in enumerate(doms):
        ry = ry0 + 50 + di * row_h
        svg.append(f'<text x="{rx0+88}" y="{ry+21}" text-anchor="end" class="dom">{esc(dom)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            dp = kl_blocks[tk][dom]["dppl"]
            clamped = max(-11.5, min(25.0, dp))
            bx = zero_x if clamped >= 0 else zero_x + clamped * scale_x
            bw = abs(clamped) * scale_x
            by = ry + ti * 8
            bar_col = "#0d9488" if dp < 0 else col
            svg.append(f'<rect x="{bx:.1f}" y="{by}" width="{max(2.0, bw):.1f}" height="6.5" rx="2" fill="{bar_col}"/>')
        m_dp = kl_blocks["max"][dom]["dppl"]
        svg.append(f'<text x="{rx0+rw-14}" y="{ry+21}" text-anchor="end" class="num">{m_dp:+.2f}%</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Max (5.35 bpw): 0.00423 KL · 98.10% Top-1 · 100.00% Top-5 · -0.49% ΔPPL · 2× AMD R9700</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "inkling2_kl_and_ppl_vs_native.svg").write_text("\n".join(svg))


def make_inkling2_frontier_chart(rows):
    W, H = 1120, 480
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .lbl { font: 700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .sub { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #4b5563; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · INKLING-2-MINI SIZE, QUALITY &amp; THROUGHPUT FRONTIER (AMD R9700)</text>',
        '<text x="36" y="62" class="title">Compression vs Raw 5-Suite Accuracy &amp; Live Throughput on 1× and 2× AMD R9700</text>',
    ]

    lx0, ly0, lw, lh = 36, 84, 510, 356
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Disk Size (GB) vs 5-Suite Raw Accuracy (%, 180 Tasks)</text>')

    px0, py0, pw, ph = lx0 + 58, ly0 + 48, lw - 84, 256
    for yv in [74, 78, 82, 86, 90]:
        y = py0 + ph - ((yv - 74) / 16.0) * ph
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}%</text>')
    for xv in [6, 10, 14, 18, 22]:
        x = px0 + ((xv - 6) / 16.0) * pw
        svg.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" class="axis">{xv} GB</text>')

    nat_y = py0 + ph - ((rows[0]["mean"] - 74) / 16.0) * ph
    svg.append(f'<line x1="{px0}" y1="{nat_y:.1f}" x2="{px0+pw}" y2="{nat_y:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,4"/>')

    offsets = {
        "native": (-134, -22),
        "max":    (-134, -4),
        "pro":    (12, 4),
        "turbo":  (12, -8),
        "ultra":  (12, 8),
    }
    for r in rows:
        x = px0 + ((r["gb"] - 6) / 16.0) * pw
        y = py0 + ph - ((r["mean"] - 74) / 16.0) * ph
        rad = 9 if r["key"] in ("max", "ultra") else 7
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{r["color"]}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy = offsets[r["key"]]
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" class="lbl">{esc(r["name"])} ({r["mean"]:.1f}%)</text>')
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy+13:.1f}" class="sub">{esc(r["sub"])}</text>')

    rx0, ry0, rw, rh = 566, 84, 518, 356
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Live Decode Throughput on AMD R9700 (48 Looped Visits)</text>')

    bars = [
        ("ROQ-Max (17.43 GB · 1× R9700)",      74.0,  "#fb7185"),
        ("ROQ-Turbo (10.95 GB · 1× R9700)",    77.6,  "#fb923c"),
        ("ROQ-Ultra (8.85 GB · 1× R9700)",     84.4,  "#a78bfa"),
        ("ROQ-Max (17.43 GB · 2× R9700)",      86.9,  "#e11d48"),
        ("ROQ-Turbo (10.95 GB · 2× R9700)",    89.2,  "#f97316"),
        ("ROQ-Ultra (8.85 GB · 2× R9700)",     96.3,  "#8b5cf6"),
        ("ROQ-Ultra (8.85 GB · Batched B=32)", 413.2, "#6d28d9"),
    ]
    bx0, bw_max = rx0 + 232, 230
    max_tps = 430.0
    for i, (lbl, tps, col) in enumerate(bars):
        y = ry0 + 54 + i * 40
        w = max(8.0, (tps / max_tps) * bw_max)
        svg.append(f'<text x="{bx0-10}" y="{y+16}" text-anchor="end" class="sub">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w:.1f}" height="20" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx0+w+6:.1f}" y="{y+16}" class="lbl">{tps:.1f}</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Max (0.00423 KL · 100% Top-5 · 85.4% raw) · ROQ-Ultra (8.85 GB · 77.0% raw · 84.4 TP=1 / 96.3 TP=2 / 413.2 B=32)</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "inkling2_size_speed_quality.svg").write_text("\n".join(svg))


def load_flash422b_eval_matrix():
    specs4 = [
        ("native", "Official Native", "4.90 bpw · 258.26 GB", 258.26, 4.90, "#64748b"),
        ("pro",    "ROQ-Pro",         "2.62 bpw · 138.08 GB", 138.08, 2.62, "#0ea5e9"),
        ("turbo",  "ROQ-Turbo",       "1.66 bpw · 87.65 GB",   87.65, 1.66, "#f97316"),
        ("ultra",  "ROQ-Ultra (0 RAM)","1.09 bpw · 57.73 GB",  57.73, 1.09, "#8b5cf6"),
    ]
    data = {k: json.loads((BENCH / f"mistral5_flash_422b_{k}_eval.json").read_text()) for k, *_ in specs4}
    suites3 = ["humaneval", "gsm8k", "mmlu_pro"]
    suites4 = suites3 + ["tools"]
    suites5 = ["humaneval", "gsm8k", "mmlu_pro", "gpqa_diamond", "aime2025"]
    suites6 = suites5 + ["tools"]
    ref_ids4 = {s: {d["id"] for d in data["native"]["suites"][s]["details"]} for s in suites4}
    rows = []
    for key, name, sub, gb, bpw, color in specs4:
        ms = data[key]["suites"]
        scores4, scores6 = {}, {}
        for s in suites4:
            matched = [d for d in ms[s]["details"] if d["id"] in ref_ids4[s]]
            p = sum(1 for d in matched if d["passed"])
            scores4[s] = (p, len(matched), 100.0 * p / len(matched))
        mean3 = sum(scores4[s][2] for s in suites3) / len(suites3)
        mean4 = sum(scores4[s][2] for s in suites4) / len(suites4)
        mean5 = None
        mean6 = None
        if all(s in ms for s in suites6):
            for s in suites6:
                det = ms[s]["details"]
                p = sum(1 for d in det if d["passed"])
                scores6[s] = (p, len(det), 100.0 * p / len(det))
            mean5 = sum(scores6[s][2] for s in suites5) / len(suites5)
            mean6 = sum(scores6[s][2] for s in suites6) / len(suites6)
        rows.append({
            "key": key, "name": name, "sub": sub, "gb": gb, "bpw": bpw,
            "color": color, "scores4": scores4, "mean3": mean3, "mean4": mean4,
            "scores6": scores6, "mean5": mean5, "mean6": mean6,
        })
    return rows


def load_flash422b_kl():
    txt = (BENCH / "mistral5_flash_422b_kl_vs_native.txt").read_text()
    blocks = {}
    cur_tier = None
    for line in txt.splitlines():
        m = re.match(r"=== Multi-Domain Held-Out Quality: nemochonk-flash-422b-(\w+)\.roq", line)
        if m:
            cur_tier = m.group(1)
            blocks[cur_tier] = {}
            continue
        if cur_tier:
            m2 = re.match(
                r"^(Tools|Code|Math|Science|MMLU-Pro|WikiText-2|MEAN \(ALL\))\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-]?[\d.]+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%",
                line.strip()
            )
            if m2:
                blocks[cur_tier][m2.group(1)] = {
                    "toks": int(m2.group(2)),
                    "ref_ppl": float(m2.group(3)),
                    "qnt_ppl": float(m2.group(4)),
                    "dppl": float(m2.group(5)),
                    "kl": float(m2.group(6)),
                    "top1": float(m2.group(7)),
                    "top5": float(m2.group(8)),
                }
    return blocks


def make_flash422b_capability_chart(rows):
    W, H = 1120, 660
    nat, pro, turbo, ultra = rows[0], rows[1], rows[2], rows[3]
    ret_ultra = 100.0 * ultra["mean3"] / nat["mean3"]
    ret_turbo = 100.0 * turbo["mean3"] / nat["mean3"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 23px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 23px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 23px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .cat { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .val { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1f2937; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .ptitle { font: 700 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · AMD RDNA 4 (GFX1201) · MISTRAL-5 FLASH 422B-A24B CAPABILITY BENCHMARK</text>',
        '<text x="36" y="64" class="title">NemoChonk-Flash-422B — Pure-VRAM ROQ-Ultra (0 GB RAM) &amp; ROQ-Turbo vs Native (258 GB)</text>',
        '<text x="36" y="86" class="subtitle">ROQ-QT v2 (20-iter VEM + WAVA) + ReLU² Cauchy-Schwarz + Step-128 H_z GPTQ + 16.26% Dead-Neuron Compaction · 2× AMD R9700</text>',
    ]
    kpis = [
        ("PURE-VRAM ULTRA (0 GB RAM)", f"{ret_ultra:.1f}%", f"{ultra['mean3']:.1f}% vs {nat['mean3']:.1f}% Native · 53.8 GiB", True),
        ("ULTRA 5-SUITE RAW (180)",    f"{ultra['mean5']:.1f}%", f"96% HE · 92% GSM · 85% GPQA · 80% AIME", False),
        ("ROQ-TURBO 5-SUITE RAW",      f"{turbo['mean5']:.1f}%", f"100% HE · 98% GSM · 90% GPQA · 80% AIME", False),
        ("PURE-VRAM COMPRESSION",      "4.47×", f"258.26 → 57.73 GB (1.09 bpw · 58.3 tok/s)", False),
    ]
    for idx, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + idx * 268
        svg.append(f'<rect x="{x}" y="102" width="252" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="123" class="kpi-lbl">{lbl}</text>')
        svg.append(f'<text x="{x+16}" y="154" class="{"kpi-val-red" if red else "kpi-val"}">{val}</text>')
        svg.append(f'<text x="{x+16}" y="174" class="kpi-sub">{sub}</text>')

    # Left panel: 4-way matched vs Official Native (81 tasks)
    lx, ly, lw, lh = 36, 200, 560, 412
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx+18}" y="{ly+26}" class="ptitle">Matched 4-Way vs Official Native (81 Identical Tasks)</text>')
    for idx, r in enumerate(rows):
        gx = lx + 18 + (idx % 2) * 265
        gy = ly + 42 + (idx // 2) * 18
        svg.append(f'<rect x="{gx}" y="{gy}" width="11" height="11" rx="2" fill="{r["color"]}"/>')
        svg.append(f'<text x="{gx+16}" y="{gy+10}" class="leg">{esc(r["name"])} ({esc(r["sub"])})</text>')

    px, py, pw, ph = lx + 46, ly + 92, lw - 64, 272
    for pct in [0, 25, 50, 75, 100]:
        y = py + ph - (pct / 100.0) * ph
        svg.append(f'<line x1="{px}" y1="{y:.1f}" x2="{px+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    cats4 = [("humaneval", "HumanEval"), ("gsm8k", "GSM8K"), ("mmlu_pro", "MMLU-Pro"), ("mean3", "3-Suite Mean"), ("tools", "Tools (6)*")]
    gw = pw / len(cats4)
    bw = 18
    for ci, (ck, clbl) in enumerate(cats4):
        cx = px + ci * gw + (gw - len(rows) * (bw + 3)) / 2
        if ck == "mean3":
            svg.append(f'<rect x="{px + ci * gw + 2:.1f}" y="{py}" width="{gw - 4:.1f}" height="{ph}" fill="#fef2f2" opacity="0.65"/>')
        if ck == "tools":
            dx_sep = px + ci * gw
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{py}" x2="{dx_sep:.1f}" y2="{py+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        for ri, r in enumerate(rows):
            v = r["mean3"] if ck == "mean3" else r["scores4"][ck][2]
            bh = (v / 100.0) * ph
            bx = cx + ri * (bw + 3)
            by = py + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{r["color"]}"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
        svg.append(f'<text x="{px + ci * gw + gw/2:.1f}" y="{py+ph+22}" text-anchor="middle" class="cat">{clbl}</text>')

    # Right panel: Full 5-Suite + Tools (186 tasks) ROQ-Turbo vs Pure-VRAM ROQ-Ultra
    rx, ry, rw, rh = 614, 200, 470, 412
    svg.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx+18}" y="{ry+26}" class="ptitle">Full 5-Suite Raw (180 Tasks) + Tools*: Turbo vs Ultra</text>')
    for idx, r in enumerate([turbo, ultra]):
        gx = rx + 18
        gy = ry + 42 + idx * 18
        svg.append(f'<rect x="{gx}" y="{gy}" width="11" height="11" rx="2" fill="{r["color"]}"/>')
        svg.append(f'<text x="{gx+16}" y="{gy+10}" class="leg">{esc(r["name"])} — {esc(r["sub"])} (5-Suite {r["mean5"]:.1f}%)</text>')

    rpx, rpy, rpw, rph = rx + 44, ry + 92, rw - 60, 272
    for pct in [0, 25, 50, 75, 100]:
        y = rpy + rph - (pct / 100.0) * rph
        svg.append(f'<line x1="{rpx}" y1="{y:.1f}" x2="{rpx+rpw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{rpx-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    cats6 = [("humaneval", "HE"), ("gsm8k", "GSM8K"), ("mmlu_pro", "MMLU"), ("gpqa_diamond", "GPQA"), ("aime2025", "AIME25"), ("mean5", "5-Mean"), ("tools", "Tools*")]
    rgw = rpw / len(cats6)
    rbw = 20
    for ci, (ck, clbl) in enumerate(cats6):
        cx = rpx + ci * rgw + (rgw - 2 * (rbw + 4)) / 2
        if ck == "mean5":
            svg.append(f'<rect x="{rpx + ci * rgw + 2:.1f}" y="{rpy}" width="{rgw - 4:.1f}" height="{rph}" fill="#fef2f2" opacity="0.65"/>')
        if ck == "tools":
            dx_sep = rpx + ci * rgw
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{rpy}" x2="{dx_sep:.1f}" y2="{rpy+rph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        for ri, r in enumerate([turbo, ultra]):
            v = r["mean5"] if ck == "mean5" else r["scores6"][ck][2]
            bh = (v / 100.0) * rph
            bx = cx + ri * (rbw + 4)
            by = rpy + rph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rbw}" height="{bh:.1f}" rx="3" fill="{r["color"]}"/>')
            svg.append(f'<text x="{bx+rbw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
        svg.append(f'<text x="{rpx + ci * rgw + rgw/2:.1f}" y="{rpy+rph+22}" text-anchor="middle" class="cat">{clbl}</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">Ref: NemoChonk-Flash-422B (258.26 GB) · Raw acc (truncations = wrong) · *Tools (6) excl. from means</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "mistral5_flash_422b_capability_vs_native.svg").write_text("\n".join(svg))


def make_flash422b_kl_ppl_chart(kl_blocks):
    W, H = 1120, 520
    tiers = [
        ("pro",   "ROQ-Pro (2.62 bpw · 138.08 GB)",         "#0ea5e9"),
        ("turbo", "ROQ-Turbo (1.66 bpw · 87.65 GB)",        "#f97316"),
        ("ultra", "ROQ-Ultra (1.09 bpw · 57.73 GB · 0 RAM)","#8b5cf6"),
    ]
    doms = ["Tools", "Code", "Math", "Science", "MMLU-Pro", "WikiText-2", "MEAN (ALL)"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .dom { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .num { font: 600 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #374151; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · EXACT FULL-VOCABULARY (262,144) HELD-OUT QUALITY VS OFFICIAL NATIVE</text>',
        '<text x="36" y="62" class="title">NemoChonk-Flash-422B — 6-Domain KL Divergence &amp; Top-5 Token Agreement vs Native (258.26 GB)</text>',
        '<text x="36" y="84" class="subtitle">3,066 held-out tokens (6 domains × 511) evaluated against Official Native MXFP4/BF16 · Zero NaNs</text>',
    ]
    for idx, (_, lbl, col) in enumerate(tiers):
        gx = 36 + idx * 355
        svg.append(f'<rect x="{gx}" y="98" width="12" height="12" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{gx+18}" y="109" class="leg">{esc(lbl)}</text>')

    # Left: KL Divergence (Lower is Better)
    lx, ly, lw, lh = 36, 122, 515, 360
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx+18}" y="{ly+28}" class="ptitle">Per-Domain KL Divergence vs Native (Lower is Better)</text>')
    max_kl = 1.15
    bx0, bw_max = lx + 110, 315
    for di, d in enumerate(doms):
        gy = ly + 50 + di * 43
        svg.append(f'<text x="{bx0-10}" y="{gy+22}" text-anchor="end" class="dom">{esc(d)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            kl = kl_blocks[tk][d]["kl"]
            w = max(3.0, (min(kl, max_kl) / max_kl) * bw_max)
            by = gy + ti * 11
            svg.append(f'<rect x="{bx0}" y="{by}" width="{w:.1f}" height="9" rx="2" fill="{col}"/>')
            svg.append(f'<text x="{bx0+w+5:.1f}" y="{by+8.5:.1f}" class="num">{kl:.3f}</text>')

    # Right: Top-5 Agreement % (Higher is Better)
    rx, ry, rw, rh = 569, 122, 515, 360
    svg.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx+18}" y="{ry+28}" class="ptitle">Ref Top-1 in Quant Top-5 Agreement (262,144 Vocab)</text>')
    rbx0, rbw_max = rx + 110, 315
    for di, d in enumerate(doms):
        gy = ry + 50 + di * 43
        svg.append(f'<text x="{rbx0-10}" y="{gy+22}" text-anchor="end" class="dom">{esc(d)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            t5 = kl_blocks[tk][d]["top5"]
            w = max(3.0, ((max(t5, 80.0) - 80.0) / 20.0) * rbw_max)
            by = gy + ti * 11
            svg.append(f'<rect x="{rbx0}" y="{by}" width="{w:.1f}" height="9" rx="2" fill="{col}"/>')
            svg.append(f'<text x="{rbx0+w+5:.1f}" y="{by+8.5:.1f}" class="num">{t5:.2f}%</text>')

    u_kl = kl_blocks["ultra"]["MEAN (ALL)"]["kl"]
    u_t5 = kl_blocks["ultra"]["MEAN (ALL)"]["top5"]
    svg.append(f'<text x="36" y="{H-16}" class="foot">ROQ-Pro: 0.153 KL · 98.92% Top-5 | ROQ-Turbo: 0.309 KL · 97.52% Top-5 | Pure-VRAM ROQ-Ultra: {u_kl:.3f} KL · {u_t5:.2f}% Top-5</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "mistral5_flash_422b_kl_and_ppl_vs_native.svg").write_text("\n".join(svg))


def make_flash422b_frontier_chart(rows):
    W, H = 1120, 480
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .lbl { font: 700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .sub { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #4b5563; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ · MISTRAL-5 FLASH 422B-A24B SIZE, QUALITY &amp; SPEED FRONTIER (2× AMD R9700)</text>',
        '<text x="36" y="62" class="title">422B Compression vs Matched Quality Retention &amp; Live Decode Throughput (0 GB RAM on Ultra)</text>',
    ]
    lx0, ly0, lw, lh = 36, 84, 510, 356
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Disk Footprint (GB) vs Matched 3-Suite Raw Accuracy (%, 75 Tasks)</text>')

    px0, py0, pw, ph = lx0 + 58, ly0 + 48, lw - 84, 256
    for yv in [80, 85, 90, 95, 100]:
        y = py0 + ph - ((yv - 80) / 20.0) * ph
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}%</text>')
    for xv in [50, 100, 150, 200, 250]:
        x = px0 + ((xv - 40) / 230.0) * pw
        svg.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" class="axis">{xv} GB</text>')

    # 64 GB 2x R9700 Pure-VRAM line
    vram_x = px0 + ((64.0 - 40) / 230.0) * pw
    svg.append(f'<line x1="{vram_x:.1f}" y1="{py0}" x2="{vram_x:.1f}" y2="{py0+ph}" stroke="#8b5cf6" stroke-width="1.5" stroke-dasharray="5,4"/>')
    svg.append(f'<text x="{vram_x+4:.1f}" y="{py0+12}" class="sub">64 GB Pure-VRAM Line</text>')
    # EXL3 95.2 GiB (102.2 GB) reference vertical mark
    exl_x = px0 + ((102.2 - 40) / 230.0) * pw
    svg.append(f'<line x1="{exl_x:.1f}" y1="{py0+20}" x2="{exl_x:.1f}" y2="{py0+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="3,3"/>')
    svg.append(f'<text x="{exl_x+4:.1f}" y="{py0+250}" class="sub">EXL3 102 GB</text>')

    offsets = {
        "native": (-134, -14),
        "pro":    (12, 8),
        "turbo":  (12, -2),
        "ultra":  (12, 8),
    }
    for r in rows:
        x = px0 + ((r["gb"] - 40) / 230.0) * pw
        y = py0 + ph - ((r["mean3"] - 80) / 20.0) * ph
        rad = 9 if r["key"] in ("ultra", "turbo") else 7
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{r["color"]}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy = offsets[r["key"]]
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" class="lbl">{esc(r["name"])} ({r["mean3"]:.1f}%)</text>')
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy+13:.1f}" class="sub">{esc(r["sub"])}</text>')

    rx0, ry0, rw, rh = 566, 84, 518, 356
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Live Decode Throughput on 2× AMD R9700 (422B Params)</text>')

    bars = [
        ("Official Native (258 GB · 24/36 Staged)", 2.5,  "#64748b"),
        ("ROQ-Pro (138.08 GB · 7/36 Staged)",       9.2,  "#0ea5e9"),
        ("ROQ-Turbo (87.65 GB · 0/36 Staged)",     26.0,  "#f97316"),
        ("ROQ-Turbo (87.65 GB · Batched B=16)",    43.0,  "#ea580c"),
        ("ROQ-Ultra (57.73 GB · 0 GB RAM · MTP)",  58.3,  "#8b5cf6"),
        ("ROQ-Ultra (57.73 GB · Batched B=8)",    123.7,  "#7c3aed"),
        ("ROQ-Ultra (57.73 GB · Batched B=16)",   151.2,  "#6d28d9"),
    ]
    bx0, bw_max = rx0 + 245, 220
    max_tps = 165.0
    for i, (lbl, tps, col) in enumerate(bars):
        y = ry0 + 54 + i * 40
        w = max(6.0, (tps / max_tps) * bw_max)
        svg.append(f'<text x="{bx0-10}" y="{y+16}" text-anchor="end" class="sub">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w:.1f}" height="20" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx0+w+6:.1f}" y="{y+16}" class="lbl">{tps:.1f}</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">Pure-VRAM ROQ-Ultra: 57.73 GB (0 GB RAM) · 94.2% 3-suite raw vs Native · 58.3 tok/s MTP (151.2 B=16)</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "mistral5_flash_422b_size_speed_quality.svg").write_text("\n".join(svg))


def load_muse_glimmer_eval_matrix():
    specs = [
        ("bf16",     "Official BF16",  "16.00 bpw · 59.58 GB", 59.58, 16.00, "#64748b"),
        ("v4_pro",   "ROQ-v4-Pro",     "4.08 bpw · 14.20 GB",  14.20,  4.08, "#0ea5e9"),
        ("v4_turbo", "ROQ-v4-Turbo",   "3.01 bpw · 10.49 GB",  10.49,  3.01, "#dc2626"),
        ("v4_ultra", "ROQ-v4-Ultra",   "2.48 bpw · 8.65 GB",    8.65,  2.48, "#8b5cf6"),
        ("max",      "ROQ-Max v3",     "5.60 bpw · 19.49 GB",  19.49,  5.60, "#f97316"),
    ]
    data = {k: json.loads((BENCH / f"muse_glimmer_30b_{k}_eval.json").read_text()) for k, *_ in specs}
    suites5 = ["humaneval", "gsm8k", "mmlu_pro", "gpqa_diamond", "aime2025"]
    suites = suites5 + ["tools"]
    rows = []
    for key, name, sub, gb, bpw, color in specs:
        ms = data[key]["suites"]
        scores, fin_scores = {}, {}
        p5 = t5 = 0
        for s in suites:
            scores[s] = ms[s]["accuracy_pct"]
            fin_scores[s] = ms[s]["finished_accuracy_pct"]
            if s != "tools":
                p5 += ms[s]["passed"]
                t5 += ms[s]["total"]
        rows.append({
            "key": key, "name": name, "sub": sub, "gb": gb, "bpw": bpw, "color": color,
            "scores": scores, "fin_scores": fin_scores,
            "mean": sum(scores[s] for s in suites5) / len(suites5),
            "mean6": sum(scores.values()) / len(suites),
            "fin_mean": sum(fin_scores.values()) / len(suites),
            "pooled5": 100.0 * p5 / max(1, t5),
        })
    return rows


def load_muse_glimmer_kl():
    blocks = {}
    for fname in ("muse_glimmer_30b_kl_vs_bf16.txt", "muse_glimmer_30b_v4_kl_vs_bf16.txt"):
        p = BENCH / fname
        if not p.exists():
            continue
        cur_tier = None
        for line in p.read_text().splitlines():
            m = re.match(r"=== Multi-Domain Held-Out Quality: muse-glimmer-30b-([\w-]+)\.roq", line)
            if m:
                cur_tier = m.group(1)
                if cur_tier not in blocks:
                    blocks[cur_tier] = {}
                continue
            if cur_tier:
                m2 = re.match(
                    r"^(Code|Math|MMLU-Pro|Science|Tools|MEAN \(ALL\))\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-]?[\d.]+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%",
                    line.strip()
                )
                if m2 and (m2.group(1) != "MEAN (ALL)" or int(m2.group(2)) == 2555):
                    blocks[cur_tier][m2.group(1)] = {
                        "toks": int(m2.group(2)), "ref_ppl": float(m2.group(3)),
                        "qnt_ppl": float(m2.group(4)), "dppl": float(m2.group(5)),
                        "kl": float(m2.group(6)), "top1": float(m2.group(7)), "top5": float(m2.group(8)),
                    }
    return blocks


def make_muse_glimmer_capability_chart(rows):
    W, H = 1120, 620
    bf16, v4pro, v4turbo, v4ultra, rmax = rows
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 22px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 22px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #be123c; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .cat { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .val { font: 700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1f2937; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ v4 · AMD RDNA 4 (GFX1201) · ZERO-LUT ALGEBRAIC TRELLIS + 2-SIDED RHT + BLOCK-16 LDLQ</text>',
        '<text x="36" y="64" class="title">Muse-Glimmer-1.5-30B — ROQ v4 Matched Evaluation vs Official BF16 (59.58 GB)</text>',
        '<text x="36" y="86" class="subtitle">186 identical tasks (HumanEval 50 · GSM8K 50 · MMLU-Pro 50 · GPQA-Diamond 20 · AIME 2025 10 · Tools 6) · Beats Ora Computing in size &amp; speed</text>',
    ]
    kpis = [
        ("ROQ-v4-TURBO (10.49 GB · 5.68×)", f"{v4turbo['mean']:.1f}% raw", f"{v4turbo['pooled5']:.1f}% pooled ({100.0*v4turbo['pooled5']/bf16['pooled5']:.1f}% BF16) · 71.7 tok/s", True),
        ("ROQ-v4-ULTRA (8.65 GB · 6.89×)",  f"{v4ultra['mean']:.1f}% raw", f"{v4ultra['pooled5']:.1f}% pooled (+21.6pp vs v1) · 79.8 tok/s", False),
        ("ROQ-v4-PRO (14.20 GB · 4.20×)",   "0.0328 KL", f"-13.9% KL vs 19.49 GB v3-Max · 99.92% T5", False),
        ("PEAK SPEED VS BF16",              "4.48× dec", f"79.8 vs 17.8 tok/s B=1 · 1,614 tok/s prefill", False),
    ]
    for idx, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + idx * 268
        svg.append(f'<rect x="{x}" y="102" width="252" height="80" class="card"/>')
        svg.append(f'<text x="{x+16}" y="123" class="kpi-lbl">{lbl}</text>')
        svg.append(f'<text x="{x+16}" y="152" class="{"kpi-val-red" if red else "kpi-val"}">{val}</text>')
        svg.append(f'<text x="{x+16}" y="172" class="kpi-sub">{sub}</text>')

    cx0, cy0, cw, ch = 36, 198, 1048, 384
    svg.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" class="card"/>')
    for idx, r in enumerate(rows):
        gx = cx0 + 18 + idx * 206
        svg.append(f'<rect x="{gx}" y="{cy0+16}" width="11" height="11" rx="2" fill="{r["color"]}"/>')
        svg.append(f'<text x="{gx+16}" y="{cy0+26}" class="leg">{esc(r["name"])} ({r["gb"]:.2f} GB)</text>')

    px, py, pw, ph = cx0 + 50, cy0 + 52, cw - 72, 286
    for pct in [0, 25, 50, 75, 100]:
        y = py + ph - (pct / 100.0) * ph
        svg.append(f'<line x1="{px}" y1="{y:.1f}" x2="{px+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    cats = [("humaneval", "HumanEval"), ("gsm8k", "GSM8K"), ("mmlu_pro", "MMLU-Pro"),
            ("gpqa_diamond", "GPQA-Diam"), ("aime2025", "AIME 2025"), ("mean", "5-Suite Mean"), ("tools", "Tools (6)*")]
    gw = pw / len(cats)
    bw = 19
    for ci, (ck, clbl) in enumerate(cats):
        xstart = px + ci * gw + (gw - len(rows) * (bw + 3)) / 2
        if ck == "mean":
            svg.append(f'<rect x="{px + ci * gw + 4:.1f}" y="{py}" width="{gw - 8:.1f}" height="{ph}" fill="#fef2f2" opacity="0.65"/>')
        if ck == "tools":
            dx_sep = px + ci * gw
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{py}" x2="{dx_sep:.1f}" y2="{py+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        for ri, r in enumerate(rows):
            v = r["mean"] if ck == "mean" else r["scores"][ck]
            bh = (v / 100.0) * ph
            bx = xstart + ri * (bw + 3)
            by = py + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{r["color"]}"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val">{v:.0f}</text>')
        svg.append(f'<text x="{px + ci * gw + gw/2:.1f}" y="{py+ph+24}" text-anchor="middle" class="cat">{clbl}</text>')

    svg.append(f'<text x="36" y="{H-14}" class="foot">Ref: Muse-Glimmer-1.5-30B (59.58 GB BF16) · Raw acc (truncations = wrong) · *Tools (6) excl. from 5-suite mean</text>')
    svg.append(f'<text x="{W-36}" y="{H-14}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "muse_glimmer_30b_capability_vs_bf16.svg").write_text("\n".join(svg))


def make_muse_glimmer_kl_ppl_chart(kl_blocks):
    W, H = 1120, 500
    tiers = [
        ("v4-pro",   "ROQ-v4-Pro (4.08 bpw · 14.20 GB)",   "#0ea5e9"),
        ("max",      "ROQ-Max v3 (5.60 bpw · 19.49 GB)",   "#f97316"),
        ("v4-turbo", "ROQ-v4-Turbo (3.01 bpw · 10.49 GB)", "#dc2626"),
        ("v4-ultra", "ROQ-v4-Ultra (2.48 bpw · 8.65 GB)",  "#8b5cf6"),
    ]
    doms = ["Code", "Math", "MMLU-Pro", "Science", "Tools", "MEAN (ALL)"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .dom { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .num { font: 600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #374151; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ v4 · EXACT FULL-VOCABULARY (202,048) 5-DOMAIN HELD-OUT QUALITY VS OFFICIAL BF16</text>',
        '<text x="36" y="62" class="title">Muse-Glimmer-1.5-30B — ROQ v4 Per-Domain KL Divergence &amp; Top-5 Agreement vs BF16</text>',
        '<text x="36" y="84" class="subtitle">2,555 held-out tokens (5 domains × 511) evaluated against Official BF16 · ROQ-v4-Pro (14.20 GB) beats 19.49 GB ROQ-Max v3 by -13.9% KL</text>',
    ]
    for idx, (_, lbl, col) in enumerate(tiers):
        gx = 36 + idx * 268
        svg.append(f'<rect x="{gx}" y="98" width="12" height="12" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{gx+18}" y="109" class="leg">{esc(lbl)}</text>')

    lx, ly, lw, lh = 36, 122, 515, 342
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx+18}" y="{ly+26}" class="ptitle">Per-Domain KL Divergence vs BF16 (Lower is Better)</text>')
    max_kl = 0.75
    bx0, bw_max = lx + 95, 340
    for di, d in enumerate(doms):
        gy = ly + 46 + di * 48
        svg.append(f'<text x="{bx0-10}" y="{gy+24}" text-anchor="end" class="dom">{esc(d)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            kl = kl_blocks[tk][d]["kl"]
            w = max(3.0, (min(kl, max_kl) / max_kl) * bw_max)
            by = gy + ti * 10
            svg.append(f'<rect x="{bx0}" y="{by}" width="{w:.1f}" height="8" rx="2" fill="{col}"/>')
            svg.append(f'<text x="{bx0+w+5:.1f}" y="{by+7.5:.1f}" class="num">{kl:.4f}</text>')

    rx, ry, rw, rh = 569, 122, 515, 342
    svg.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx+18}" y="{ry+26}" class="ptitle">Ref Top-1 in Quant Top-5 Agreement (202,048 Vocab)</text>')
    rbx0, rbw_max = rx + 95, 340
    for di, d in enumerate(doms):
        gy = ry + 46 + di * 48
        svg.append(f'<text x="{rbx0-10}" y="{gy+24}" text-anchor="end" class="dom">{esc(d)}</text>')
        for ti, (tk, _, col) in enumerate(tiers):
            t5 = kl_blocks[tk][d]["top5"]
            w = max(3.0, ((max(t5, 90.0) - 90.0) / 10.0) * rbw_max)
            by = gy + ti * 10
            svg.append(f'<rect x="{rbx0}" y="{by}" width="{w:.1f}" height="8" rx="2" fill="{col}"/>')
            svg.append(f'<text x="{rbx0+w+5:.1f}" y="{by+7.5:.1f}" class="num">{t5:.2f}%</text>')

    svg.append(f'<text x="36" y="{H-14}" class="foot">ROQ v4: v4-Pro (14.20 GB) 0.0328 KL / 99.92% T5 | v4-Turbo (10.49 GB) MMLU=0.0377, Sci=0.0413, Tools=0.0476 (100% T5) | v4-Ultra (8.65 GB) beats 9.59 GB v3-Ultra on 4/5 domains</text>')
    svg.append(f'<text x="{W-36}" y="{H-14}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "muse_glimmer_30b_kl_and_ppl_vs_bf16.svg").write_text("\n".join(svg))


def make_muse_glimmer_frontier_chart(rows):
    W, H = 1120, 480
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .lbl { font: 700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .sub { font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #4b5563; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ v4 · MUSE-GLIMMER-1.5-30B SIZE, QUALITY &amp; SPEED FRONTIER (1× &amp; 2× AMD R9700)</text>',
        '<text x="36" y="62" class="title">6.89× Compression vs BF16 · Up to 79.8 tok/s B=1, 432.7 tok/s B=32 &amp; Live 1M Ctx (Smaller &amp; Faster than Ora)</text>',
    ]
    lx0, ly0, lw, lh = 36, 84, 510, 356
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Disk Footprint (GB) vs 5-Suite Raw Accuracy (%, 180 Tasks)</text>')
    px0, py0, pw, ph = lx0 + 58, ly0 + 48, lw - 84, 256
    for yv in [65, 75, 85, 95]:
        y = py0 + ph - ((yv - 65) / 30.0) * ph
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{yv}%</text>')
    for xv in [10, 20, 30, 40, 50, 60]:
        x = px0 + ((xv - 5) / 60.0) * pw
        svg.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" class="axis">{xv} GB</text>')

    bf_y = py0 + ph - ((rows[0]["mean"] - 65) / 30.0) * ph
    svg.append(f'<line x1="{px0}" y1="{bf_y:.1f}" x2="{px0+pw}" y2="{bf_y:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,4"/>')

    offsets = {"bf16": (-134, 14), "max": (12, 4), "v4_pro": (12, 10), "v4_turbo": (12, -16), "v4_ultra": (12, 4)}
    for r in rows:
        x = px0 + ((r["gb"] - 5) / 60.0) * pw
        y = py0 + ph - ((r["mean"] - 65) / 30.0) * ph
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{r["color"]}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy = offsets[r["key"]]
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" class="lbl">{esc(r["name"])} ({r["mean"]:.1f}%)</text>')
        svg.append(f'<text x="{x+dx:.1f}" y="{y+dy+13:.1f}" class="sub">{esc(r["sub"])}</text>')

    rx0, ry0, rw, rh = 566, 84, 518, 356
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Live Decode Throughput (tok/s) on AMD R9700</text>')
    bars = [
        ("Official BF16 (59.58 GB · TP=2 B=1)",      17.8, "#64748b"),
        ("ROQ-v4-Pro (14.20 GB · TP=2 B=1)",         60.8, "#0ea5e9"),
        ("Ora 3.1bpw GGUF (10.74 GB · RTX 4090)",    68.9, "#94a3b8"),
        ("ROQ-v4-Turbo (10.49 GB · TP=2 B=1)",       71.7, "#dc2626"),
        ("Ora 2.5bpw GGUF (8.88 GB · RTX 4090)",     77.6, "#94a3b8"),
        ("ROQ-v4-Ultra (8.65 GB · TP=2 B=1)",        79.8, "#8b5cf6"),
        ("ROQ-v4-Ultra (8.65 GB · TP=2 B=32)",      432.7, "#6d28d9"),
    ]
    bx0, bw_max = rx0 + 236, 226
    max_tps = 470.0
    for i, (lbl, tps, col) in enumerate(bars):
        y = ry0 + 54 + i * 40
        w = max(8.0, (tps / max_tps) * bw_max)
        svg.append(f'<text x="{bx0-10}" y="{y+16}" text-anchor="end" class="sub">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w:.1f}" height="20" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx0+w+6:.1f}" y="{y+16}" class="lbl">{tps:.1f}</text>')

    svg.append(f'<text x="36" y="{H-14}" class="foot">ROQ v4 vs BF16: 6.89× smaller · 4.48× faster decode · 56.6× faster prefill · Smaller &amp; faster than Ora</text>')
    svg.append(f'<text x="{W-36}" y="{H-14}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "muse_glimmer_30b_size_speed_quality.svg").write_text("\n".join(svg))


def load_deepseek_v41_eval_matrix():
    specs = [
        ("v4_turbo", "ROQ-v4-Turbo", "2.11 bpw · 250.14 GB (-51.0%)", 250.14, 2.11, "#dc2626"),
        ("v4_ultra", "ROQ-v4-Ultra", "1.55 bpw · 213.53 GB (-58.2%)", 213.53, 1.55, "#7c3aed"),
    ]
    suites5 = ["humaneval", "gsm8k", "mmlu_pro", "gpqa_diamond", "aime2025"]
    suites = suites5 + ["tools"]
    rows = []
    for key, name, sub, gb, bpw, color in specs:
        d = json.loads((BENCH / f"deepseek_v41_flash_{key}_eval.json").read_text())
        ms = d["suites"]
        scores = {}
        fin_scores = {}
        p5 = t5 = 0
        for s in suites:
            v = ms[s]
            p, n = v["passed"], v["total"]
            fp, fin = v["finished_passed"], v["finished"]
            scores[s] = (p, n, 100.0 * p / max(1, n))
            fin_scores[s] = (fp, fin, 100.0 * fp / max(1, fin))
            if s != "tools":
                p5 += p
                t5 += n
        rows.append({
            "key": key, "name": name, "sub": sub, "gb": gb, "bpw": bpw, "color": color,
            "scores": scores, "fin_scores": fin_scores,
            "mean": sum(scores[s][2] for s in suites5) / len(suites5),
            "mean6": sum(scores[s][2] for s in suites) / len(suites),
            "fin_mean": sum(fin_scores[s][2] for s in suites) / len(suites),
            "pooled5": 100.0 * p5 / max(1, t5),
        })
    return rows


def load_deepseek_v41_kl():
    txt = (BENCH / "deepseek_v41_flash_kl_vs_native.txt").read_text()
    blocks = {}
    cur_tier = None
    for line in txt.splitlines():
        m = re.match(r"=== Multi-Domain Held-Out Quality: deepseek-v4\.1-flash-(v4-\w+)\.roq", line)
        if m:
            cur_tier = m.group(1)
            blocks[cur_tier] = {}
            continue
        if cur_tier:
            m2 = re.match(
                r"^(Tools|Code|Math|Science|MMLU-Pro|MEAN \(ALL\))\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-]?[\d.]+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%",
                line.strip()
            )
            if m2:
                blocks[cur_tier][m2.group(1)] = {
                    "toks": int(m2.group(2)),
                    "ref_ppl": float(m2.group(3)),
                    "qnt_ppl": float(m2.group(4)),
                    "dppl": float(m2.group(5)),
                    "kl": float(m2.group(6)),
                    "top1": float(m2.group(7)),
                    "top5": float(m2.group(8)),
                }
    return blocks


def make_deepseek_v41_capability_chart(rows):
    W, H = 1120, 650
    suites = [
        ("humaneval",    "HumanEval (25)"),
        ("gsm8k",        "GSM8K (25)"),
        ("mmlu_pro",     "MMLU-Pro (25)"),
        ("gpqa_diamond", "GPQA-Diam (15)"),
        ("aime2025",     "AIME 2025 (10)"),
        ("mean",         "5-Suite Mean"),
        ("tools",        "DSML Tools (6)*"),
    ]
    turbo, ultra = rows[0], rows[1]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 24px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .kpi-lbl { font: 700 10px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; letter-spacing: 0.9px; }',
        '  .kpi-val { font: 700 23px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .kpi-val-red { font: 700 23px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #dc2626; }',
        '  .kpi-sub { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #6b7280; }',
        '  .axis { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .cat { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .val { font: 700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #1f2937; }',
        '  .leg { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #374151; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ v4 · AMD RDNA 4 (GFX1201) · 544B DEEPSEEK-V4.1-FLASH CAPABILITY BENCHMARK</text>',
        '<text x="36" y="64" class="title">DeepSeek-V4.1-Flash-1214 — ROQ v4-Turbo vs ROQ v4-Ultra (106 Matched Tasks)</text>',
        '<text x="36" y="86" class="subtitle">Official DeepSeek-V4.1 BPE + &lt;｜DSML｜ calls&gt; tool template via roq-serve on 2× AMD Radeon AI PRO R9700 · 1,048,576 ctx · 0/35.4M dead neurons</text>',
    ]
    kpis = [
        ("ROQ-v4-TURBO 5-SUITE RAW", f"{turbo['mean']:.1f}%", f"{turbo['pooled5']:.1f}% pooled (83/100) · 25/25 HE", True),
        ("SIZE VS 510.29 GB NATIVE", "-51.0% / -58.2%", "Turbo 250.14 GB · Ultra 213.53 GB", False),
        ("ULTRA 100% RESIDENT SPEED", "18.0 tok/s", f"Raw {ultra['mean']:.1f}% · 19 VRAM + 21 GTT + 0 staged", False),
        ("LIVE 1,048,500 (1M) CTX", "9.2 tok/s", "12.4 tok/s @ 262K · <0.9 GB/GPU CSA2 KV", False),
    ]
    cw = 250
    for i, (lbl, val, sub, red) in enumerate(kpis):
        x = 36 + i * (cw + 16)
        svg.append(f'<rect x="{x}" y="104" width="{cw}" height="82" class="card"/>')
        svg.append(f'<text x="{x+16}" y="126" class="kpi-lbl">{esc(lbl)}</text>')
        svg.append(f'<text x="{x+16}" y="156" class="{"kpi-val-red" if red else "kpi-val"}">{esc(val)}</text>')
        svg.append(f'<text x="{x+16}" y="176" class="kpi-sub">{esc(sub)}</text>')

    cx, cy, cwid, chgt = 36, 206, W - 72, 398
    svg.append(f'<rect x="{cx}" y="{cy}" width="{cwid}" height="{chgt}" class="card"/>')

    leg_items = [
        (f"ROQ-v4-Turbo Raw (250.14 GB · 2.11 bpw · 5-Suite {turbo['mean']:.1f}%)", "#dc2626"),
        (f"ROQ-v4-Ultra Raw (213.53 GB · 1.55 bpw · 5-Suite {ultra['mean']:.1f}%)", "#7c3aed"),
    ]
    lx = cx + 24
    ly = cy + 28
    for lbl, col in leg_items:
        svg.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx+15}" y="{ly}" class="leg">{esc(lbl)}</text>')
        lx += 480

    px0, py0, pw, ph = cx + 56, cy + 56, cwid - 84, 286
    for pct in [0, 20, 40, 60, 80, 100]:
        y = py0 + ph - (pct / 100.0) * ph
        stroke = "#d1d5db" if pct > 0 else "#9ca3af"
        dash = ' stroke-dasharray="3,3"' if pct > 0 else ""
        svg.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    grp_w = pw / len(suites)
    bar_w = 34
    gap = 10
    total_bw = 2 * bar_w + gap
    for gi, (sk, slbl) in enumerate(suites):
        gx = px0 + gi * grp_w + (grp_w - total_bw) / 2.0
        if sk == "mean":
            svg.append(f'<rect x="{px0 + gi * grp_w + 4:.1f}" y="{py0}" width="{grp_w - 8:.1f}" height="{ph}" fill="#fef2f2" opacity="0.65"/>')
        if sk == "tools":
            dx_sep = px0 + gi * grp_w
            svg.append(f'<line x1="{dx_sep:.1f}" y1="{py0}" x2="{dx_sep:.1f}" y2="{py0+ph}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4,4"/>')
        vals = [
            (turbo["mean"] if sk == "mean" else turbo["scores"][sk][2], "#dc2626"),
            (ultra["mean"] if sk == "mean" else ultra["scores"][sk][2], "#7c3aed"),
        ]
        for bi, (val, col) in enumerate(vals):
            bh = (val / 100.0) * ph
            bx = gx + bi * (bar_w + gap)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.0f}%</text>')
        tx = px0 + gi * grp_w + grp_w / 2.0
        svg.append(f'<text x="{tx:.1f}" y="{py0 + ph + 24}" text-anchor="middle" class="cat">{esc(slbl)}</text>')

    svg.append(f'<text x="36" y="{H-16}" class="foot">Raw accuracy (2048-token cap, truncations = wrong) · *DSML Tools (6) smoke test excluded from 5-suite mean · Zero NaNs</text>')
    svg.append(f'<text x="{W-36}" y="{H-16}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "deepseek_v41_flash_capability_comparison.svg").write_text("\n".join(svg))


def make_deepseek_v41_kl_ppl_chart(kl_blocks):
    W, H = 1120, 520
    doms = ["Code", "Science", "Tools", "Math", "MMLU-Pro", "MEAN (ALL)"]
    turbo = kl_blocks["v4-turbo"]
    ultra = kl_blocks["v4-ultra"]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .subtitle { font: 400 12.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .dom { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1f2937; }',
        '  .num { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .sub { font: 500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">EXACT FULL-VOCABULARY (151,552) DISTRIBUTION FIDELITY VS OFFICIAL NATIVE (510.29 GB)</text>',
        '<text x="36" y="62" class="title">DeepSeek-V4.1-Flash-1214 — 5-Domain KL Divergence, Top-5 Agreement &amp; %ΔPPL</text>',
        '<text x="36" y="83" class="subtitle">ROQ-v4-Turbo (250.14 GB, -51.0%) cuts KL 2.19× &amp; ΔPPL 5.8× vs ROQ-v4-Ultra (213.53 GB, -58.2%) via FT20/FT25 + L2 row-scale refit</text>',
    ]

    # Left panel: KL divergence (lower is better)
    lx0, ly0, lw, lh = 36, 102, 514, 376
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Per-Domain KL Divergence vs Native (Lower is Better)</text>')
    svg.append(f'<rect x="{lx0+18}" y="{ly0+40}" width="10" height="10" rx="2" fill="#dc2626"/>')
    svg.append(f'<text x="{lx0+33}" y="{ly0+49}" class="sub">ROQ-v4-Turbo (Mean 0.4445 · Top-5 94.60%)</text>')
    svg.append(f'<rect x="{lx0+296}" y="{ly0+40}" width="10" height="10" rx="2" fill="#7c3aed"/>')
    svg.append(f'<text x="{lx0+311}" y="{ly0+49}" class="sub">ROQ-v4-Ultra (Mean 0.9722)</text>')

    bx0, bw_max = lx0 + 106, 260
    max_kl = 1.70
    for i, d in enumerate(doms):
        y = ly0 + 70 + i * 48
        if d == "MEAN (ALL)":
            svg.append(f'<rect x="{lx0+10}" y="{y-4}" width="{lw-20}" height="44" rx="6" fill="#fef2f2"/>')
        svg.append(f'<text x="{bx0-10}" y="{y+21}" text-anchor="end" class="dom">{esc(d)}</text>')
        tkl, ukl = turbo[d]["kl"], ultra[d]["kl"]
        tw = max(4.0, (tkl / max_kl) * bw_max)
        uw = max(4.0, (ukl / max_kl) * bw_max)
        svg.append(f'<rect x="{bx0}" y="{y+3}" width="{tw:.1f}" height="13" rx="3" fill="#dc2626"/>')
        svg.append(f'<text x="{bx0+tw+6:.1f}" y="{y+14}" class="num">{tkl:.4f} ({turbo[d]["top5"]:.1f}% T5)</text>')
        svg.append(f'<rect x="{bx0}" y="{y+20}" width="{uw:.1f}" height="13" rx="3" fill="#7c3aed"/>')
        svg.append(f'<text x="{bx0+uw+6:.1f}" y="{y+31}" class="sub">{ukl:.4f} ({ultra[d]["top5"]:.1f}% T5)</text>')

    # Right panel: Top-1 & Top-5 Agreement + %ΔPPL for ROQ-v4-Turbo
    rx0, ry0, rw, rh = 568, 102, 516, 376
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">ROQ-v4-Turbo Top-1 &amp; Top-5 Agreement vs Native</text>')
    svg.append(f'<rect x="{rx0+18}" y="{ry0+40}" width="10" height="10" rx="2" fill="#0d9488"/>')
    svg.append(f'<text x="{rx0+33}" y="{ry0+49}" class="sub">Top-5 Token Match (%)</text>')
    svg.append(f'<rect x="{rx0+196}" y="{ry0+40}" width="10" height="10" rx="2" fill="#ea580c"/>')
    svg.append(f'<text x="{rx0+211}" y="{ry0+49}" class="sub">Top-1 Token Match (%) + %ΔPPL</text>')

    rbx0, rbw_max = rx0 + 106, 260
    for i, d in enumerate(doms):
        y = ry0 + 70 + i * 48
        if d == "MEAN (ALL)":
            svg.append(f'<rect x="{rx0+10}" y="{y-4}" width="{rw-20}" height="44" rx="6" fill="#f0fdfa"/>')
        svg.append(f'<text x="{rbx0-10}" y="{y+21}" text-anchor="end" class="dom">{esc(d)}</text>')
        t5, t1, dp = turbo[d]["top5"], turbo[d]["top1"], turbo[d]["dppl"]
        w5 = (t5 / 100.0) * rbw_max
        w1 = (t1 / 100.0) * rbw_max
        svg.append(f'<rect x="{rbx0}" y="{y+3}" width="{w5:.1f}" height="13" rx="3" fill="#0d9488"/>')
        svg.append(f'<text x="{rbx0+w5+6:.1f}" y="{y+14}" class="num">{t5:.2f}%</text>')
        svg.append(f'<rect x="{rbx0}" y="{y+20}" width="{w1:.1f}" height="13" rx="3" fill="#ea580c"/>')
        svg.append(f'<text x="{rbx0+w1+6:.1f}" y="{y+31}" class="sub">{t1:.2f}% ({dp:+.1f}% ΔPPL)</text>')

    svg.append(f'<text x="36" y="{H-14}" class="foot">Reference: deepseek-ai/DeepSeek-V4.1-Flash-1214 (510.29 GB native FP8/FP4) · 315 held-out tokens · Deterministic ref PPL</text>')
    svg.append(f'<text x="{W-36}" y="{H-14}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "deepseek_v41_flash_kl_and_ppl_vs_native.svg").write_text("\n".join(svg))


def make_deepseek_v41_frontier_chart(rows):
    W, H = 1120, 480
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        '  .bg { fill: #faf8f5; }',
        '  .card { fill: #ffffff; stroke: #e5e1d8; stroke-width: 1.2; rx: 12; }',
        '  .eyebrow { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b91c1c; letter-spacing: 1.4px; }',
        '  .title { font: 700 22px Georgia, "Times New Roman", serif; fill: #111827; }',
        '  .ptitle { font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #111827; }',
        '  .lbl { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #111827; }',
        '  .sub { font: 500 10.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #4b5563; }',
        '  .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" class="bg"/>',
        '<text x="36" y="34" class="eyebrow">ROQ v4 · 544B SPARSE MOE + ENGRAM ON 2× AMD RADEON AI PRO R9700 (64 GB VRAM + GTT)</text>',
        '<text x="36" y="62" class="title">DeepSeek-V4.1-Flash-1214 — Storage Footprint &amp; Live 1,048,576-Token (1M) Throughput</text>',
    ]

    # Left panel: Disk & Memory Footprint Comparison
    lx0, ly0, lw, lh = 36, 84, 514, 356
    svg.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" class="card"/>')
    svg.append(f'<text x="{lx0+18}" y="{ly0+28}" class="ptitle">Checkpoint Disk Size (GB) — Smaller is Better</text>')
    sz_bars = [
        ("Official Native FP8/FP4 (4.25 bpw)", 510.29, "475.25 GiB · Baseline", "#64748b"),
        ("ROQ-v4-Turbo (2.11 bpw active)",     250.14, "232.96 GiB · -51.0% (2.04×)", "#dc2626"),
        ("ROQ-v4-Ultra (1.55 bpw active)",     213.53, "198.86 GiB · -58.2% (2.39×)", "#7c3aed"),
    ]
    bx0, bw_max = lx0 + 20, 440
    for i, (lbl, gb, sub, col) in enumerate(sz_bars):
        y = ly0 + 58 + i * 94
        w = max(12.0, (gb / 540.0) * bw_max)
        svg.append(f'<text x="{bx0}" y="{y}" class="lbl">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{y+10}" width="{w:.1f}" height="28" rx="5" fill="{col}"/>')
        svg.append(f'<text x="{bx0+10}" y="{y+29}" style="font:700 12px ui-monospace,monospace;fill:#ffffff">{gb:.2f} GB</text>')
        svg.append(f'<text x="{bx0}" y="{y+55}" class="sub">{esc(sub)}</text>')

    # Right panel: Live Throughput across Short -> 262K -> 1M Context
    rx0, ry0, rw, rh = 568, 84, 516, 356
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" class="card"/>')
    svg.append(f'<text x="{rx0+18}" y="{ry0+28}" class="ptitle">Live Throughput on 2× AMD R9700 (tok/s, Higher is Better)</text>')
    t_bars = [
        ("v4-Ultra Prefill (short, 0 staged)",     43.5, "#6d28d9"),
        ("v4-Turbo Prefill (short, 10 staged)",    21.4, "#b91c1c"),
        ("v4-Ultra Decode B=1 (short ctx)",        18.0, "#7c3aed"),
        ("v4-Ultra Decode B=4 (GSM8K agg)",        14.0, "#8b5cf6"),
        ("v4-Ultra Decode @ 262,144 ctx",          12.4, "#0d9488"),
        ("v4-Ultra Decode @ 1,048,500 (1M) ctx",    9.2, "#059669"),
        ("v4-Turbo Decode B=2 (GSM8K agg)",         8.1, "#dc2626"),
        ("v4-Turbo Decode B=1 (short ctx)",         6.6, "#ef4444"),
    ]
    tbx0, tbw_max = rx0 + 236, 214
    max_t = 48.0
    for i, (lbl, tps, col) in enumerate(t_bars):
        y = ry0 + 50 + i * 36
        w = max(8.0, (tps / max_t) * tbw_max)
        svg.append(f'<text x="{tbx0-10}" y="{y+15}" text-anchor="end" class="sub">{esc(lbl)}</text>')
        svg.append(f'<rect x="{tbx0}" y="{y+2}" width="{w:.1f}" height="19" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{tbx0+w+6:.1f}" y="{y+15}" class="lbl">{tps:.1f}</text>')

    svg.append(f'<text x="36" y="{H-14}" class="foot">CSA2 dynamic KV growth: 9.1 ms (→512K) &amp; 28.2 ms (→1M) · Total VRAM constant at 54.14 GB (&lt;0.9 GB/GPU KV at 1M ctx)</text>')
    svg.append(f'<text x="{W-36}" y="{H-14}" text-anchor="end" class="foot">github.com/willmav5000/ROQ</text>')
    svg.append('</svg>')
    (CHARTS / "deepseek_v41_flash_size_speed_1m_ctx.svg").write_text("\n".join(svg))


def main():
    rows = load_eval_matrix()
    kl_blocks = load_multidomain_kl()
    make_capability_chart(rows)
    make_kl_ppl_chart(kl_blocks)
    make_frontier_chart(rows)
    count = 3

    if (BENCH / "mistral5_native_eval.json").exists():
        m5_rows = load_mistral5_eval_matrix()
        m5_kl = load_mistral5_multidomain_kl()
        make_mistral5_capability_chart(m5_rows)
        make_mistral5_kl_ppl_chart(m5_kl)
        make_mistral5_frontier_chart(m5_rows)
        count += 3

    if (BENCH / "mistral5_flash_422b_native_eval.json").exists():
        f_rows = load_flash422b_eval_matrix()
        f_kl = load_flash422b_kl()
        make_flash422b_capability_chart(f_rows)
        make_flash422b_kl_ppl_chart(f_kl)
        make_flash422b_frontier_chart(f_rows)
        count += 3

    if (BENCH / "inkling2_native_eval.json").exists():
        i2_rows = load_inkling2_eval_matrix()
        i2_kl = load_inkling2_multidomain_kl()
        make_inkling2_capability_chart(i2_rows)
        make_inkling2_kl_ppl_chart(i2_kl)
        make_inkling2_frontier_chart(i2_rows)
        count += 3

    if (BENCH / "muse_glimmer_30b_bf16_eval.json").exists():
        mg_rows = load_muse_glimmer_eval_matrix()
        mg_kl = load_muse_glimmer_kl()
        make_muse_glimmer_capability_chart(mg_rows)
        make_muse_glimmer_kl_ppl_chart(mg_kl)
        make_muse_glimmer_frontier_chart(mg_rows)
        count += 3

    if (BENCH / "deepseek_v41_flash_v4_turbo_eval.json").exists() and (BENCH / "deepseek_v41_flash_v4_ultra_eval.json").exists():
        ds_rows = load_deepseek_v41_eval_matrix()
        ds_kl = load_deepseek_v41_kl()
        make_deepseek_v41_capability_chart(ds_rows)
        make_deepseek_v41_kl_ppl_chart(ds_kl)
        make_deepseek_v41_frontier_chart(ds_rows)
        count += 3

    print(f"Generated {count} SVG benchmark charts in", CHARTS)


if __name__ == "__main__":
    main()
