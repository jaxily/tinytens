"""Render the TinyTens dashboard charts in assets/ from measured results."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BG, FG, MUTED, GRID = "#0B0E14", "#E2E8F0", "#94A3B8", "#1E293B"
CYAN, AMBER, SLATE, VIOLET, TEAL = "#22D3EE", "#F97316", "#475569", "#A78BFA", "#0E7490"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")

D = json.loads(r'''{"quality":[{"round":"R1","name":"mixed","ppl":118.68,"top1":40,"bpw":2.853},{"round":"R1","name":"mse","ppl":63.86,"top1":46,"bpw":2.853},{"round":"R2","name":"gptq","ppl":45.1,"top1":50.4,"bpw":2.853},{"round":"R2","name":"prot12","ppl":30.94,"top1":59.4,"bpw":3.048},{"round":"R3","name":"r3_fold","ppl":23.84,"top1":65,"bpw":3.245},{"round":"R4","name":"r4_awq","ppl":22.84,"top1":65.8,"bpw":3.3},{"round":"R4","name":"r4_mix","ppl":19.24,"top1":68,"bpw":3.3},{"round":"R4","name":"r4_down","ppl":18.14,"top1":68.3,"bpw":3.3},{"round":"R5","name":"r5_seq","ppl":17.67,"top1":73.2,"bpw":3.3},{"round":"R5","name":"r5_obs","ppl":17.31,"top1":71.5,"bpw":3.3},{"round":"R5","name":"r5_cal","ppl":17.53,"top1":70.9,"bpw":3.3}],"bf16":{"round":"ref","name":"BF16","ppl":9.37,"top1":100,"bpw":16},"bfp4":{"round":"ref","name":"BFP4","ppl":10.28,"top1":87.6,"bpw":4.5},"micro":[{"name":"ttnn BFP8","ms":0.1653,"gbps":377.5},{"name":"ttnn BFP4","ms":0.1188,"gbps":278.1},{"name":"CT BFP8","ms":0.1246,"gbps":500.7},{"name":"CT BFP4","ms":0.0705,"gbps":468.6},{"name":"r3_fold","ms":0.0611,"gbps":331.7},{"name":"r4_down fp32","ms":0.0592,"gbps":366.7}],"stack8":[{"name":"r4_down","ms":6.991556998400483,"tok_s":143.02965708908306,"gbps":414.670117208981,"bytes":2929270784},{"name":"ttnn_bfp8","ms":27.100789000542136,"tok_s":36.89929470245296,"gbps":273.67617200560585,"bytes":7416840192},{"name":"ttnn_bfp4","ms":23.99554099974921,"tok_s":41.67440942508658,"gbps":163.66287653364617,"bytes":3927179264}],"stack70":{"ms":66.07665500268922,"tok_s":15.133937999120892,"gbps":427.3814637688708,"total":33910295552,"body":28239937536,"meta":286916608,"head":2232680448,"kv2":356515840,"kv4":713031680,"bpw":3.300453814338235},"e2e":{"runs":[{"name":"r5_cal independent","tok_s":93.34,"ms":10.713,"fused":true,"best":true},{"name":"r5_cal fused, ring","tok_s":87.94,"ms":11.371,"fused":true,"best":false},{"name":"r4_down fused","tok_s":86.87,"ms":11.512,"fused":true},{"name":"bfp4 fused","tok_s":77,"ms":12.986,"fused":true},{"name":"r4_down unfused","tok_s":70.2,"ms":14.25,"fused":false},{"name":"bfp4 unfused","tok_s":65.1,"ms":15.37,"fused":false}],"total":10.713,"breakdown":[{"name":"gate + up matmul","ms":2.901,"mm":true},{"name":"RoPE, KV, attention + o_proj","ms":1.772,"mm":false},{"name":"down_proj matmul","ms":1.592,"mm":true},{"name":"Final norm + lm_head","ms":1.172,"mm":false},{"name":"q/k/v matmul","ms":1.049,"mm":true},{"name":"Residual add + RMSNorm","ms":0.445,"mm":false},{"name":"SiLU x up","ms":0.208,"mm":false},{"name":"Host I/O","ms":0.155,"mm":false}]},"held":[{"name":"BF16","ppl":21.68,"kl":0},{"name":"BFP4","ppl":23.08,"kl":0.098},{"name":"r4_down","ppl":41.05,"kl":0.704},{"name":"r5_cal","ppl":38,"kl":0.613},{"name":"r5_obs","ppl":39.16,"kl":0.659},{"name":"r5_seq","ppl":39.58,"kl":0.649}],"e2e70":{"tok_s":12.676984365312267,"ms":78.88311377398843,"dram":29764116992,"body":28514009088,"head":1145118720,"kv":104988672,"total":33910295552},"real70":{"tok_s":12.7307251918542,"ms":78.5501206671128,"dram":29760440832,"body":28510332928,"weights":28236054528,"head":1145118720,"kv":104988672,"total":33910295552,"ppl":12.130802464647527,"held":21.523220076771736,"suite":1.8405234704136808,"layers":[[3.3671,0.001],[3.3654,0.0225],[3.3637,0.0413],[3.362,0.0063],[3.3603,0.0525],[3.3586,0.0438],[3.3569,0.0607],[3.3552,0.0405],[3.3535,0.0653],[3.3518,0.062],[3.3501,0.07],[3.3484,0.0689],[3.3467,0.0593],[3.345,0.0695],[3.3433,0.0699],[3.3416,0.074],[3.3399,0.0879],[3.3382,0.085],[3.3365,0.0672],[3.3348,0.0824],[3.3331,0.0913],[3.3314,0.1068],[3.3297,0.1074],[3.328,0.0998],[3.3263,0.1017],[3.3246,0.1178],[3.3229,0.1179],[3.3212,0.1198],[3.3195,0.1199],[3.3178,0.1158],[3.3161,0.1049],[3.3144,0.1162],[3.3127,0.1187],[3.311,0.1156],[3.3093,0.0982],[3.3076,0.1061],[3.3059,0.1081],[3.3042,0.0993],[3.3025,0.1064],[3.3009,0.1028],[3.2991,0.1135],[3.2975,0.1129],[3.2958,0.1179],[3.2941,0.1136],[3.2924,0.126],[3.2907,0.1259],[3.289,0.1399],[3.2873,0.1348],[3.2856,0.1357],[3.2839,0.1406],[3.2822,0.1441],[3.2805,0.1339],[3.2788,0.1174],[3.2771,0.1492],[3.2754,0.1457],[3.2737,0.1455],[3.272,0.1536],[3.2703,0.1563],[3.2686,0.1655],[3.2669,0.1668],[3.2652,0.1489],[3.2635,0.1553],[3.2618,0.1646],[3.2601,0.1763],[3.2584,0.1526],[3.2567,0.15],[3.255,0.1654],[3.2533,0.1737],[3.2516,0.1545],[3.2499,0.1434],[3.2482,0.1181],[3.2465,0.1454],[3.2448,0.1164],[3.2431,0.1216],[3.2414,0.1204],[3.2397,0.1027],[3.238,0.0927],[3.2363,0.0962],[3.2346,0.0486],[3.2329,0.0268]]},"fast70":{"tok_s":14.755531736223006,"ms":67.77119373781181,"median":64.93732000672026,"trace":64.32680100260768,"dram":29758736896},"bw70":[{"name":"qkv","before":463.6,"after":442.8,"full":487.8},{"name":"o","before":458.6,"after":461,"full":483.3},{"name":"gate + up","before":401.1,"after":494.7,"full":500.2},{"name":"down","before":411.5,"after":488.6,"full":495.4},{"name":"lm_head","before":502.7,"after":502.3,"full":481.4}]}''')

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
    "axes.edgecolor": GRID, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlepad": 14, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


def hgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def vgrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def speed():
    e2e = D["e2e"]
    fig = plt.figure(figsize=(15, 16))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1], height_ratios=[1.05, 1, 0.75, 1.1], hspace=0.62, wspace=0.42,
                          left=0.14, right=0.97, top=0.91, bottom=0.06)
    fig.suptitle("Blackhole P150a card 0: decode and compressed matmul speed", x=0.03, y=0.975, ha="left", fontsize=18, weight="bold")
    fig.text(0.03, 0.952, "Top: full end-to-end Llama-3.1-8B decode with real weights. Below: single-token (M = 1) weight matmuls and end-to-end real-weight 70B decode.", color=MUTED, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    rows = sorted(e2e["runs"], key=lambda r: r["tok_s"])
    yy = list(range(len(rows)))
    ax.barh(yy, [r["tok_s"] for r in rows], color=[AMBER if r.get("best") else (CYAN if r["fused"] else SLATE) for r in rows], height=0.62)
    ax.set_yticks(yy, [r["name"] for r in rows])
    for yi, r in zip(yy, rows):
        ax.text(r["tok_s"] + 1.5, yi, f"{r['tok_s']:.1f} tok/s  ({r['ms']:.2f} ms)", va="center", fontsize=10.5, weight="bold" if r.get("best") else "normal")
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Measured end-to-end decode tok/s")
    ax.set_title("End-to-end Llama-3.1-8B decode", loc="left")
    hgrid(ax)
    ax.tick_params(axis="y", length=0)

    ax = fig.add_subplot(gs[0, 1])
    parts = e2e["breakdown"]
    yb = list(range(len(parts)))[::-1]
    ax.barh(yb, [p["ms"] for p in parts], color=[TEAL if p.get("mm") else CYAN for p in parts], height=0.62)
    ax.set_yticks(yb, [p["name"] for p in parts], fontsize=10)
    for yi, p in zip(yb, parts):
        ax.text(p["ms"] + 0.08, yi, f"{p['ms']:.2f} ms", va="center", fontsize=10)
    ax.set_xlim(0, max(p["ms"] for p in parts) * 1.3)
    ax.set_xlabel(f"ms per token (r5_cal independent, {e2e['total']:.2f} ms mean)")
    ax.set_title("Fused decode latency breakdown", loc="left")
    hgrid(ax)
    ax.tick_params(axis="y", length=0)

    ax = fig.add_subplot(gs[1:3, 0])
    m = D["micro"]
    base = m[0]["ms"]
    y = list(range(len(m)))[::-1]
    cols = [SLATE, SLATE, TEAL, TEAL, CYAN, AMBER]
    ax.barh(y, [r["ms"] for r in m], color=cols, height=0.62)
    ax.set_yticks(y, [r["name"] for r in m])
    for yi, r in zip(y, m):
        ax.text(r["ms"] + 0.004, yi, f"{r['ms']:.4f} ms   {base / r['ms']:.2f}x   {r['gbps']:.0f} GB/s", va="center", fontsize=10)
    ax.set_xlim(0, 0.31)
    ax.set_xlabel("Latency per matmul (ms, lower is better)")
    ax.set_title("Llama-3.1-8B layer 16 gate_proj (4096 x 14336)", loc="left")
    hgrid(ax)
    ax.tick_params(axis="y", length=0)

    ax = fig.add_subplot(gs[1, 1])
    names = {"ttnn_bfp8": "ttnn BFP8", "ttnn_bfp4": "ttnn BFP4", "r4_down": "TinyTens r4_down"}
    s = sorted(D["stack8"], key=lambda r: r["tok_s"])
    b8 = next(r["ms"] for r in s if r["name"] == "ttnn_bfp8")
    yy = range(len(s))
    ax.barh(yy, [r["tok_s"] for r in s], color=[AMBER if r["name"] == "r4_down" else SLATE for r in s], height=0.6)
    ax.set_yticks(list(yy), [names[r["name"]] for r in s])
    for yi, r in zip(yy, s):
        ax.text(r["tok_s"] + 3, yi, f"{r['tok_s']:.1f} tok/s  ({r['ms']:.1f} ms, {b8 / r['ms']:.2f}x)", va="center", fontsize=10)
    ax.set_xlim(0, 290)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel("Projected decode tok/s")
    ax.set_title("32-layer Llama-3.1-8B weight stack", loc="left")
    hgrid(ax)
    ax.tick_params(axis="y", length=0)

    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    o70, e70 = D["real70"], D["fast70"]
    ax.set_title("Real-weight 80-layer Llama-3.3-70B decode", loc="left")
    items = [(f"{e70['tok_s']:.1f}", "end-to-end tok/s", AMBER), (f"{e70['ms']:.1f} ms", "per token", CYAN),
             (f"{e70['dram'] / 2 ** 30:.2f}", "GiB DRAM used", CYAN)]
    for i, (v, l, c) in enumerate(items):
        x = 0.0 + i * 0.35
        ax.text(x, 0.62, v, fontsize=22, weight="bold", color=c, transform=ax.transAxes)
        ax.text(x, 0.42, l, fontsize=10.5, color=FG, transform=ax.transAxes)
    ax.text(0, 0.08, f"Real Llama-3.3-70B-Instruct weights, r5_cal 3.30 bpw, 4 x 64 tokens.\nMedian {e70['median']:.1f} ms/token, on-card trace {e70['trace']:.1f} ms.\nEarlier ring-handoff kernel: {o70['tok_s']:.1f} tok/s ({o70['ms']:.1f} ms).",
            fontsize=10, color=MUTED, transform=ax.transAxes, va="center", linespacing=1.5)
    ax = fig.add_subplot(gs[3, :])
    bws = D["bw70"]
    xs = list(range(len(bws)))
    w = 0.26
    for off, key, col, lab in ((-w, "before", SLATE, "Ring handoff (2 layers)"), (0, "after", TEAL, "Independent (2 layers)"),
                               (w, "full", AMBER, "Independent (full 80-layer model)")):
        ax.bar([x + off for x in xs], [b[key] for b in bws], width=w, color=col, label=lab)
        for x, b in zip(xs, bws):
            ax.text(x + off, b[key] - 40, f"{b[key]:.0f}", ha="center", fontsize=9.5, color=BG if col == AMBER else FG, weight="bold")
    ax.axhline(512, color=MUTED, ls="--", lw=1)
    ax.set_xticks(xs, [b["name"] for b in bws])
    ax.set_ylim(0, 640)
    ax.set_ylabel("Effective DRAM GB/s")
    ax.set_title("Llama-3.3-70B matmul bandwidth per projection group (dashed: 512 GB/s)", loc="left")
    ax.legend(loc="upper left", ncol=3, fontsize=10)
    vgrid(ax)
    fig.text(0.03, 0.015, "ttnn = default ttnn.matmul. CT = DRAMStreamingMatmulCompressed. r4_down fp32 = multi-layer stack kernel with fp32 accumulation.",
             color=MUTED, fontsize=9.5)
    save(fig, "chart-speed.png")


def quality():
    fig = plt.figure(figsize=(16, 15.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1, 1], wspace=0.16, hspace=0.62, left=0.07, right=0.94, top=0.9, bottom=0.065)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    fig.suptitle("Llama-3.1-8B quality progression and real Llama-3.3-70B quality", x=0.03, y=0.975, ha="left", fontsize=18, weight="bold")
    fig.text(0.03, 0.945, "Top two rows: all 32 Llama-3.1-8B decoder layers. Round 4 and Round 5 recipes are scored with BFP8 embeddings and lm_head.", color=MUTED, fontsize=11)
    q = D["quality"]
    x = list(range(len(q)))
    labels = [f"{r['name']} ({r['round']}, {r['bpw']:.2f})" for r in q]
    rc = {"R4": CYAN, "R5": VIOLET}
    cols = [AMBER if r["name"] == "r5_cal" else rc.get(r["round"], TEAL) for r in q]

    a1.bar(x, [r["ppl"] for r in q], color=cols, width=0.66)
    for xi, r in zip(x, q):
        a1.text(xi, r["ppl"] * 1.06, f"{r['ppl']:.1f}", ha="center", va="bottom", fontsize=9, weight="bold")
    a1.set_yscale("log")
    a1.set_ylim(5, 200)
    a1.set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
    a1.minorticks_off()
    a1.axhline(D["bf16"]["ppl"], color=FG, ls="--", lw=1.3, label=f"BF16  {D['bf16']['ppl']:.2f}")
    a1.axhline(D["bfp4"]["ppl"], color=MUTED, ls=":", lw=1.8, label=f"BFP4  {D['bfp4']['ppl']:.2f}")
    a1.set_title("WikiText perplexity (log scale, lower is better)", loc="left")
    a1.legend(loc="upper right")

    a2.bar(x, [r["top1"] for r in q], color=cols, width=0.66)
    for xi, r in zip(x, q):
        a2.text(xi, r["top1"] + 1.5, f"{r['top1']:.1f}", ha="center", va="bottom", fontsize=9, weight="bold")
    a2.set_ylim(0, 125)
    a2.set_yticks([0, 20, 40, 60, 80, 100], ["0%", "20%", "40%", "60%", "80%", "100%"])
    a2.axhline(100, color=FG, ls="--", lw=1.3, label="BF16  100%")
    a2.axhline(D["bfp4"]["top1"], color=MUTED, ls=":", lw=1.8, label=f"BFP4  {D['bfp4']['top1']:.1f}%")
    a2.set_title("Top-1 token agreement with BF16 (higher is better)", loc="left")
    a2.legend(loc="upper left", ncol=2)

    for a in (a1, a2):
        a.set_xticks(x, labels, fontsize=8.5, rotation=50, ha="right", rotation_mode="anchor")
        a.tick_params(axis="x", length=0)
        vgrid(a)

    hd = D["held"]
    hc = [AMBER if r["name"] == "r5_cal" else (VIOLET if r["name"].startswith("r5") else (CYAN if r["name"] == "r4_down" else SLATE)) for r in hd]
    for col, key, title, fmt in ((0, "ppl", "Held-out WikiText-2 validation perplexity (lower is better)", "{:.2f}"),
                                 (1, "kl", "Held-out KL divergence vs BF16 (lower is better)", "{:.3f}")):
        a = fig.add_subplot(gs[1, col])
        xs = list(range(len(hd)))
        vals = [r[key] for r in hd]
        a.bar(xs, vals, color=hc, width=0.6)
        top = max(vals)
        for xi, v in zip(xs, vals):
            a.text(xi, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=10, weight="bold")
        a.set_ylim(0, top * 1.18)
        a.set_xticks(xs, [r["name"] for r in hd])
        a.tick_params(axis="x", length=0)
        a.set_title(title, loc="left")
        vgrid(a)
    r70 = D["real70"]
    a = fig.add_subplot(gs[2, 0])
    held = {r["name"]: r["ppl"] for r in hd}
    q8 = {r["name"]: r["ppl"] for r in q}
    bars = [("8B BF16", D["bf16"]["ppl"], held["BF16"], SLATE), ("8B BFP4", D["bfp4"]["ppl"], held["BFP4"], SLATE),
            ("8B r5_cal", q8["r5_cal"], held["r5_cal"], VIOLET), ("70B r5_cal\n(real, on card)", r70["ppl"], r70["held"], AMBER)]
    for i, (_, w, h_, c) in enumerate(bars):
        a.bar(i - 0.19, w, width=0.36, color=c)
        a.bar(i + 0.19, h_, width=0.36, color=c, alpha=0.55, hatch="//", edgecolor=BG)
        a.text(i - 0.19, w + 0.6, f"{w:.2f}", ha="center", fontsize=9.5, weight="bold")
        a.text(i + 0.19, h_ + 0.6, f"{h_:.2f}", ha="center", fontsize=9.5, weight="bold")
    a.set_xticks(range(len(bars)), [b[0] for b in bars])
    a.set_ylim(0, 46)
    a.legend(handles=[Patch(color=MUTED, label="WikiText test (512 tokens)"), Patch(facecolor=MUTED, alpha=0.55, hatch="//", label="Held-out (2,048 tokens)")], loc="upper left")
    a.set_title("Perplexity: real 70B r5_cal vs 8B (lower is better)", loc="left")
    a.tick_params(axis="x", length=0)
    vgrid(a)

    a = fig.add_subplot(gs[2, 1])
    L = r70["layers"]
    xs = list(range(len(L)))
    a.plot(xs, [l[1] * 100 for l in L], color=CYAN, lw=1.6)
    a.set_xlabel("Decoder layer")
    a.set_ylabel("Layer output error, relative MSE (%)", color=CYAN)
    a.set_ylim(0, max(l[1] for l in L) * 125)
    b = a.twinx()
    b.plot(xs, [l[0] for l in L], color=AMBER, lw=1.6, ls="--")
    b.set_ylabel("Bits per weight", color=AMBER)
    b.spines["right"].set_visible(True)
    a.set_title("Real 70B pack: per-layer error and bit budget", loc="left")
    vgrid(a)
    fig.text(0.03, 0.015, "Top labels show round and projected Llama-3.3-70B body bits per weight. Compressed models use a BFP8 head. Amber marks r5_cal (8B rows) and the real 70B run (bottom). No BF16 70B baseline was measured.",
             color=MUTED, fontsize=9.5)
    save(fig, "chart-quality.png")


def memory():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 10.6), gridspec_kw=dict(hspace=0.62, left=0.17, right=0.97, top=0.86, bottom=0.08, height_ratios=[1.3, 1]))
    fig.suptitle("Memory fit: one 32 GB P150a and a 128 GB QuietBox 2", x=0.03, y=0.96, ha="left", fontsize=18, weight="bold")
    fig.text(0.03, 0.915, "P150a bars are measured card 0 allocations. The fused decoder keeps embeddings on the host and uses a 256-token KV cache. QuietBox 2 bars are projections.", color=MUTED, fontsize=10.5)
    s = D["stack70"]
    G = 2 ** 30
    rows = [("70B + 2k KV", s["kv2"]), ("70B + 4k KV", s["kv4"])]
    for i, (lab, kv) in enumerate(rows):
        yi = 3 - i
        left = 0.0
        parts = [(s["body"], CYAN, "Body weights"), (s["meta"], VIOLET, "Tile metadata"),
                 (s["head"], AMBER, "BFP8 head + embed"), (kv, "#FBBF24", "BFP8 KV cache")]
        for v, c, _ in parts:
            a1.barh(yi, v / G, left=left, color=c, height=0.55, edgecolor=BG, lw=0.6)
            left += v / G
        free = s["total"] / G - left
        a1.barh(yi, free, left=left, color=GRID, height=0.55, hatch="//", edgecolor=SLATE, lw=0.6)
        a1.text(s["body"] / G / 2, yi, f"{s['body'] / G:.2f} GiB body weights at {s['bpw']:.2f} bpw", ha="center", va="center", color=BG, weight="bold")
        a1.text(left + free / 2, yi, f"{free:.2f}\nfree", ha="center", va="center", fontsize=9.5, bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
        a1.text(s["total"] / G + 0.4, yi, f"{left:.2f} GiB used\nKV {kv / G:.2f} GiB", va="center", fontsize=10)
    for yi, e in ((1, D["e2e70"]), (0, D["real70"])):
        left = 0.0
        w = e.get("weights", e["body"])
        for v, c in ((w, CYAN), (e["body"] - w, VIOLET), (e["head"], AMBER), (e["kv"], "#FBBF24")):
            if v:
                a1.barh(yi, v / G, left=left, color=c, height=0.55, edgecolor=BG, lw=0.6)
                left += v / G
        free = e["total"] / G - left
        a1.barh(yi, free, left=left, color=GRID, height=0.55, hatch="//", edgecolor=SLATE, lw=0.6)
        lab = (f"{w / G:.2f} GiB real r5_cal weights at 3.30 bpw, {e['tok_s']:.1f} tok/s end to end" if "weights" in e
               else f"{e['body'] / G:.2f} GiB synthetic weights + metadata, {e['tok_s']:.1f} tok/s end to end")
        a1.text(w / G / 2, yi, lab, ha="center", va="center", color=BG, weight="bold")
        a1.text(left + free / 2, yi, f"{free:.2f}\nfree", ha="center", va="center", fontsize=9.5, bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
        a1.text(e["total"] / G + 0.4, yi, f"{left:.2f} GiB used\nKV {e['kv'] / G:.2f} GiB", va="center", fontsize=10)
    a1.set_yticks([3, 2, 1, 0], ["Synthetic stack + 2k KV", "Synthetic stack + 4k KV", "Synthetic 70B decoder", "Real 70B decoder"])
    a1.set_xlim(0, 38)
    a1.set_xticks(range(0, 33, 4))
    a1.set_ylim(-0.6, 3.6)
    a1.axvline(s["total"] / G, color=FG, lw=1.2, ls="--")
    a1.set_xlabel(f"GiB (usable DRAM on card 0: {s['total'] / G:.2f} GiB)")
    a1.set_title("Single P150a: 80-layer Llama-3.3-70B layout (measured)", loc="left")
    a1.legend(handles=[Patch(color=CYAN, label="Body weights"), Patch(color=VIOLET, label="Metadata + overhead"),
                       Patch(color=AMBER, label="BFP8 head (+ embed in stack rows)"), Patch(color="#FBBF24", label="KV cache"),
                       Patch(facecolor=GRID, edgecolor=SLATE, hatch="//", label="Free")],
              loc="upper center", bbox_to_anchor=(0.42, -0.28), ncol=5, fontsize=9.5)
    a1.tick_params(axis="y", length=0)

    qrows = [("300B @ 3.30 bpw", 300, 3.30), ("300B @ 2.85 bpw", 300, 2.85), ("330B @ 2.85 bpw", 330, 2.85), ("300B @ BFP4", 300, 4.5)]
    for i, (lab, n, bpw) in enumerate(qrows):
        yi = len(qrows) - 1 - i
        w = n * bpw / 8
        c = CYAN if w <= 128 else "#7F1D1D"
        a2.barh(yi, w, color=c, height=0.6)
        a2.text(4, yi, f"{w:.1f} GB weights", va="center", color=BG if w <= 128 else FG, weight="bold")
        if w <= 128:
            a2.barh(yi, 128 - w, left=w, color=AMBER, height=0.6)
            a2.text(130, yi, f"{128 - w:.1f} GB for KV + runtime", va="center", fontsize=10)
        else:
            a2.text(w + 2, yi, "does not fit", va="center", fontsize=10)
    a2.axvline(128, color=FG, lw=1.2, ls="--")
    a2.set_yticks(range(len(qrows)), [r[0] for r in qrows][::-1])
    a2.set_xlim(0, 195)
    a2.set_xticks([0, 32, 64, 96, 128, 160])
    a2.set_xlabel("GB (nominal QuietBox 2 capacity: 128 GB)")
    a2.set_title("QuietBox 2: 300B+ weight projection", loc="left")
    a2.tick_params(axis="y", length=0)
    save(fig, "chart-memory-fit.png")


def decode70():
    labels = [
        "Single-token baseline (M=1)",
        "Whole-token trace (M=1)",
        "Initial speculative decoding",
        "Speculative + on-device argmax",
        "Optimized speculative decoding",
    ]
    values = [14.76, 15.58, 20.80, 21.65, 24.97]
    colors = [SLATE, TEAL, CYAN, CYAN, AMBER]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.79, bottom=0.15)
    y = list(range(len(values)))[::-1]
    ax.barh(y, values, color=colors, height=0.62)
    ax.set_yticks(y, labels)
    for yi, v in zip(y, values):
        ax.text(v + 0.35, yi, f"{v:.2f} tok/s", va="center", fontsize=12, weight="bold")
    ax.set_xlim(0, 30)
    ax.set_xlabel("Measured end-to-end tokens/s (higher is better)")
    ax.tick_params(axis="y", length=0)
    hgrid(ax)
    fig.suptitle("Llama-3.3-70B decode on one Blackhole P150a", x=0.03, y=0.96, ha="left", fontsize=18, weight="bold")
    fig.text(0.03, 0.865, "Real r5_cal weights, Card 0, 4 prompts × 64 tokens. Every run generated the same 256 tokens.", color=MUTED, fontsize=11)
    save(fig, "chart-70b-decode.png")


if __name__ == "__main__":
    decode70()
    speed()
    quality()
    memory()
