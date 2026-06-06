"""
結果のグラフ4種を生成

使い方:
    python3 plot.py results.json
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

COLORS = {"S0": "#d62728", "S1": "#ff7f0e", "S2": "#2ca02c"}
LABELS = {"S0": "S0 (Baseline)", "S1": "S1 (Forced)", "S2": "S2 (Proposed)"}


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_D(results, output="fig_D.png"):
    """Fig 1: 分散性 D (戦略・ρ̄の棒グラフ + エラーバー)"""
    rho_bars = results["config"]["rho_bars"]
    strategies = results["config"]["strategies"]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.25
    x = np.arange(len(rho_bars))
    
    for i, s in enumerate(strategies):
        means, stds = [], []
        for rho in rho_bars:
            v = results["aggregated"][str(rho)][s]
            means.append(v["D"])
            stds.append(v["D_std"])
        offset = (i - 1) * width
        ax.bar(x + offset, means, width, yerr=stds,
              label=LABELS[s], color=COLORS[s],
              capsize=4, alpha=0.85)
    
    ax.set_xlabel("Follow rate (rho_bar)", fontsize=12)
    ax.set_ylabel("Dispersal D", fontsize=12)
    ax.set_title("Dispersal D by Strategy and Follow Rate")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:.1f}" for r in rho_bars])
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)
    
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存: {output}")


def plot_M(results, output="fig_M.png"):
    """Fig 2: 媒介度 M の推移"""
    rho_bars = results["config"]["rho_bars"]
    M_values = [results["aggregated"][str(r)]["M"] for r in rho_bars]
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rho_bars, M_values, "o-", linewidth=2,
           markersize=12, color="#2ca02c")
    
    for r, m in zip(rho_bars, M_values):
        ax.annotate(f"{m:+.3f}", (r, m),
                   textcoords="offset points", xytext=(0, 12),
                   ha="center", fontsize=11)
    
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Follow rate (rho_bar)", fontsize=12)
    ax.set_ylabel("Mediation index M", fontsize=12)
    ax.set_title("Mediation Index M vs Follow Rate")
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存: {output}")


def plot_tradeoff(results, output="fig_tradeoff.png", rho=0.5):
    """Fig 3: D-U トレードオフ (ρ̄=0.5)"""
    strategies = results["config"]["strategies"]
    
    fig, ax = plt.subplots(figsize=(7, 6))
    for s in strategies:
        v = results["aggregated"][str(rho)][s]
        ax.scatter(v["D"], v["U"], s=400,
                  color=COLORS[s], label=LABELS[s],
                  edgecolor="black", linewidth=1.5, zorder=3)
        ax.annotate(s, (v["D"], v["U"]),
                   xytext=(10, -5), textcoords="offset points",
                   fontsize=15, fontweight="bold")
    
    ax.set_xlabel("Dispersal D", fontsize=12)
    ax.set_ylabel("Utility U", fontsize=12)
    ax.set_title(f"D-U Trade-off (rho_bar={rho})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存: {output}")


def plot_visits(results, output="fig_visits.png", rho=0.5):
    """Fig 4: POIの累積訪問数 (S0 vs S2)"""
    runs = results["runs"]
    s0v, s2v = {}, {}
    for r in runs:
        if r["rho_bar"] != rho:
            continue
        for pid, c in r["visit_counts"].items():
            if r["strategy"] == "S0":
                s0v[pid] = s0v.get(pid, 0) + c
            elif r["strategy"] == "S2":
                s2v[pid] = s2v.get(pid, 0) + c
    
    poi_ids = sorted(s0v.keys())
    s0_c = [s0v.get(p, 0) for p in poi_ids]
    s2_c = [s2v.get(p, 0) for p in poi_ids]
    
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(poi_ids))
    width = 0.4
    ax.bar(x - width / 2, s0_c, width,
          label="S0 (Baseline)", color=COLORS["S0"], alpha=0.85)
    ax.bar(x + width / 2, s2_c, width,
          label="S2 (Proposed)", color=COLORS["S2"], alpha=0.85)
    
    ax.set_xlabel("POI", fontsize=12)
    ax.set_ylabel("Cumulative visits", fontsize=12)
    ax.set_title(f"Visit Distribution: S0 vs S2 (rho_bar={rho})")
    ax.set_xticks(x)
    ax.set_xticklabels(poi_ids, rotation=45, ha="right", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存: {output}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("使い方: python3 plot.py <results.json>")
        sys.exit(1)
    
    results = load(sys.argv[1])
    plot_D(results)
    plot_M(results)
    plot_tradeoff(results)
    plot_visits(results)
    print("\n4種類のグラフの生成が完了しました")
