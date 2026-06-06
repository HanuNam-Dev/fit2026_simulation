"""
FIT2026 シミュレーション実行 — 検証用の簡易バージョン

使い方:
    # ルールベース (1秒、APIキー不要)
    python3 run.py
    
    # または明示的指定
    python3 run.py --mode rule
    
    # LLMモード (Claude API)
    python3 run.py --mode llm
    
    # オプション
    --n-agents 20      エージェント数 (デフォルト 20)
    --seeds 0 1 2      シード (デフォルト 0 1 2)
    --output results.json  結果の保存
"""

import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import create_agents, simulate, mediation_M
from recommender import get_recommender
from poi_data import POIS


def parse_args():
    p = argparse.ArgumentParser(description="FIT2026 シミュレーション (v56)")
    p.add_argument("--mode", choices=["rule", "llm"], default="rule",
                   help="実行モード (デフォルト rule)")
    p.add_argument("--n-agents", type=int, default=20,
                   help="エージェント数 (デフォルト 20)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="シードリスト (デフォルト 0 1 2)")
    p.add_argument("--rho-bars", type=float, nargs="+",
                   default=[0.3, 0.5, 0.7])
    p.add_argument("--strategies", nargs="+",
                   default=["S0", "S1", "S2"])
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--output", default="results.json")
    return p.parse_args()


def main():
    args = parse_args()
    
    # ヘッダー
    print("=" * 60)
    print(f"FIT2026 シミュレーション (v56 - 1式モデル)")
    print(f"P(accept) = ρ · σ(β U + γE)")
    print("=" * 60)
    print(f"モード: {args.mode.upper()}")
    
    if args.mode == "llm":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            print("\n✗ ERROR: ANTHROPIC_API_KEY 環境変数が設定されていません")
            print("  --mode rule を使用するか、export ANTHROPIC_API_KEY=... を実行してください")
            sys.exit(1)
        print(f"APIキー: {api_key[:8]}...{api_key[-4:]}")
    
    total_runs = (len(args.strategies)
                  * len(args.rho_bars)
                  * len(args.seeds))
    print(f"戦略: {args.strategies}")
    print(f"ρ̄: {args.rho_bars}")
    print(f"シード: {args.seeds}")
    print(f"エージェント: {args.n_agents}, T: {args.T}")
    print(f"総実行数: {total_runs}")
    print()
    
    # 推薦関数
    recommend_fn = get_recommender(args.mode)
    
    # 結果の保存
    results = {
        "config": {
            "mode": args.mode,
            "strategies": args.strategies,
            "rho_bars": args.rho_bars,
            "seeds": args.seeds,
            "n_agents": args.n_agents,
            "T": args.T,
        },
        "runs": [],
        "aggregated": {},
    }
    
    start = time.time()
    idx = 0
    
    # 実行
    for strategy in args.strategies:
        for rho_bar in args.rho_bars:
            for seed in args.seeds:
                idx += 1
                t0 = time.time()
                
                agents = create_agents(args.n_agents,
                                      rho_bar=rho_bar, seed=seed)
                result = simulate(
                    strategy=strategy,
                    pois=POIS,
                    agents=agents,
                    recommend_fn=recommend_fn,
                    T=args.T,
                    seed=seed,
                )
                elapsed = time.time() - t0
                
                print(f"[{idx:2d}/{total_runs}] {strategy} ρ̄={rho_bar} "
                      f"seed={seed} → "
                      f"D={result['D']:.3f} A={result['A']:.3f} "
                      f"U={result['U']:.3f} ({elapsed:.1f}s)")
                
                results["runs"].append({
                    "strategy": strategy,
                    "rho_bar": rho_bar,
                    "seed": seed,
                    "D": result["D"],
                    "A": result["A"],
                    "U": result["U"],
                    "O": result["O"],
                    "visit_counts": result["visit_counts"],
                    "total_decisions": result["total_decisions"],
                    "accept_count": result["accept_count"],
                })
    
    total_time = time.time() - start
    
    # ===== 集計 =====
    print()
    print("=" * 60)
    print(f"集計結果 ({len(args.seeds)} シード平均)")
    print("=" * 60)
    print(f"{'ρ̄':>5} {'戦略':>4} {'D':>7} {'A':>7} {'U':>7} {'M':>9}")
    print("-" * 60)
    
    agg = {}
    for rho_bar in args.rho_bars:
        agg[str(rho_bar)] = {}
        for strategy in args.strategies:
            runs = [r for r in results["runs"]
                   if r["strategy"] == strategy
                   and r["rho_bar"] == rho_bar]
            agg[str(rho_bar)][strategy] = {
                "D": float(np.mean([r["D"] for r in runs])),
                "A": float(np.mean([r["A"] for r in runs])),
                "U": float(np.mean([r["U"] for r in runs])),
                "O": float(np.mean([r["O"] for r in runs])),
                "D_std": float(np.std([r["D"] for r in runs])),
                "U_std": float(np.std([r["U"] for r in runs])),
            }
        
        # Mの計算
        U_list = [agg[str(rho_bar)][s]["U"] for s in args.strategies]
        D_list = [agg[str(rho_bar)][s]["D"] for s in args.strategies]
        D_S2 = agg[str(rho_bar)].get("S2", {}).get("D", 0.0)
        D_S0 = agg[str(rho_bar)].get("S0", {}).get("D", 0.0)
        M = mediation_M(D_S2, D_S0, U_list, D_list)
        agg[str(rho_bar)]["M"] = float(M)
        
        for strategy in args.strategies:
            v = agg[str(rho_bar)][strategy]
            M_str = f"{M:+.4f}" if strategy == "S2" else "  ---  "
            print(f"{rho_bar:>5.1f} {strategy:>4} "
                  f"{v['D']:>7.3f} {v['A']:>7.3f} {v['U']:>7.3f} "
                  f"{M_str:>9}")
    
    results["aggregated"] = agg
    results["total_time_sec"] = total_time
    
    # 保存
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print()
    print(f"総時間: {total_time:.1f}秒")
    print(f"保存: {args.output}")
    print()
    
    # 仮説検証の要約
    print("=" * 60)
    print("仮説検証の要約")
    print("=" * 60)
    for rho_bar in args.rho_bars:
        D = {s: agg[str(rho_bar)][s]["D"] for s in args.strategies}
        U = {s: agg[str(rho_bar)][s]["U"] for s in args.strategies}
        A = {s: agg[str(rho_bar)][s]["A"] for s in args.strategies}
        M_val = agg[str(rho_bar)]["M"]
        
        H1 = D.get("S2", 0) > D.get("S0", 0)
        H2 = U.get("S2", 0) >= U.get("S0", 0) and U.get("S2", 0) >= U.get("S1", 0)
        
        print(f"ρ̄={rho_bar}:")
        print(f"  H1 (S2 > S0 分散性): {'✓' if H1 else '✗'} "
              f"({D.get('S2', 0):.3f} vs {D.get('S0', 0):.3f})")
        print(f"  H2 (S2 効用最大): {'✓' if H2 else '✗'} "
              f"(S2={U.get('S2', 0):.3f}, S1={U.get('S1', 0):.3f}, "
              f"S0={U.get('S0', 0):.3f})")
        print(f"  M: {M_val:+.4f}")


if __name__ == "__main__":
    main()
