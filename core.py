"""
FIT2026 シミュレーションコア (v56 論文と一致)

本シミュレーションの式 (10) - 単一シグモイド受容モデル:
    P(accept | r, t) = ρ_i · σ(β_i U_i(r, t) + γ E)

構成:
- LLM(またはルール)が候補 N 個を生成
- 各候補に対して効用 U を計算
- 効用が最も高い候補 r* をシグモイド関数により受容するか判定
- 受容されない、または確率 ρ で脱落した場合 → 人気度ベースのフォールバック

論文 §3 の定義:
- 式 (5) 効用: U = w1·f_int + w2·f_rt - w3·f_cost - w4·f_crd
- 式 (10) 受容: P = ρ · σ(β U + γ E)
- 式 (11) 混雑の動態
- 式 (12) 媒介度 M = (D_S2 - D_S0) · corr(U, D)
"""

import math
import numpy as np
from poi_data import POIS, ENTRY_POINTS


# ===== 効用関数の要素 (論文 §3.3) =====

def f_int(poi_category, agent_interest):
    """興味の適合度 (式 6) — コサイン類似度"""
    a = np.array(poi_category)
    b = np.array(agent_interest)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def distance_km(lat1, lng1, lat2, lng2):
    """福岡の平面近似"""
    dlat = (lat1 - lat2) * 110
    dlng = (lng1 - lng2) * 92
    return math.sqrt(dlat ** 2 + dlng ** 2)


def f_rt(poi, origin, dest, d_max=20.0):
    """動線の適合度 (式 7)"""
    d1 = distance_km(origin[0], origin[1], poi["lat"], poi["lng"])
    d2 = distance_km(poi["lat"], poi["lng"], dest[0], dest[1])
    return max(0.0, 1.0 - (d1 + d2) / d_max)


def f_cost(current_loc, poi, tau_max=1.0):
    """移動コスト (式 8) — 時速 30km、1時間正規化"""
    d = distance_km(current_loc[0], current_loc[1], poi["lat"], poi["lng"])
    return min((d / 30.0) / tau_max, 1.0)


def f_crd(xi, xi0=0.5, k=4.0):
    """知覚混雑度 (式 9) — シグモイド"""
    return 1.0 / (1.0 + math.exp(-k * (xi - xi0)))


def utility(poi, agent, current_loc, dest, xi,
            w1=0.4, w2=0.3, w3=0.2, w4=0.3):
    """効用 U (式 5)"""
    fi = f_int(poi["category"], agent["interest"])
    fr = f_rt(poi, current_loc, dest)
    fc = f_cost(current_loc, poi)
    fcrd = f_crd(xi)
    return w1 * fi + w2 * fr - w3 * fc - w4 * fcrd


def sigmoid(x):
    """数値的に安定なシグモイド関数"""
    if x > 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# ===== 混雑の動態 (式 11) =====

def update_crowding(xi_current, visits, capacity, delta=0.3):
    """混雑の動態 (式 11)"""
    return (1 - delta) * xi_current + visits / capacity


# ===== 評価指標 (論文 §4.1) =====

def dispersal_D(visit_counts):
    """分散性 D — 正規化エントロピー"""
    total = visit_counts.sum()
    if total == 0:
        return 0.0
    p = visit_counts / total
    p_nz = p[p > 0]
    H = -np.sum(p_nz * np.log(p_nz))
    return float(H / np.log(len(visit_counts)))


def mediation_M(D_S2, D_S0, U_list, D_list):
    """媒介度 M (式 12) — corr(U, D) を使用"""
    if np.std(U_list) < 1e-9 or np.std(D_list) < 1e-9:
        return 0.0
    corr = np.corrcoef(U_list, D_list)[0, 1]
    if np.isnan(corr):
        corr = 0.0
    return float((D_S2 - D_S0) * corr)


# ===== エージェント生成 (論文 §3.2) =====

def create_agents(n_agents, rho_bar=0.5, seed=42):
    """エージェント生成 — 式 (1)〜(4)"""
    rng = np.random.default_rng(seed)
    entry_keys = list(ENTRY_POINTS.keys())
    agents = []
    for i in range(n_agents):
        interest = rng.dirichlet([2.0] * 6).tolist()
        o_key = rng.choice(entry_keys)
        d_key = rng.choice([k for k in entry_keys if k != o_key])
        agents.append({
            "id": i,
            "interest": interest,
            "origin": ENTRY_POINTS[o_key],
            "dest": ENTRY_POINTS[d_key],
            "beta": float(rng.lognormal(0, 0.3)),
            "rho": float(np.clip(
                rng.uniform(rho_bar - 0.1, rho_bar + 0.1), 0.0, 1.0)),
            "history": [],
        })
    return agents


# ===== メインシミュレーション =====

def simulate(strategy, pois, agents, recommend_fn,
             T=8, seed=0, gamma_E=0.0, E_level=0):
    """
    論文 v56 式 (10) を忠実に実装:
        P(accept | r, t) = ρ · σ(β U + γE)
    
    手順:
    1. LLM/ルールが候補 N 個を生成
    2. 各候補に対して効用 U を計算
    3. 効用最大の候補 r* を選択
    4. r* に対して P(accept) = ρ · σ(β U(r*) + γE) に基づき受容を決定
    5. 受容されない場合 → 人気度ベースのフォールバック
    """
    rng = np.random.default_rng(seed)
    xi_dict = {p["id"]: p["crowd_pattern"][0] for p in pois}
    visit_counts = {p["id"]: 0 for p in pois}
    poi_by_id = {p["id"]: p for p in pois}
    current_locs = {a["id"]: a["origin"][:2] for a in agents}
    
    accept_count = 0
    total_decisions = 0
    accepted_U_sum = 0.0
    accepted_U_count = 0
    
    for t in range(T):
        # 時間帯別の混雑度を更新
        for p in pois:
            xi_dict[p["id"]] = (0.6 * xi_dict[p["id"]]
                              + 0.4 * p["crowd_pattern"][t])
        
        step_visits = {p["id"]: 0 for p in pois}
        
        from concurrent.futures import ThreadPoolExecutor

        # ステップ 1: すべてのエージェントの候補生成を並列で実行
        with ThreadPoolExecutor(max_workers=len(agents)) as executor:
            futures = [
                executor.submit(
                    recommend_fn,
                    strategy,
                    agent,
                    t,
                    current_locs[agent["id"]],
                    xi_dict,
                    pois
                )
                for agent in agents
            ]
            candidates_list = [f.result() for f in futures]
        
        for agent, candidates in zip(agents, candidates_list):
            if not candidates:
                continue
            current_loc = current_locs[agent["id"]]
            total_decisions += 1
            
            # ステップ 2: 各候補の効用
            utilities = [
                utility(poi_by_id[cid], agent, current_loc,
                       agent["dest"][:2], xi_dict[cid])
                for cid in candidates
            ]
            
            # ステップ 3: 効用最大の候補を選択
            best_idx = int(np.argmax(utilities))
            r_star = candidates[best_idx]
            U_star = utilities[best_idx]
            
            # ステップ 4: 式 (10) - P(accept) = ρ · σ(β U + γE)
            accept_prob = (agent["rho"]
                         * sigmoid(agent["beta"] * U_star + gamma_E * E_level))
            
            if rng.random() < accept_prob:
                # 受容
                selected = r_star
                accept_count += 1
                accepted_U_sum += U_star
                accepted_U_count += 1
            else:
                # 人気度ベースのフォールバック
                top = sorted(pois, key=lambda x: -x["popularity"])[:5]
                weights = np.array([
                    tp["popularity"] / (1 + distance_km(
                        current_loc[0], current_loc[1],
                        tp["lat"], tp["lng"]) * 0.1)
                    for tp in top
                ])
                weights /= weights.sum()
                fb_idx = rng.choice(len(top), p=weights)
                selected = top[fb_idx]["id"]
            
            # 訪問履歴の記録
            p = poi_by_id[selected]
            step_visits[selected] += 1
            visit_counts[selected] += 1
            current_locs[agent["id"]] = (p["lat"], p["lng"])
            agent["history"].append(selected)
        
        # 混雑の動態 (式 11)
        for p in pois:
            xi_dict[p["id"]] = update_crowding(
                xi_dict[p["id"]], step_visits[p["id"]], p["capacity"])
    
    # 指標の計算
    visit_arr = np.array([visit_counts[p["id"]] for p in pois])
    D = dispersal_D(visit_arr)
    A = accept_count / total_decisions if total_decisions > 0 else 0.0
    U = accepted_U_sum / accepted_U_count if accepted_U_count > 0 else 0.0
    O = float(np.sum(np.maximum(0, np.array(list(xi_dict.values())) - 1.0)))
    
    return {
        "strategy": strategy,
        "D": D, "A": A, "U": U, "O": O,
        "visit_counts": {k: int(v) for k, v in visit_counts.items()},
        "total_decisions": total_decisions,
        "accept_count": accept_count,
    }


if __name__ == "__main__":
    print("core.py: 論文 v56 式 (10) の忠実な実装")
    print(f"POI数: {len(POIS)}, 出入り口: {list(ENTRY_POINTS.keys())}")
