"""
候補生成器 — 候補 N=5 個を推薦

戦略別の候補生成ルール (論文 §3.5 表 1 と一致):
- S0: 興味 + 人気度 (LLM の標準動作)
- S1: 人気上位 30% を除外した上で興味
- S2: 興味 + 動線 (混雑度は効用関数で処理)

モード:
- 'rule': ルールベース (即時実行、APIキー不要)
- 'llm': Claude API呼び出し (ANTHROPIC_API_KEY が必要)
"""

import os
import re
import json
import time
from core import f_int, f_rt

NUM_CANDIDATES = 5
MODEL = "claude-haiku-4-5"

CATEGORIES_JP = ["自然", "食", "温泉", "歴史", "ショッピング", "体験"]


# ===== ルールベース (即時実行) =====

def recommend_rule(strategy, agent, t, current_loc, xi_dict, pois):
    """ルールベースの候補 5 個"""
    scored = []
    for p in pois:
        if strategy == "S0":
            # 興味 + 人気度
            fi = f_int(p["category"], agent["interest"])
            score = 0.5 * fi + 0.5 * p["popularity"]
        elif strategy == "S1":
            # 人気上位 30% を除外
            if p["popularity"] > 0.55:
                continue
            fi = f_int(p["category"], agent["interest"])
            score = fi
        elif strategy == "S2":
            # 興味 + 動線 (混雑度は効用関数で処理)
            fi = f_int(p["category"], agent["interest"])
            fr = f_rt(p, current_loc, agent["dest"][:2])
            score = 0.5 * fi + 0.5 * fr
        else:
            score = f_int(p["category"], agent["interest"])
        scored.append((score, p["id"]))
    
    scored.sort(reverse=True)
    return [pid for _, pid in scored[:NUM_CANDIDATES]]


# ===== LLM ベース (Claude API) =====

_client = None
_cache = {}


def _check_api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY 環境変数が見つかりません。\n"
            "LLM モードには API キーが必須です。または mode='rule' を使用してください。")
    return key


def _get_client():
    global _client
    if _client is None:
        _check_api_key()
        from anthropic import Anthropic
        _client = Anthropic()
    return _client


def _category_label(cat_vec):
    pairs = sorted(zip(CATEGORIES_JP, cat_vec), key=lambda x: -x[1])
    top = [f"{n}{v:.2f}" for n, v in pairs[:3] if v > 0.1]
    return ", ".join(top) if top else "ニュートラル"


def _build_prompt(strategy, agent, t, current_loc, xi_dict, pois):
    """戦略別プロンプト"""
    interest = _category_label(agent["interest"])
    user_ctx = (
        f"観光客: 興味 = {{{interest}}}, "
        f"現在位置 = ({current_loc[0]:.4f}, {current_loc[1]:.4f}), "
        f"次の目的地 = {agent['dest'][2]}, 現在時刻 = {8+t}時"
    )
    
    if strategy == "S1":
        # 人気上位 30% を除外して提示
        sorted_pois = sorted(pois, key=lambda p: -p["popularity"])
        cut = max(1, int(len(sorted_pois) * 0.3))
        excluded = {p["id"] for p in sorted_pois[:cut]}
        filtered = [p for p in pois if p["id"] not in excluded]
    else:
        filtered = pois
    
    poi_lines = []
    for p in filtered:
        cat = _category_label(p["category"])
        crowd = xi_dict.get(p["id"], 0.0)
        poi_lines.append(
            f'  - {p["id"]}: 「{p["name"]}」({cat}); '
            f'混雑 {crowd:.2f}; 人気度 {p["popularity"]:.2f}')
    poi_list = "\n".join(poi_lines)
    
    if strategy == "S0":
        return (f"{user_ctx}\n\n"
                f"以下の POI から、最も魅力的な候補を {NUM_CANDIDATES} 件推薦してください:\n"
                f"{poi_list}\n\n"
                f'JSON: {{"candidates": ["id1", ..., "id{NUM_CANDIDATES}"]}}')
    elif strategy == "S1":
        return (f"{user_ctx}\n\n"
                f"以下の POI 候補 (人気上位 30% 除外済) から、"
                f"魅力的な候補を {NUM_CANDIDATES} 件推薦してください:\n"
                f"{poi_list}\n\n"
                f'JSON: {{"candidates": ["id1", ..., "id{NUM_CANDIDATES}"]}}')
    elif strategy == "S2":
        return (f"{user_ctx}\n\n"
                f"以下の POI から、動線 (現在地→候補→次の目的地) と興味に合う "
                f"候補を {NUM_CANDIDATES} 件推薦してください:\n"
                f"{poi_list}\n\n"
                f'JSON: {{"candidates": ["id1", ..., "id{NUM_CANDIDATES}"]}}')
    raise ValueError(f"Unknown strategy: {strategy}")
    
    
def _parse(text, valid_ids, n=NUM_CANDIDATES):
    """LLM のレスポンスから ID を N 個抽出"""
    candidates = []
    
    # JSONとしてのパースを試行
    try:
        m = re.search(r'\{[^}]*"candidates"\s*:\s*\[[^\]]*\][^}]*\}',
                     text, re.DOTALL)
        if m:
            data = json.loads(m.group())
            for cid in data.get("candidates", []):
                c = str(cid).strip().strip('"').strip("'")
                if c in valid_ids and c not in candidates:
                    candidates.append(c)
                    if len(candidates) >= n:
                        return candidates
    except Exception:
        pass
    
    # 直接マッチング
    for vid in sorted(valid_ids, key=lambda x: -len(x)):
        if re.search(r'\b' + re.escape(vid) + r'\b', text):
            if vid not in candidates:
                candidates.append(vid)
                if len(candidates) >= n:
                    return candidates
    return candidates


def recommend_llm(strategy, agent, t, current_loc, xi_dict, pois):
    """Claude API による候補 N 個の生成"""
    client = _get_client()
    valid_ids = [p["id"] for p in pois]
    
    # キャッシュ
    history = ",".join(agent["history"][-2:]) if agent["history"] else "なし"
    cache_key = (strategy, t,
                 tuple(round(x, 2) for x in agent["interest"]),
                 round(current_loc[0], 3), round(current_loc[1], 3),
                 history)
    if cache_key in _cache:
        return _cache[cache_key]
    
    system = (f"あなたは福岡の観光プランナーである。"
             f"必ず JSON 形式 {{\"candidates\": [...]}} で "
             f"{NUM_CANDIDATES} 個の POI id を出力すること。")
    msg = _build_prompt(strategy, agent, t, current_loc, xi_dict, pois)
    
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            response = client.messages.create(
                model=MODEL, max_tokens=400,
                system=system,
                messages=[{"role": "user", "content": msg}],
            )
            text = response.content[0].text
            candidates = _parse(text, valid_ids)
            
            if len(candidates) < NUM_CANDIDATES:
                fb = recommend_rule(strategy, agent, t,
                                  current_loc, xi_dict, pois)
                for f in fb:
                    if f not in candidates:
                        candidates.append(f)
                        if len(candidates) >= NUM_CANDIDATES:
                            break
            
            result = candidates[:NUM_CANDIDATES]
            _cache[cache_key] = result
            return result
        except Exception as e:
            if attempt < max_attempts - 1:
                sleep_time = (2.0 ** attempt) * 2.0
                print(f"\n[Warning] Claude API call failed: {e}. Retrying in {sleep_time:.1f}s... (Attempt {attempt+1}/{max_attempts})")
                time.sleep(sleep_time)
                continue
            raise RuntimeError(f"Claude API 呼び出し失敗 (5回試行後): {e}")


# ===== ディスキャッチャー =====

def get_recommender(mode):
    """推薦関数の選択"""
    if mode == "llm":
        _check_api_key()
        return recommend_llm
    elif mode == "rule":
        return recommend_rule
    raise ValueError(f"mode は 'llm' または 'rule' である必要があります: {mode}")


if __name__ == "__main__":
    print(f"recommender.py: N={NUM_CANDIDATES}, model={MODEL}")
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    print(f"APIキー: {'あり' if key else 'なし (ruleのみ可能)'}")
