"""v1 (heuristik) ile v2 (iyileştirilmiş heuristik) karşılaştırması: öğretmenler ve onlardan eğitilen modeller.

Ajanlar: random, heuristic_v1, heuristic_v2, model_v1 (models/bc_ppo_final.zip), model_v2
(models/bc_ppo_improved.zip). Hepsi AYNI yeni seed'lerde (eşleşmiş) tam Act 1 oynar.

Seed'ler: resmî validasyon/test seed'leri, faz 1 başlangıç seed'leri ve iki BC gösterim setinin seed'leri
hariç tutulur. Resmî 200 test seed'i 7 Aralık'ta kullanıldığı için bu karşılaştırma ayrı bir, yeni seed
setinde yapılır ve raporda öyle belirtilir.

    python -m stsbot.experiments.compare_versions --episodes 1000 --output report/results/compare_v1_v2
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import time
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from stsbot.agents.heuristic_agent import HeuristicAgent
from stsbot.agents.improved_heuristic_agent import ImprovedHeuristicAgent
from stsbot.env import StsAct1Env
from stsbot.seeds import load_fixed_seeds

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"model_v1": "models/bc_ppo_final.zip", "model_v2": "models/bc_ppo_improved.zip",
          "model_v3": "models/bc_ppo_v3.zip"}
# Her ajanın savaş dışı kural sürümü (stsbot/versions.py). v1 ve v2 aynı kurallarla, v3 kendi tablolarıyla.
RULES = {"random": "v2", "heuristic_v1": "v2", "heuristic_v2": "v2", "heuristic_v3": "v3",
         "model_v1": "v2", "model_v2": "v2", "model_v3": "v3"}


def fresh_seeds(n: int, rng_seed: int, bc_dirs) -> list:
    fx = load_fixed_seeds()
    ex = set(fx["test"]) | set(fx["validation"])
    with gzip.open(ROOT / "data/phase1_starts.json.gz", "rt") as f:
        ex.update(int(s[0]) for s in json.load(f)["starts"])
    for d in bc_dirs:
        m = Path(d) / "metadata.json"
        if m.exists():
            man = json.loads(m.read_text())["seed_manifest"]
            ex.update(man["train"] + man["validation"])
    rng, out = random.Random(rng_seed), []
    while len(out) < n:
        x = rng.randrange(1, 2 ** 62)
        if x not in ex and x not in out:
            out.append(x)
    return out


def make_agent(name, env, seed):
    if name == "heuristic_v1":
        return HeuristicAgent(env)
    if name in ("heuristic_v2", "heuristic_v3"):
        return ImprovedHeuristicAgent(env)
    if name == "random":
        rng = np.random.default_rng(seed)
        return type("R", (), {"act": lambda self, o, m: int(rng.choice(np.flatnonzero(m)))})()
    raise KeyError(name)


def run(name, seeds, policy=None):
    rows = []
    for sd in seeds:
        env = StsAct1Env(phase=2, fixed_seeds=[sd], strict=True)
        try:
            agent = policy if policy is not None else make_agent(name, env, sd)
            obs, _ = env.reset()
            done, info, potions, steps, boss_hp = False, {}, 0, 0, None
            while not done:
                mask = env.action_masks()
                a = int(agent.act(obs, mask))
                potions += env.action_table()[a][0] == 1
                if env._etype == "boss" and boss_hp is None:
                    boss_hp = int(env.driver.gc.cur_hp)
                obs, _, term, trunc, info = env.step(a)
                done, steps = term or trunc, steps + 1
            rows.append(dict(agent=name, rules=os.environ.get("STSBOT_RULES"), seed=sd,
                             elites=env.driver.stats["elites"], shop_buys=env.driver.stats.get("shop_buys", 0), act1_complete=int(bool(info.get("act1_complete"))),
                             floor=info.get("floor_reached", info.get("floor")), died_at=None if info.get(
                                 "act1_complete") else env._etype, boss_start_hp=boss_hp, potions_used=potions,
                             steps=steps, truncated=int(bool(trunc))))
        finally:
            env.close()
    return rows


def mcnemar(a, b):
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return dict(b_better=n01, a_better=n10, p_exact=p)


def main():
    from stsbot import policy_io
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--rng-seed", type=int, default=2026122001)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bc-dirs", nargs="*", default=["runs/v2/bc_demos", "runs/v3/bc_demos"])
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    seeds = fresh_seeds(a.episodes, a.rng_seed, a.bc_dirs)
    agents = ["random", "heuristic_v1", "heuristic_v2", "heuristic_v3"] + \
        [k for k, p in MODELS.items() if (ROOT / p).exists()]
    meta = dict(episodes=a.episodes, rng_seed=a.rng_seed, agents=agents,
                scope="New paired seed set; official 200 test seeds were used on 7 Dec and are excluded",
                model_sha256={k: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                              for k, p in MODELS.items() if (ROOT / p).exists()})
    (a.output / "metadata.json").write_text(json.dumps(dict(meta, seeds=seeds), indent=1))
    allrows, summary = [], {}
    for name in agents:
        t = time.time()
        os.environ["STSBOT_RULES"] = RULES[name]
        pol = policy_io.load_policy(ROOT / MODELS[name]) if name in MODELS else None
        rows = run(name, seeds, pol)
        allrows += rows
        k = sum(r["act1_complete"] for r in rows)
        p = k / len(rows)
        deaths = {}
        for r in rows:
            if r["died_at"]:
                deaths[r["died_at"]] = deaths.get(r["died_at"], 0) + 1
        summary[name] = dict(completions=k, rate=p, ci95=1.96 * (p * (1 - p) / len(rows)) ** .5,
                             mean_floor=float(np.mean([r["floor"] for r in rows])), deaths=deaths,
                             potions_per_run=float(np.mean([r["potions_used"] for r in rows])),
                             elites_per_run=float(np.mean([r["elites"] for r in rows])),
                             shop_buys_per_run=float(np.mean([r["shop_buys"] for r in rows])), rules=RULES[name],
                             truncations=sum(r["truncated"] for r in rows), seconds=round(time.time() - t))
        print(name, json.dumps(summary[name]), flush=True)
    by = {n: [r["act1_complete"] for r in allrows if r["agent"] == n] for n in agents}
    pairs = {f"{x}_vs_{y}": mcnemar(by[x], by[y]) for x, y in combinations(agents, 2)}
    (a.output / "summary.json").write_text(json.dumps(dict(meta, results=summary, paired=pairs), indent=1))
    with open(a.output / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    for k, v in pairs.items():
        print(k, v)


if __name__ == "__main__":
    main()
