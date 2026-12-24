"""v3 ölçümleri: v1'in ölçüm boru hattının aynısı, ama iyileştirilmiş heuristik öğretmen (v2) ve dükkân açık.

v1 tabloları (kart değerleri, HP modeli, planlayıcı) iksir kullanmayan v1 heuristikle ölçülmüştü. v2 iksir
kullandığı için elite'lerde çok daha az HP kaybediyor; eski HP modeli elite'leri olduğundan pahalı gösterir,
planlayıcı da elite'den kaçar. v3 bu tabloları güncel öğretmenle yeniden ölçer:

  1. kart değerleri (2 geçiş)          -> data/v3/card_values.json
  2. HP kaybı modeli (kart değerleri v3) -> data/v3/hp_loss_model.json
  3. planlayıcı grid'i: relic_value x shop (dükkân rotada ne kadar değerli) -> configs/planner_v3.yaml
  4. dükkân öncelik sırası grid'i (seçilen planlayıcıyla)                   -> configs/planner_v3.yaml

Hepsi eğitim seed'lerinde; seçim skorları ayar skorudur, genelleme tahmini değildir.
    STSBOT_RULES=v3 python scripts/run_measurements_v3.py --deploy
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["STSBOT_RULES"] = "v3"

import yaml  # noqa: E402

from stsbot.agents.improved_heuristic_agent import ImprovedHeuristicAgent as AGENT  # noqa: E402
from stsbot.experiments import card_values as cv  # noqa: E402
from stsbot.experiments import hp_loss, planner_grid  # noqa: E402
from stsbot.experiments import sim_adapters as sa  # noqa: E402
from stsbot.seeds import TrainingSeedSampler, load_fixed_seeds  # noqa: E402
from stsbot import vocab  # noqa: E402

SHOP_ORDERS = [("potion", "card", "remove", "relic"), ("card", "potion", "remove", "relic"),
               ("remove", "card", "potion", "relic"), ("relic", "potion", "card", "remove")]
GRID_V3 = tuple(dict(boss_hp_frac=0.5, relic_value=r, shop=s)
                for r, s in itertools.product((4, 6, 8, 12), (0, 2, 4)))


def training_seeds(n, rng_seed, used):
    s, out = TrainingSeedSampler(rng_seed), []
    while len(out) < n:
        x = s.next()
        if x not in used:
            out.append(x)
            used.add(x)
    return out


def planner_seeds(n, start, used):
    fx = load_fixed_seeds()
    ex = set(fx["validation"]) | set(fx["test"]) | used
    out = [s for s in range(start, 100000) if s not in ex][:n]
    used.update(out)
    return out


def rate(r):
    return sum(x["act1_complete"] for x in r["runs"]) / max(1, len(r["runs"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-runs", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--hp-runs", type=int, default=1000)
    ap.add_argument("--planner-episodes", type=int, default=400)
    ap.add_argument("--shop-episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=9100)
    ap.add_argument("--deploy", action="store_true")
    a = ap.parse_args()
    out = ROOT / "runs" / time.strftime("measurements_v3_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    used, t0, log = set(), time.time(), {}
    extra = dict(shop=True)

    values = None
    for p in (1, 2):
        r = sa.collect_runs(training_seeds(a.snapshot_runs, a.seed + p, used), card_values=values,
                            agent_cls=AGENT, driver_extra=extra)
        print(f"[runs_cards_{p}] act1_complete={rate(r):.3f}", flush=True)
        # Gözlem sözlüğünde olmayan kart (COMBUST, BRUTALITY: event/Neow'dan gelebiliyor) içeren desteler ölçülemez
        keep = [i for i, sn in enumerate(r["snapshots"]) if all(c in vocab.CARDS for c in sn["deck"])]
        r["snapshots"] = [r["snapshots"][i] for i in keep]
        r["encounters"] = [r["encounters"][i] for i in keep]
        cv.run(sa.SimCardEvaluator(AGENT), cv.sample_contexts(r["snapshots"], r["encounters"], a.pairs,
                                                              a.seed + 10 * p),
               sa.candidate_cards(r["offers"]), out / f"card_values_{p}", scope="simulator-heuristic",
               provenance=dict(agent="ImprovedHeuristicAgent", pass_=p, pairs=a.pairs))
        values = json.loads((out / f"card_values_{p}" / "card_values.json").read_text())
        top = sorted(values.items(), key=lambda kv: -kv[1])[:6]
        print(f"[card_values_{p}] " + ", ".join(f"{k}={v:.3f}" for k, v in top), flush=True)

    r = sa.collect_runs(training_seeds(a.hp_runs, a.seed + 100, used), card_values=values,
                        agent_cls=AGENT, driver_extra=extra)
    print(f"[runs_hp] act1_complete={rate(r):.3f}", flush=True)
    hp_loss.run(r["hp_rows"], out / "hp_loss")
    model = json.loads((out / "hp_loss" / "hp_loss_model.json").read_text())
    log["hp_model"] = model
    print("[hp_loss] " + ", ".join(f"{k}: {m['intercept']:.1f} + {m['per_card']:.2f}*kart" for k, m in model.items()),
          flush=True)

    seeds = planner_seeds(a.planner_episodes, 60000, used)
    rep = planner_grid.run(sa.SimPlannerEvaluator(planner_grid.validate_hp_model(model), values, AGENT, extra),
                           seeds, out / "planner", grid=GRID_V3,
                           provenance=dict(agent="ImprovedHeuristicAgent", shop=True))
    planner = dict(rep["selected"])
    print(f"[planner] seçilen {planner}; " + ", ".join(
        f"r{g['relic_value']}/s{g['shop']}={g['act1_complete_rate']:.3f}" for g in rep["grid"]), flush=True)

    shop_seeds = training_seeds(a.shop_episodes, a.seed + 200, used)
    shop_res = []
    for order in SHOP_ORDERS:
        r = sa.collect_runs(shop_seeds, card_values=values, hp_model=model, planner_config=planner,
                            agent_cls=AGENT, driver_extra=dict(shop=True, shop_order=order))
        shop_res.append(dict(order=list(order), act1_complete_rate=rate(r)))
        print(f"[shop] {order}: {rate(r):.3f}", flush=True)
    best = max(shop_res, key=lambda x: x["act1_complete_rate"])
    planner["shop_order"] = best["order"]
    (out / "shop_orders.json").write_text(json.dumps(shop_res, indent=1))
    (out / "planner_v3.yaml").write_text(yaml.safe_dump(planner, sort_keys=False))
    (out / "card_values_v3.json").write_text(json.dumps(values, indent=1))
    print(f"bitti: {out} ({time.time() - t0:.0f} sn) planner={planner}", flush=True)
    if a.deploy:
        (ROOT / "data" / "v3").mkdir(exist_ok=True)
        shutil.copy(out / "card_values_v3.json", ROOT / "data" / "v3" / "card_values.json")
        shutil.copy(out / "hp_loss" / "hp_loss_model.json", ROOT / "data" / "v3" / "hp_loss_model.json")
        shutil.copy(out / "planner_v3.yaml", ROOT / "configs" / "planner_v3.yaml")
        print("deploy: data/v3/card_values.json, data/v3/hp_loss_model.json, configs/planner_v3.yaml")


if __name__ == "__main__":
    main()
