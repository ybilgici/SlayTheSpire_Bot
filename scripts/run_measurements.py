"""Ölçüm boru hattı (A1 kart değerleri -> 11C HP modeli -> A6 planlayıcı), simülatör + heuristik ajan.

Sıra önemli:
  1. Heuristik run'lar (kart almadan) -> deste anlık görüntüleri, karşılaşma havuzu, teklif edilen kartlar
  2. card_values (Süleyman'ın aracı) + SimCardEvaluator -> kart değerleri
     --card-passes 2: yeni değerlerle tekrar run, daha gerçekçi destelerle ikinci ölçüm
  3. Kart değerleri AKTİF heuristik run'lar -> savaş başına HP kaybı CSV'si -> hp_loss -> HP modeli
     (kart almayan bir politikayla per_card eğimi tanımlanamaz; bu yüzden 2 önce)
  4. planner_grid + SimPlannerEvaluator (HP modeli + kart değerleri) -> planner.yaml

Çıktı: runs/measurements_<zaman>/{runs_*, card_values_*, hp_loss, planner}
--deploy: data/card_values.json, data/hp_loss_model.json, configs/planner.yaml'a kopyalar.
Sonra phase 1 başlangıçlarını yeniden toplayın: python scripts/collect_phase1.py

    python scripts/run_measurements.py --quick            # boru hattı denemesi (deploy etmeyin)
    python scripts/run_measurements.py --deploy           # tam ölçüm
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stsbot.experiments import card_values as cv          # noqa: E402
from stsbot.experiments import hp_loss, planner_grid      # noqa: E402
from stsbot.experiments import sim_adapters as sa         # noqa: E402
from stsbot.seeds import TrainingSeedSampler, load_fixed_seeds  # noqa: E402


def training_seeds(n: int, rng_seed: int, used: set) -> list:
    s, out = TrainingSeedSampler(rng_seed), []
    while len(out) < n:
        x = s.next()
        if x not in used:
            out.append(x)
            used.add(x)
    return out


def planner_seeds(n: int, start: int, used: set) -> list:
    """planner_grid [0, 100000) aralığında eğitim seed'i ister; val/test hariç."""
    fixed = load_fixed_seeds()
    excluded = set(fixed["validation"]) | set(fixed["test"]) | used
    out = [s for s in range(start, 100000) if s not in excluded][:n]
    if len(out) < n:
        raise ValueError("[0, 100000) içinde yeterli eğitim seed'i yok")
    used.update(out)
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def save_runs(out: Path, name: str, r: dict) -> None:
    d = out / name
    write_json(d / "decks.json", r["snapshots"])
    write_json(d / "encounters.json", r["encounters"])
    write_json(d / "offers.json", r["offers"])
    write_json(d / "runs.json", r["runs"])
    with open(d / "hp_combats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_seed", "category", "cards_taken", "hp_start", "hp_end"])
        w.writeheader()
        w.writerows(r["hp_rows"])
    rate = sum(x["act1_complete"] for x in r["runs"]) / max(1, len(r["runs"]))
    print(f"[{name}] {len(r['runs'])} run, act1_complete={rate:.3f}, {len(r['hp_rows'])} savaş", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-runs", type=int, default=300, help="kart ölçümü için deste/karşılaşma run'ları")
    ap.add_argument("--card-passes", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=300, help="kart başına eşleşmiş savaş sayısı")
    ap.add_argument("--hp-runs", type=int, default=1000, help="HP modeli için run sayısı")
    ap.add_argument("--planner-episodes", type=int, default=400, help="aday başına run (>=200)")
    ap.add_argument("--planner-seed-start", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--quick", action="store_true", help="küçük boyutlu deneme (deploy edilmez)")
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    a = ap.parse_args()
    if a.quick:
        if a.deploy:
            ap.error("--quick sonuçları deploy edilmez")
        a.snapshot_runs, a.card_passes, a.pairs, a.hp_runs, a.planner_episodes = 40, 1, 20, 150, 200
    out = a.output or ROOT / "runs" / time.strftime("measurements_%Y%m%d_%H%M%S")
    if out.exists():
        ap.error(f"{out} zaten var")
    out.mkdir(parents=True)
    write_json(out / "config.json", {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()})
    used: set = set()
    t0 = time.time()

    # 1-2: kart değerleri
    values = None
    for p in range(1, a.card_passes + 1):
        r = sa.collect_runs(training_seeds(a.snapshot_runs, a.seed + p, used), card_values=values)
        save_runs(out, f"runs_cards_{p}", r)
        cards = sa.candidate_cards(r["offers"])
        rd = out / f"runs_cards_{p}"
        rep = cv.run(sa.SimCardEvaluator(), cv.sample_contexts(r["snapshots"], r["encounters"], a.pairs, a.seed + 10 * p),
                     cards, out / f"card_values_{p}", scope="simulator-heuristic",
                     provenance=dict(adapter="stsbot.experiments.sim_adapters:create_card_evaluator", pass_=p,
                                     pairs=a.pairs, decks=str(rd / "decks.json"), encounters=str(rd / "encounters.json")))
        values = json.loads((out / f"card_values_{p}" / "card_values.json").read_text())
        top = sorted(values.items(), key=lambda kv: -kv[1])[:8]
        print(f"[card_values_{p}] {len(values)} kart, {sum(v > 0 for v in values.values())} pozitif; en iyi: "
              + ", ".join(f"{k}={v:.3f}" for k, v in top), flush=True)
    card_dir = out / f"card_values_{a.card_passes}"

    # 3: HP modeli (kart değerleri aktif)
    r = sa.collect_runs(training_seeds(a.hp_runs, a.seed + 100, used), card_values=values)
    save_runs(out, "runs_hp", r)
    rep = hp_loss.run(r["hp_rows"], out / "hp_loss")
    model = json.loads((out / "hp_loss" / "hp_loss_model.json").read_text())
    print("[hp_loss] " + ", ".join(f"{k}: {m['intercept']:.1f} + {m['per_card']:.2f}*kart" for k, m in model.items()),
          flush=True)

    # 4: planlayıcı
    seeds = planner_seeds(a.planner_episodes, a.planner_seed_start, used)
    rep = planner_grid.run(sa.SimPlannerEvaluator(planner_grid.validate_hp_model(model), values), seeds,
                           out / "planner", provenance=dict(adapter="stsbot.experiments.sim_adapters:create_planner",
                                                            hp_model=str(out / "hp_loss" / "hp_loss_model.json"),
                                                            card_values=str(card_dir / "card_values.json")))
    print(f"[planner] seçilen {rep['selected']}; oranlar: "
          + ", ".join(f"{g['boss_hp_frac']}/{g['relic_value']}={g['act1_complete_rate']:.3f}" for g in rep["grid"]),
          flush=True)
    print(f"bitti: {out} ({time.time() - t0:.0f} sn)")

    if a.deploy:
        shutil.copy(card_dir / "card_values.json", ROOT / "data" / "card_values.json")
        shutil.copy(out / "hp_loss" / "hp_loss_model.json", ROOT / "data" / "hp_loss_model.json")
        shutil.copy(out / "planner" / "planner.yaml", ROOT / "configs" / "planner.yaml")
        print("deploy edildi: data/card_values.json, data/hp_loss_model.json, configs/planner.yaml\n"
              "şimdi: python scripts/collect_phase1.py")


if __name__ == "__main__":
    main()
