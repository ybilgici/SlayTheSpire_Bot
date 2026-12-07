"""Faz 1 savaş başlangıçlarını toplar (Karar 1 + A5) -> data/phase1_starts.json.gz

Heuristik ajan + kurallar eğitim seed'leriyle (val/test hariç) tam Act 1 oynar; her savaşın
başlangıcı (seed + o ana kadarki aksiyon dizisi) kaydedilir. Hedef: ~20.000 başlangıç,
normal/elite/boss = 50/25/25. Boss başlangıcı sadece boss'a ulaşan run'lardan gelir; env faz 1'de
her kullanımda çekme destesini ve RNG'leri karıştırdığı için tekrar kullanılan başlangıç ezberlenmez.

Kalibrasyon (önce): heuristik ajanın gerçek HP kayıpları ölçülür ve SADECE bu toplama sırasında rota
planlayıcıya verilir (data/phase1_calibration.json). Aksi halde planlayıcı elite'leri çok ucuz sanıp
run'ların çoğunu erken öldürür ve boss başlangıcı çıkmaz. Asıl ölçüm (karar 11C) Süleyman'ın işi.

    python scripts/collect_phase1.py                    # varsayılan hedefler
    python scripts/collect_phase1.py --normal 200 --elite 100 --boss 50 --calib-runs 30   # hızlı deneme
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from stsbot.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from stsbot.config import ROOT  # noqa: E402
from stsbot.env import StsAct1Env  # noqa: E402
from stsbot.game_driver import GameDriver  # noqa: E402


class _Env(StsAct1Env):
    """Faz 2 env'i; GameDriver'a kalibrasyon parametrelerini geçirir."""
    overrides: dict = {}

    def reset(self, *, seed=None, options=None):
        gym_reset = super(StsAct1Env, self).reset  # gym.Env.reset
        gym_reset(seed=seed)
        while True:
            self.driver = GameDriver(self._next_seed(), planner_overrides=self.overrides)
            if self._start_next_battle():
                return self._obs(), {}


def play_run(env, agent):
    """Bir run oynar. Dönüş: (seed, trace, [(cut, tür, karşılaşma, hp_kaybı, kaçıncı normal savaş)])."""
    obs, _ = env.reset()
    starts, normal_i = [], 0
    cut, etype, enc = len(env.driver.trace) - 1, env._etype, env._raw["encounter"]
    while True:
        obs, r, term, trunc, info = env.step(agent.act(obs, env.action_masks()))
        if trunc:                                             # simülatör çıkmazı (çok nadir): run'ı bırak
            break
        if info.get("combat_end"):
            # brüt kayıp (Burning Blood'dan önce): planlayıcı iyileşmeyi ayrıca hesaplıyor
            starts.append((cut, etype, enc, info["hp_start"] - info["hp_end_before_heal"], normal_i))
            normal_i += etype == "normal"
            if term:
                break
            cut, etype, enc = len(env.driver.trace) - 1, env._etype, env._raw["encounter"]
    return env.driver.seed, list(env.driver.trace), starts


def calibrate(n_runs, rng_seed):
    env = _Env(phase=2, rng_seed=rng_seed)
    agent = HeuristicAgent(env)
    losses = defaultdict(list)
    for _ in range(n_runs):
        _, _, starts = play_run(env, agent)
        for _, et, _, lost, ni in starts:
            key = "elite" if et == "elite" else ("normal_easy" if ni < 3 else "normal_hard") if et == "normal" else None
            if key:
                losses[key].append(lost)
    cal = {k: float(np.mean(v)) for k, v in losses.items() if v}
    return {"loss_easy": cal.get("normal_easy", 3.0), "loss_hard": cal.get("normal_hard", 10.0),
            "loss_elite": cal.get("elite", 18.0)}, {k: len(v) for k, v in losses.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=int, default=10000)
    ap.add_argument("--elite", type=int, default=5000)
    ap.add_argument("--boss", type=int, default=5000)
    ap.add_argument("--calib-runs", type=int, default=300)
    ap.add_argument("--force-calib", action="store_true", help="HP modeli olsa da kalibrasyon yap")
    ap.add_argument("--max-runs", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=12345, help="eğitim seed örnekleyicisinin seed'i")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "phase1_starts.json.gz"))
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    if os.path.exists(os.path.join(ROOT, "data", "hp_loss_model.json")) and not args.force_calib:
        # ölçülmüş HP modeli var (scripts/run_measurements.py): planlayıcı onu kullanır, kalibrasyon yok
        overrides = {}
        print("data/hp_loss_model.json bulundu: kalibrasyon atlandı, planlayıcı ölçülmüş modeli kullanıyor")
    else:
        overrides, counts = calibrate(args.calib_runs, args.seed + 1)
        with open(os.path.join(ROOT, "data", "phase1_calibration.json"), "w") as f:
            json.dump({"overrides": overrides, "samples": counts, "calib_runs": args.calib_runs}, f, indent=1)
        print(f"kalibrasyon ({args.calib_runs} run): {overrides}")

    _Env.overrides = overrides
    env = _Env(phase=2, rng_seed=args.seed)
    agent = HeuristicAgent(env)
    target = {"normal": args.normal, "elite": args.elite, "boss": args.boss}
    have = {k: 0 for k in target}
    runs, starts_out = [], []
    n_runs = 0
    while any(have[k] < target[k] for k in target) and n_runs < args.max_runs:
        seed, trace, starts = play_run(env, agent)
        n_runs += 1
        keep = []
        for cut, et, enc, _, _ in starts:
            if have[et] < target[et]:
                keep.append((cut, et, enc))
                have[et] += 1
        if not keep:
            continue
        run_id = len(runs)
        runs.append({"seed": int(seed), "trace": [list(op) for op in trace[:max(c for c, _, _ in keep)]]})
        for cut, et, enc in keep:
            starts_out.append([run_id, cut, et, enc])
        if n_runs % 500 == 0:
            print(f"{n_runs} run, {have}, {time.time() - t0:.0f} sn", flush=True)

    with gzip.open(args.out, "wt") as f:
        json.dump({"runs": runs, "starts": starts_out, "calibration": overrides,
                   "meta": {"runs_played": n_runs, "have": have, "seed": args.seed}}, f)
    print(f"bitti: {n_runs} run oynandı, {len(runs)} run kaydedildi, başlangıçlar {have}, "
          f"{time.time() - t0:.0f} sn -> {args.out}")


if __name__ == "__main__":
    main()
