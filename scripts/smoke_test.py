"""Kurulum + sim-env doğrulaması. Repo kökünden:   python scripts/smoke_test.py
Çıktı hem ekrana hem logs/ klasörüne yazılır.

1) Simülatör modülü ve yeni binding'ler yükleniyor mu
2) Oyunun kendi haritası + rota planlayıcının seçtiği rota
3) İlk savaşın BattleState'i, gözlem boyutu, maske
4) Random ve heuristik ajanla birkaç tam Act 1 + hız (adım/sn)
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from stsbot.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from stsbot.agents.random_agent import RandomAgent  # noqa: E402
from stsbot.env import StsAct1Env  # noqa: E402
from stsbot.game_driver import GameDriver  # noqa: E402
from stsbot.interfaces import OBS_DIM  # noqa: E402
from stsbot.rules import route_planner as rp  # noqa: E402
from stsbot.sim import sts  # noqa: E402

os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
log_path = os.path.join(ROOT, "logs", time.strftime("smoke_%Y%m%d_%H%M%S.log"))
log_file = open(log_path, "w")


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()


SEED = 12345

log("=== 1) Modül ===")
for name in ["BattleContext", "game_actions", "game_step", "game_info", "game_map", "game_copy"]:
    assert hasattr(sts, name), f"binding eksik: {name} (sts_lightspeed'i yeniden derleyin)"
log("binding'ler tamam")

log("\n=== 2) Oyunun haritası + rota ===")
d = GameDriver(SEED)
while sts.game_info(d.gc)["screen"] != "MAP_SCREEN":
    d.step_screen()
g = rp.from_game_map(sts.game_map(d.gc))
_, best, n = rp.choose_next_projected(g, None, d.gc.cur_hp, d.gc.max_hp, 0, rp.load_projected_params())
log(rp.render(g, best.path))
log(f"{n} yol, seçilen: elite={best.elites}, boss HP tahmini={best.boss_hp:.0f}")

log("\n=== 3) İlk savaş ===")
d.advance_to_battle()
bc, et = d.start_battle()
s = bc.state()
log(f"karşılaşma={s['encounter']} ({et}), hp={s['hp']}/{s['max_hp']}, enerji={s['energy']}")
log("el:", [c["name"] for c in s["hand"]])
log("düşmanlar:", [(e["name"], e["hp"], e["intent"], e["intent_damage"]) for e in s["enemies"]])
env = StsAct1Env(phase=2, fixed_seeds=[SEED])
obs, _ = env.reset()
log(f"gözlem boyutu={obs.shape[0]} (sözleşme {OBS_DIM}), geçerli aksiyon sayısı={int(env.action_masks().sum())}")

log("\n=== 4) Tam Act 1 ===")
for name in ["random", "heuristic"]:
    env = StsAct1Env(phase=2, rng_seed=1)
    agent = RandomAgent(0) if name == "random" else HeuristicAgent(env)
    t, steps, floors, done_cnt = time.time(), 0, [], 0
    for _ in range(20):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, done, _, info = env.step(agent.act(obs, env.action_masks()))
            steps += 1
        floors.append(info["floor_reached"])
        done_cnt += info["act1_complete"]
    log(f"{name}: 20 run, Act 1 tamamlanan {done_cnt}, ort. kat {np.mean(floors):.1f}, "
        f"{steps / (time.time() - t):.0f} adım/sn")

log(f"\nLog dosyası: {log_path}")
