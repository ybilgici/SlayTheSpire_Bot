"""Bağımsız doğrulama (hile önleme 5). Kayıtlı episode'ları eğitim kodundan bağımsız olarak
simülatörde tekrar oynatır ve sonucun kayıtla aynı olduğunu kontrol eder.

Kayıt formatı (JSONL, satır başına bir episode; faz 2):
    {"seed": int, "trace": [[op, ...], ...], "result": {"outcome": str, "floor": int, "hp": int, "act": int}}
trace öğeleri stsbot/game_driver.py'de tanımlı ("g" savaş dışı, "B" savaş başı, "b" savaş aksiyonu, "E" savaş sonu).

    python replay_check.py runs/<koşu>/episodes.jsonl      # kayıtları doğrula
    python replay_check.py --selftest 20                   # heuristik ajanla 20 episode üret + doğrula
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stsbot.game_driver import replay  # noqa: E402


def result_of(gc) -> dict:
    return {"outcome": str(gc.outcome).split(".")[-1], "floor": gc.floor_num, "hp": gc.cur_hp, "act": gc.act}


def record(env) -> dict:
    """Biten bir faz 2 episode'unu kayda çevirir (env.driver'dan)."""
    return {"seed": int(env.driver.seed), "trace": [list(op) for op in env.driver.trace],
            "result": result_of(env.driver.gc)}


def check(rec: dict) -> bool:
    gc, _ = replay(rec["seed"], [tuple(op) for op in rec["trace"]])
    return result_of(gc) == rec["result"]


def selftest(n: int):
    from stsbot.agents.heuristic_agent import HeuristicAgent
    from stsbot.env import StsAct1Env
    env = StsAct1Env(phase=2, rng_seed=99)
    agent = HeuristicAgent(env)
    recs = []
    for _ in range(n):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, done, _, _ = env.step(agent.act(obs, env.action_masks()))
        recs.append(record(env))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--selftest", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        recs = selftest(args.selftest)
    else:
        with open(args.file) as f:
            recs = [json.loads(line) for line in f if line.strip()]
    bad = [i for i, r in enumerate(recs) if not check(r)]
    print(f"{len(recs) - len(bad)}/{len(recs)} episode birebir tekrarlandı")
    if bad:
        print("UYUŞMAYAN episode'lar:", bad[:20])
        sys.exit(1)


if __name__ == "__main__":
    main()
