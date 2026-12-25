"""PPO ve DQN'in sıfırdan, eşit bütçeyle, gerçek simülatörde karşılaştırması (5 eğitim seed'i).

Görev: faz 1 (tek savaş; data/phase1_starts.json.gz başlangıçları, savaş sonu ödülü). İkisi de aynı
gözlem (4.686), aynı 76 maskeli aksiyon, aynı ödül, aynı adım bütçesi. Gösterim (BC) kullanılmaz.

Değerlendirme (her EVAL_EVERY adımda, açgözlü politika):
  * sabit 200 faz-1 paneli: reset(seed=s), s = 910000..910199 -> savaş kazanma oranı, ortalama savaş ödülü
  * eğitim sonunda: 200 yeni oyun seed'inde tam Act 1 (faz 2) -> Act 1 tamamlama
Referanslar aynı panellerde: random ve heuristik (v2 öğretmen).

    python -m stsbot.experiments.method_comparison --steps 196608 --seeds 0 1 2 3 4 --output runs/methods
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from stsbot.agents.improved_heuristic_agent import ImprovedHeuristicAgent
from stsbot.env import StsAct1Env
from stsbot.seeds import load_fixed_seeds

ROOT = Path(__file__).resolve().parents[2]
# Ödül ablasyonu: sadece EĞİTİM ortamının ödülü değişir; değerlendirme metrikleri ödülden bağımsızdır
# (kazanma oranı, kazanılan savaşta kaybedilen HP, Act 1 tamamlama).
REWARDS = {
    "full": None,                                                          # Eq. 2 (varsayılan)
    "sparse": dict(win_base=1.0, hp_term=0.0, beta=0.0, loss=-1.0),        # sadece kazan/kaybet
    "linear": dict(win_base=1.0, hp_term=1.0, beta=0.0, loss=-2.0),        # karesel HP cezası yok
}
PANEL = list(range(910000, 910200))
EVAL_EVERY = 24576
AVG_COMBAT_STEPS = 30            # DQN epsilon takvimi için faz-1 episode sayısı tahmini (ölçüldü: ~28-32)


def act1_seeds(n=200, rng_seed=2026122301):
    fx = load_fixed_seeds()
    ex = set(fx["test"]) | set(fx["validation"])
    rng, out = random.Random(rng_seed), []
    while len(out) < n:
        x = rng.randrange(1, 2 ** 62)
        if x not in ex:
            out.append(x)
    return out


def _policy_fn(kind, model, env, rng):
    if kind == "random":
        return lambda o, m: int(rng.choice(np.flatnonzero(m)))
    if kind == "heuristic":
        ag = ImprovedHeuristicAgent(env)
        return ag.act
    if kind == "dqn":
        return lambda o, m: int(model.act(o, m))
    return lambda o, m: int(model.predict(o, action_masks=m, deterministic=True)[0])


def eval_panel(kind, model=None):
    env = StsAct1Env(phase=1, rng_seed=0, strict=True)
    rng = np.random.default_rng(0)
    pol = _policy_fn(kind, model, env, rng)
    wins, rewards, hp_lost = 0, [], []
    for s in PANEL:
        obs, _ = env.reset(seed=s)
        done, tot, info = False, 0.0, {}
        while not done:
            obs, r, t, tr, info = env.step(pol(obs, env.action_masks()))
            tot += r
            done = t or tr
        wins += int(bool(info.get("won")))
        rewards.append(tot)
        if info.get("won"):
            hp_lost.append(max(0, info["hp_start"] - info["hp_end_before_heal"]))
    env.close()
    return dict(win_rate=wins / len(PANEL), mean_reward=float(np.mean(rewards)),
                hp_lost_per_win=float(np.mean(hp_lost)) if hp_lost else float("nan"))


def eval_act1(kind, model=None, seeds=None):
    seeds = seeds or act1_seeds()
    rng, k = np.random.default_rng(0), 0
    for sd in seeds:
        env = StsAct1Env(phase=2, fixed_seeds=[sd], strict=True)
        pol = _policy_fn(kind, model, env, rng)
        obs, _ = env.reset()
        done, info = False, {}
        while not done:
            obs, _, t, tr, info = env.step(pol(obs, env.action_masks()))
            done = t or tr
        k += int(bool(info.get("act1_complete")))
        env.close()
    return k / len(seeds)


def train_one(algo, seed, steps, out: Path, n_envs=2, reward="full"):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stsbot.dqn import DQNAgent, DQNConfig
    torch.set_num_threads(1)
    cfg = yaml.safe_load((ROOT / "configs" / f"{algo}.yaml").read_text())
    out.mkdir(parents=True, exist_ok=True)
    curve, t0 = [], time.time()
    from stsbot.config import load_config
    train_cfg = load_config("configs/default.yaml")
    if REWARDS[reward]:
        train_cfg = dict(train_cfg, reward=dict(train_cfg["reward"], **REWARDS[reward]))
    mk = lambda i: StsAct1Env(phase=1, rng_seed=1000 * seed + i, strict=True, cfg=train_cfg)
    if algo == "ppo":
        env = SubprocVecEnv([partial(mk, i) for i in range(n_envs)], start_method="fork")
        keys = ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range",
                "ent_coef", "vf_coef", "max_grad_norm")
        model = MaskablePPO("MlpPolicy", env, seed=seed, device="cpu",
                            policy_kwargs=dict(net_arch=dict(pi=cfg["net_arch"], vf=cfg["net_arch"])),
                            **{k: cfg[k] for k in keys})
        curve.append(dict(steps=0, **eval_panel("ppo", model)))
        while model.num_timesteps < steps:
            model.learn(total_timesteps=EVAL_EVERY, reset_num_timesteps=False)
            curve.append(dict(steps=int(model.num_timesteps), **eval_panel("ppo", model)))
            print(algo, seed, curve[-1], round(time.time() - t0), flush=True)
        model.save(out / "final_model.zip")
        env.close()
    else:
        env = mk(0)
        keys = set(DQNConfig.__dataclass_fields__)
        core = {k: v for k, v in cfg.items() if k in keys}
        core.update(obs_dim=int(env.observation_space.shape[0]), n_actions=int(env.action_space.n),
                    hidden_sizes=tuple(cfg["hidden_sizes"]), phase1_episodes=steps // AVG_COMBAT_STEPS)
        model = DQNAgent(DQNConfig(**core), seed=seed)
        curve.append(dict(steps=0, epsilon=model.epsilon, **eval_panel("dqn", model)))
        obs, _ = env.reset(seed=seed)
        while model.env_steps < steps:
            mask = env.action_masks()
            a = model.choose_action(obs, mask)
            nxt, r, term, trunc, info = env.step(a)
            model.remember(obs, a, r, nxt, term, trunc, mask, env.action_masks(),
                           combat_won=bool(info["won"]) if info.get("combat_end") else None)
            if model.env_steps % cfg["train_freq"] == 0:
                for _ in range(cfg["gradient_steps"]):
                    model.learn()
            obs = nxt
            if term or trunc:
                model.end_episode()
                obs, _ = env.reset()
            if model.env_steps % EVAL_EVERY == 0:
                curve.append(dict(steps=int(model.env_steps), epsilon=model.epsilon, **eval_panel("dqn", model)))
                print(algo, seed, curve[-1], round(time.time() - t0), flush=True)
        model.save(out / "final_model.pt")
        env.close()
    final = dict(algo=algo, reward=reward, seed=seed, steps=steps, train_seconds=round(time.time() - t0),
                 final_panel=curve[-1], act1_complete=eval_act1(algo, model))
    with open(out / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for c in curve for k in c}))
        w.writeheader()
        w.writerows(curve)
    (out / "final.json").write_text(json.dumps(final, indent=1))
    print("FINAL", json.dumps(final), flush=True)
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=196608)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--algos", nargs="+", default=["ppo", "dqn"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--references", action="store_true", help="random ve heuristik referanslarını da ölç")
    ap.add_argument("--reward", choices=sorted(REWARDS), default="full", help="eğitim ödülü (ablasyon)")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.references:
        ref = {k: dict(**eval_panel(k), act1_complete=eval_act1(k)) for k in ("random", "heuristic")}
        (a.output / "references.json").write_text(json.dumps(ref, indent=1))
        print("REF", json.dumps(ref), flush=True)
    for algo in a.algos:
        for s in a.seeds:
            if (a.output / f"{algo}_seed{s}" / "final.json").exists():
                continue
            train_one(algo, s, a.steps, a.output / f"{algo}_seed{s}", reward=a.reward)


if __name__ == "__main__":
    main()
