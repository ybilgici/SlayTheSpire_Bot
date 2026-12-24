"""Ölçüm araçlarının simülatör adaptörleri (Yiğit, sim-env).

Süleyman'ın araçları (hp_loss, card_values, planner_grid) ölçümü yapar; bu dosya onlara gerçek
simülatörü ve heuristik ajanı bağlar. Hepsi sadece EĞİTİM seed'leri kullanır (val/test asla).

    collect_runs(...)           heuristik tam Act 1 run'ları -> HP kaybı satırları (hp_loss CSV formatı),
                                deste anlık görüntüleri, karşılaşma havuzu, görülen kart teklifleri
    SimCardEvaluator            card_values aracı: evaluate(context, added_card, seed) -> savaş ödülü
    create_card_evaluator()     card_values --factory için
    SimPlannerEvaluator         planner_grid aracı: evaluate(params, seed) -> {"act1_complete": 0/1}
    create_planner(hp_loss_model)  planner_grid --factory için

Hepsini sırayla çalıştıran: scripts/run_measurements.py
"""
from __future__ import annotations

from typing import Dict, List, Optional

from stsbot import vocab
from stsbot.actions import LAYOUT, build_mask
from stsbot.agents.heuristic_agent import HeuristicAgent
from stsbot.config import load_config
from stsbot.env import StsAct1Env
from stsbot.game_driver import STARTER_DECK_SIZE
from stsbot.reward import combat_reward
from stsbot.sim import sts
from stsbot.sim_state import to_battle_state

BURNING_BLOOD_HEAL = 6
BASIC_CARDS = {"STRIKE_RED", "DEFEND_RED", "BASH"}
_REWARD_CFG = load_config("configs/default.yaml")["reward"]


def hp_category(encounter_type: str, normal_index: int) -> str:
    """hp_loss kategorileri: Act 1'in ilk 3 normal savaşı easy pool, sonrası hard pool."""
    if encounter_type in ("elite", "boss"):
        return encounter_type
    return "normal_easy" if normal_index < 3 else "normal_hard"


# ------------------------------------------------------------------ tek savaş (env olmadan)
class _BattleView:
    """HeuristicAgent'ın beklediği env arayüzü (battle_state, bc, action_table), tek bir savaş için."""

    def __init__(self, bc):
        self.bc = bc

    def refresh(self):
        self._raw = self.bc.state()
        _, sel = to_battle_state(self._raw, "normal")
        self._mask, self._table = build_mask(self._raw, self.bc.actions(), sel, LAYOUT, self.bc.card_damage)
        return self._mask

    def battle_state(self):
        return self._raw

    def action_table(self):
        return dict(self._table)


def play_battle(bc, max_steps: int = 3000, agent_cls=HeuristicAgent) -> str:
    """Savaşı heuristik ajanla sonuna kadar oynar. Dönüş: bc.outcome (çıkmazda 'STUCK')."""
    view = _BattleView(bc)
    agent = agent_cls(view)
    for _ in range(max_steps):
        if bc.outcome != "UNDECIDED":
            return bc.outcome
        mask = view.refresh()
        if not mask.any():
            return "STUCK"
        bc.step(*view.action_table()[agent.act(None, mask)])
    return "STUCK"


# ------------------------------------------------------------------ run toplama
def collect_runs(seeds: List[int], card_values: Optional[dict] = None, hp_model: Optional[dict] = None,
                 planner_config: Optional[dict] = None, planner_overrides: Optional[dict] = None,
                 agent_cls=HeuristicAgent, driver_extra: Optional[dict] = None) -> dict:
    """Heuristik ajanla tam Act 1 run'ları. Dönüş:
    hp_rows   : hp_loss CSV satırları (episode_seed, category, cards_taken, hp_start, hp_end)
                hp_end = Burning Blood'dan ÖNCEKİ HP (brüt kayıp; planlayıcı iyileşmeyi ayrıca ekler),
                savaş içi iyileşme hp_start'ı aşarsa hp_start'a kırpılır.
    snapshots : her savaş başındaki deste (card_values aracının 'decks' girdisi)
    encounters: her savaşın karşılaşması (doğal sıklıkla; card_values aracının 'encounters' girdisi)
    offers    : görülen kart ödülü teklifleri
    runs      : run başına özet (act1_complete, kat)"""
    kwargs = dict(card_values=card_values, hp_model=hp_model, planner_config=planner_config,
                  planner_overrides=planner_overrides)
    dk = {k: v for k, v in kwargs.items() if v is not None}
    dk.update(driver_extra or {})
    env = StsAct1Env(phase=2, fixed_seeds=list(seeds), driver_kwargs=dk)
    agent = agent_cls(env)
    out = {"hp_rows": [], "snapshots": [], "encounters": [], "offers": [], "runs": []}
    for _ in range(len(seeds)):
        obs, _ = env.reset()
        normal_i, done, info = 0, False, {}
        while not done:
            gi = sts.game_info(env.driver.gc)
            deck = gi["deck"]
            start = dict(deck=[n for n, _ in deck], upgraded=[bool(u) for _, u in deck],
                         hp=gi["hp"], max_hp=gi["max_hp"], encounter=env._raw["encounter"])
            etype, seed = env._etype, env.driver.seed
            combat_done = False
            while not combat_done:
                obs, _, term, trunc, info = env.step(agent.act(obs, env.action_masks()))
                combat_done = bool(info.get("combat_end")) or term or trunc
            done = term or trunc
            if trunc or not info.get("combat_end"):
                break
            cat = hp_category(etype, normal_i)
            normal_i += etype == "normal"
            out["hp_rows"].append(dict(episode_seed=int(seed), category=cat,
                                       cards_taken=max(0, len(start["deck"]) - STARTER_DECK_SIZE),
                                       hp_start=info["hp_start"],
                                       hp_end=min(info["hp_start"], info["hp_end_before_heal"])))
            out["snapshots"].append({k: start[k] for k in ("deck", "upgraded", "hp", "max_hp")})
            out["encounters"].append(start["encounter"])
        out["offers"].extend(env.driver.offers)
        out["runs"].append(dict(episode_seed=int(env.driver.seed), act1_complete=int(bool(info.get("act1_complete"))),
                                floor=int(info.get("floor_reached", info.get("floor", 0)))))
    return out


def candidate_cards(offers: List[List[str]]) -> List[str]:
    """Run'larda teklif edilen kartlar (temel kartlar hariç), sabit sırada. Gözlem sözlüğünde olmayan
    kartlar (COMBUST, BRUTALITY: vocab'da yok, OTHER'a düşüyor) ölçülemez; değerleri 0 kalır (hiç alınmaz)."""
    return sorted({c for o in offers for c in o if c not in BASIC_CARDS and c in vocab.CARDS})


# ------------------------------------------------------------------ A1: kart değerleri
def _card(name: str, upgraded: bool = False):
    c = sts.Card(sts.CardId.__members__[name])
    if upgraded:
        c.upgrade()
    return c


class SimCardEvaluator:
    """card_values aracının adaptörü. Her çağrı sıfırdan bir oyun kurar: aynı seed, aynı deste/HP,
    aynı karşılaşma; tek fark eklenen kart. Savaşı heuristik ajan oynar; dönüş projenin savaş ödülü.
    Aynı seed ile savaş RNG'si aynı başlar (common random numbers); aksiyonlar ayrışınca RNG akışları
    da ayrışabilir (simülatör tek bir sıralı RNG kullanıyor), bu yüzden eşleşme kısmi.
    Relic'ler anlık görüntüden kurulmaz: sadece başlangıç relic'i (Burning Blood) vardır."""

    def __init__(self, agent_cls=HeuristicAgent):
        self.agent_cls = agent_cls

    def evaluate(self, context: dict, added_card: Optional[str], seed: int) -> float:
        snap = context["snapshot"]
        gc = sts.GameContext(sts.CharacterClass.IRONCLAD, int(seed), 0)
        for i in reversed(range(len(gc.deck))):
            gc.remove_card(i)
        ups = snap.get("upgraded") or [False] * len(snap["deck"])
        for name, up in zip(snap["deck"], ups):
            gc.obtain_card(_card(name, up))
        if added_card is not None:
            gc.obtain_card(_card(added_card))
        gc.max_hp = int(snap.get("max_hp", gc.max_hp))
        gc.cur_hp = min(int(snap.get("hp", gc.max_hp)), gc.max_hp)
        hp_start = gc.cur_hp
        bc = sts.BattleContext.from_encounter(gc, context["encounter"])
        outcome = play_battle(bc, agent_cls=self.agent_cls)
        won = outcome == "PLAYER_VICTORY"
        # from_encounter savaşında bc.exit(gc) kullanılamaz (oyun akışı yok); Burning Blood elle: +6.
        hp_end = min(gc.max_hp, bc.hp + BURNING_BLOOD_HEAL) if won else 0
        return combat_reward(won, hp_start, hp_end, gc.max_hp, _REWARD_CFG)


def create_card_evaluator() -> SimCardEvaluator:
    return SimCardEvaluator()


# ------------------------------------------------------------------ A6: planlayıcı
class SimPlannerEvaluator:
    """planner_grid aracının adaptörü: verilen planlayıcı parametreleri + ölçülmüş HP modeliyle bir
    heuristik tam Act 1 run'ı. Savaş politikası ve diğer kurallar sabit (kart değerleri dahil)."""

    def __init__(self, hp_loss_model: dict, card_values: Optional[dict] = None, agent_cls=HeuristicAgent,
                 driver_extra: Optional[dict] = None):
        self.hp_model, self.card_values = hp_loss_model, card_values
        self.agent_cls, self.driver_extra = agent_cls, driver_extra

    def evaluate(self, params: dict, seed: int) -> Dict[str, int]:
        r = collect_runs([int(seed)], card_values=self.card_values, hp_model=self.hp_model,
                         planner_config=dict(params), agent_cls=self.agent_cls, driver_extra=self.driver_extra)
        return {"act1_complete": r["runs"][0]["act1_complete"]}


def create_planner(hp_loss_model: dict) -> SimPlannerEvaluator:
    """planner_grid --factory için. Kart değerleri data/card_values.json'dan (yoksa skip)."""
    return SimPlannerEvaluator(hp_loss_model)
