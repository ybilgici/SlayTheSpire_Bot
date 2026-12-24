"""Savaş dışı ekranları kurallarla oynayan sürücü (faz 2 ve veri toplama).

Bütün aksiyonlar `trace`e kaydedilir; aynı seed + trace ile oyun birebir tekrar kurulabilir
(faz 1 başlangıçları ve replay_check bunu kullanır). Trace öğeleri:
    ("g", bits)            savaş dışı aksiyon
    ("B",)                 savaş başladı (BattleContext(gc))
    ("b", tür, i1, i2)     savaş aksiyonu
    ("E",)                 savaş bitti (bc.exit(gc))
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from stsbot import versions
from stsbot.rules import campfire, card_pick, events, neow, shop as shop_rules
from stsbot.rules import route_planner as rp
from stsbot.sim import sts

REWARD_CARD, REWARD_GOLD, REWARD_KEY, REWARD_POTION, REWARD_RELIC, REWARD_REMOVE, REWARD_SKIP = range(7)
STARTER_DECK_SIZE = 10
_WORST = ("ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE", "REGRET", "DOUBT", "INJURY",
          "PAIN", "PARASITE", "SHAME", "WRITHE", "DECAY", "CLUMSY", "NORMALITY", "STRIKE_RED", "DEFEND_RED")


def encounter_type(room: str) -> str:
    return {"ELITE": "elite", "BOSS": "boss"}.get(room, "normal")


class GameDriver:
    def __init__(self, seed: int, ascension: int = 0, planner_overrides: Optional[dict] = None,
                 hp_model: Optional[dict] = None, planner_config: Optional[dict] = None,
                 card_values: Optional[dict] = None, shop: Optional[bool] = None,
                 shop_order: Optional[tuple] = None):
        """planner_overrides: ProjectedParams alanlarının üstüne yazılacak değerler (sadece veri
        toplamada kalibrasyon için; normal kullanımda None).
        hp_model / planner_config: data/hp_loss_model.json ve configs/planner.yaml yerine
        kullanılacak değerler (ölçüm araçları için; normal kullanımda None -> dosyalar)."""
        self.seed = seed
        self.planner_overrides = planner_overrides or {}
        # Verilmeyen girdiler kural sürümünden (STSBOT_RULES, stsbot/versions.py) gelir.
        r = versions.rules()
        self.hp_model = hp_model if hp_model is not None else r["hp_model"]
        self.planner_config = planner_config if planner_config is not None else r["planner_config"]
        self.card_values = card_values if card_values is not None else r["card_values"]
        self.shop = r["shop"] if shop is None else shop
        self.shop_order = tuple(shop_order or (self.planner_config or {}).get("shop_order")
                                or shop_rules.DEFAULT_ORDER)
        self.offers: List[List[str]] = []           # görülen kart ödülü teklifleri (ölçümler için)
        self.gc = sts.GameContext(sts.CharacterClass.IRONCLAD, seed, ascension)
        self.trace: List[tuple] = []
        self.stats = {"elites": 0, "rests": 0, "smiths": 0, "fights": 0, "shop_buys": 0}
        self._graph: Optional[rp.MapGraph] = None
        self._opened_chest_floor = -1
        self._taken_card_floor = set()

    # ------------------------------------------------------------ yardımcılar
    def _do(self, bits: int) -> None:
        sts.game_step(self.gc, bits)
        self.trace.append(("g", int(bits)))

    @property
    def over(self) -> bool:
        return self.gc.outcome != sts.GameOutcome.UNDECIDED

    def deck_names(self) -> List[str]:
        return [n for n, _ in sts.game_info(self.gc)["deck"]]

    # ------------------------------------------------------------ ana döngü
    def advance_to_battle(self, stop_act: int = 2) -> bool:
        """Savaş ekranına kadar kurallarla ilerler. True: savaş başlamak üzere; False: oyun bitti
        ya da stop_act'e geçildi."""
        guard = 0
        while not self.over and self.gc.act < stop_act:
            if self.gc.screen_state == sts.ScreenState.BATTLE:
                return True
            self.step_screen()
            guard += 1
            if guard > 2000:
                raise RuntimeError(f"savaş dışı döngü takıldı (seed={self.seed})")
        return False

    def step_screen(self) -> None:
        info = sts.game_info(self.gc)
        acts = sts.game_actions(self.gc)
        if not acts:
            raise RuntimeError(f"aksiyon yok: {info['screen']} (seed={self.seed})")
        screen = info["screen"]
        handler = {
            "EVENT_SCREEN": self._event, "REWARDS": self._rewards, "CARD_SELECT": self._card_select,
            "MAP_SCREEN": self._map, "REST_ROOM": self._rest, "SHOP_ROOM": self._shop,
            "TREASURE_ROOM": self._treasure, "BOSS_RELIC_REWARDS": self._boss_relic,
        }.get(screen)
        bits = handler(info, acts) if handler else acts[-1][0]
        self._do(bits)

    # ------------------------------------------------------------ ekranlar
    def _event(self, info, acts):
        if info["event"] == "NEOW":
            opts = [f"{b}|{d}" for b, d in info["neow_options"]]
            want = neow.neow_choice(opts)
        else:
            want = events.event_choice(info["event"], [a[2] for a in acts], info["hp"], info["max_hp"])
        for bits, _, i1, _, _ in acts:
            if i1 == want:
                return bits
        return acts[-1][0]

    def _rewards(self, info, acts):
        by_type = {}
        for a in acts:
            by_type.setdefault(a[1], []).append(a)
        for t in (REWARD_GOLD, REWARD_RELIC):
            if t in by_type:
                return by_type[t][0][0]
        if REWARD_POTION in by_type and None in info["potions"]:
            return by_type[REWARD_POTION][0][0]
        if REWARD_CARD in by_type and info["floor"] not in self._taken_card_floor:
            self._taken_card_floor.add(info["floor"])
            offered = [n for n, _ in info["card_rewards"][0]]
            self.offers.append(offered)
            pick = card_pick.pick_card(offered, self.deck_names(), self.card_values)
            if pick is not None:
                for bits, _, i1, i2, _ in by_type[REWARD_CARD]:
                    if i1 == 0 and i2 == pick:
                        return bits
        return by_type[REWARD_SKIP][0][0] if REWARD_SKIP in by_type else acts[-1][0]

    def _card_select(self, info, acts):
        cards = info["cards"]
        names = [c[0] for c in cards]
        kind = info["select_type"]
        if kind == "UPGRADE":
            i = campfire.smith_target(names)
        elif kind in ("REMOVE", "TRANSFORM", "TRANSFORM_UPGRADE", "BONFIRE_SPIRITS"):
            i = min(range(len(names)), key=lambda k: (_WORST.index(names[k]) if names[k] in _WORST else len(_WORST),
                                                      card_pick.card_value(names[k], self.card_values)))
        elif kind in ("DUPLICATE", "OBTAIN"):
            i = max(range(len(names)), key=lambda k: card_pick.card_value(names[k], self.card_values))
        else:
            i = 0
        for bits, _, i1, _, _ in acts:
            if i1 == i:
                return bits
        return acts[0][0]

    def _map(self, info, acts):
        if info["map_y"] == 14:                                    # boss
            return acts[0][0]
        if self._graph is None:
            self._graph = rp.from_game_map(sts.game_map(self.gc))
        cur = None if info["map_y"] < 0 else (info["map_x"], info["map_y"])
        params = rp.load_projected_params(cards_added=max(0, len(info["deck"]) - STARTER_DECK_SIZE),
                                          hp_model=self.hp_model, planner=self.planner_config)
        for k, v in self.planner_overrides.items():
            setattr(params, k, v)
        fights = self.stats["fights"]
        try:
            nxt, _, _ = rp.choose_next_projected(self._graph, cur, info["hp"], info["max_hp"], fights, params)
        except (KeyError, ValueError):
            nxt = None
        for bits, _, i1, _, _ in acts:
            if nxt is not None and i1 == nxt[0]:
                return bits
        return acts[0][0]

    def _rest(self, info, acts):
        choice = campfire.campfire_choice(info["hp"], info["max_hp"])
        valid = {a[2]: a[0] for a in acts}
        if choice == "smith" and 1 in valid:
            self.stats["smiths"] += 1
            return valid[1]
        if 0 in valid:
            self.stats["rests"] += 1
            return valid[0]
        return acts[0][0]

    def _shop(self, info, acts):
        skip = next((bits for bits, t, *_ in acts if t == REWARD_SKIP), acts[-1][0])
        if not self.shop:
            return skip
        want = shop_rules.plan(info["gold"], [n for n, _ in info["deck"]],
                               sum(p is None for p in info["potions"]), info.get("shop_cards", []),
                               info.get("shop_relics", []), info.get("shop_potions", []),
                               info.get("remove_cost", -1), self.card_values, self.shop_order)
        kind_type = {"card": REWARD_CARD, "relic": REWARD_RELIC, "potion": REWARD_POTION, "remove": REWARD_REMOVE}
        if want is not None:
            for bits, t, i1, _, _ in acts:
                if t == kind_type[want[0]] and (want[0] == "remove" or i1 == want[1]):
                    self.stats["shop_buys"] += 1
                    return bits
        return skip

    def _treasure(self, info, acts):
        valid = {a[2]: a[0] for a in acts}
        if self._opened_chest_floor != info["floor"] and 0 in valid:
            self._opened_chest_floor = info["floor"]
            return valid[0]
        return valid.get(1, acts[-1][0])

    def _boss_relic(self, info, acts):
        return acts[-1][0]                                         # Act 1'de buraya gelinmez (boss sonrası episode biter)

    # ------------------------------------------------------------ savaş
    def start_battle(self):
        bc = sts.BattleContext(self.gc)
        self.trace.append(("B",))
        room = sts.game_info(self.gc)["room"]
        et = encounter_type(room)
        self.stats["fights"] += et == "normal"
        self.stats["elites"] += et == "elite"
        return bc, et

    def battle_step(self, bc, a: Tuple[int, int, int]) -> None:
        bc.step(*a)
        self.trace.append(("b",) + tuple(int(x) for x in a))

    def end_battle(self, bc) -> None:
        bc.exit(self.gc)
        self.trace.append(("E",))


def replay(seed: int, trace: List[tuple], ascension: int = 0):
    """Seed + trace'ten oyunu yeniden kurar. Dönüş: (gc, son açık BattleContext ya da None)."""
    gc = sts.GameContext(sts.CharacterClass.IRONCLAD, seed, ascension)
    bc = None
    for op in trace:
        k = op[0]
        if k == "g":
            sts.game_step(gc, op[1])
        elif k == "B":
            bc = sts.BattleContext(gc)
        elif k == "b":
            bc.step(op[1], op[2], op[3])
        elif k == "E":
            bc.exit(gc)
            bc = None
    return gc, bc
