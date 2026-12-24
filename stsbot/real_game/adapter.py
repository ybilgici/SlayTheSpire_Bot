"""Sim-to-real köprüsü (Adım 3b). CommunicationMod JSON'u -> simülatörün bc.state() formatı -> BattleState,
gözlem ve maske; aksiyon indeksi -> CommunicationMod komutu; savaş dışı ekranlar -> kurallarla komut.

Simülatörle AYNI yol kullanılır: sim_state.to_battle_state, observation.build_observation, actions.build_mask.
Bu dosya sadece gerçek oyunun JSON'unu simülatörün dict'ine çevirir; böylece model iki tarafta aynı girdiyi görür.

Hile önleme: çekme destesi sadece sayım olarak girer (observation.py), priv yok. Simülatörde maskeli iksirler
(Entropic Brew, Stance Potion, Bottled Miracle, Fairy) burada da maskelidir.

Simülatörsüz çalışır (Windows'ta sts_lightspeed derlemeye gerek yok).

Arayüz:
    a = Adapter(policy)                 # policy: policy_io.load_policy(...)
    a.observe(msg) -> (obs, mask, table) | None      savaş ve karar bekleniyorsa
    a.command(action, table) -> str
    a.decide(msg) -> str | None          her durum için tek komut (savaş + savaş dışı); None = bot durmalı
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from stsbot.actions import LAYOUT, build_mask
from stsbot.observation import build_observation
from stsbot.real_game import ids
from stsbot import versions
from stsbot.rules import campfire, card_pick, events, neow, shop as shop_rules
from stsbot.rules import route_planner as rp
from stsbot.sim_state import to_battle_state

STARTER_DECK_SIZE = 10
MASKED_POTIONS = {"ENTROPIC_BREW", "STANCE_POTION", "BOTTLED_MIRACLE", "FAIRY_POTION"}
ATTACK_INTENTS = {"ATTACK", "ATTACK_BUFF", "ATTACK_DEBUFF", "ATTACK_DEFEND"}
ROOM_TYPE = {"MonsterRoom": "normal", "MonsterRoomElite": "elite", "MonsterRoomBoss": "boss"}
SELECT_SCREENS = {"HAND_SELECT", "GRID", "CARD_REWARD"}
_WORST = ("ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE", "REGRET", "DOUBT", "INJURY",
          "PAIN", "PARASITE", "SHAME", "WRITHE", "DECAY", "CLUMSY", "NORMALITY", "STRIKE_RED", "DEFEND_RED")

# Oyunun canavar ID'si -> sts_lightspeed MonsterId (Act 1 ve sık görülenler; gerisi OTHER)
MONSTER = {
    "JawWorm": "JAW_WORM", "Cultist": "CULTIST", "AcidSlime_L": "ACID_SLIME_L", "AcidSlime_M": "ACID_SLIME_M",
    "AcidSlime_S": "ACID_SLIME_S", "SpikeSlime_L": "SPIKE_SLIME_L", "SpikeSlime_M": "SPIKE_SLIME_M",
    "SpikeSlime_S": "SPIKE_SLIME_S", "FuzzyLouseNormal": "RED_LOUSE", "FuzzyLouseDefensive": "GREEN_LOUSE",
    "Looter": "LOOTER", "FungiBeast": "FUNGI_BEAST", "SlaverBlue": "BLUE_SLAVER", "SlaverRed": "RED_SLAVER",
    "GremlinFat": "FAT_GREMLIN", "GremlinThief": "SNEAKY_GREMLIN", "GremlinTsundere": "SHIELD_GREMLIN",
    "GremlinWarrior": "MAD_GREMLIN", "GremlinWizard": "GREMLIN_WIZARD", "GremlinNob": "GREMLIN_NOB",
    "Lagavulin": "LAGAVULIN", "Sentry": "SENTRY", "Hexaghost": "HEXAGHOST", "SlimeBoss": "SLIME_BOSS",
    "TheGuardian": "THE_GUARDIAN", "Mugger": "MUGGER", "Byrd": "BYRD", "Chosen": "CHOSEN",
    "Centurion": "CENTURION", "Healer": "MYSTIC", "Snecko": "SNECKO", "SphericGuardian": "SPHERIC_GUARDIAN",
    "Shelled Parasite": "SHELLED_PARASITE", "BookOfStabbing": "BOOK_OF_STABBING",
    "GremlinLeader": "GREMLIN_LEADER", "Taskmaster": "TASKMASTER", "BronzeAutomaton": "BRONZE_AUTOMATON",
    "BronzeOrb": "BRONZE_ORB", "Champ": "THE_CHAMP", "TheCollector": "THE_COLLECTOR", "TorchHead": "TORCH_HEAD",
}

# Oyunun power ID'si -> sts_lightspeed PlayerStatus / MonsterStatus (vocab.PLAYER_STATUSES / MONSTER_STATUSES)
PLAYER_POWER = {
    "Strength": "STRENGTH", "Dexterity": "DEXTERITY", "Vulnerable": "VULNERABLE", "Weakened": "WEAK",
    "Frail": "FRAIL", "Artifact": "ARTIFACT", "Plated Armor": "PLATED_ARMOR", "Metallicize": "METALLICIZE",
    "Ritual": "RITUAL", "Thorns": "THORNS", "Regeneration": "REGEN", "Rage": "RAGE", "Barricade": "BARRICADE",
    "Demon Form": "DEMON_FORM", "Feel No Pain": "FEEL_NO_PAIN", "Dark Embrace": "DARK_EMBRACE",
    "Corruption": "CORRUPTION", "Combust": "COMBUST", "Evolve": "EVOLVE", "Fire Breathing": "FIRE_BREATHING",
    "Flame Barrier": "FLAME_BARRIER", "Juggernaut": "JUGGERNAUT", "Rupture": "RUPTURE", "Brutality": "BRUTALITY",
    "Double Tap": "DOUBLE_TAP", "No Draw": "NO_DRAW", "Draw Reduction": "DRAW_REDUCTION", "Hex": "HEX",
    "Confusion": "CONFUSED", "Entangled": "ENTANGLED", "Flex": "LOSE_STRENGTH", "DexLoss": "LOSE_DEXTERITY",
    "Intangible": "INTANGIBLE", "IntangiblePlayer": "INTANGIBLE", "Buffer": "BUFFER",
    "Next Turn Block": "NEXT_TURN_BLOCK", "Energized": "ENERGIZED", "EnergizedBlue": "ENERGIZED",
    "Draw Card": "DRAW_CARD_NEXT_TURN", "Vigor": "VIGOR", "Pen Nib": "PEN_NIB", "Double Damage": "DOUBLE_DAMAGE",
    "Blur": "BLUR", "Thousand Cuts": "THOUSAND_CUTS", "Panache": "PANACHE", "Sadistic": "SADISTIC",
    "Magnetism": "MAGNETISM", "Mayhem": "MAYHEM", "TheBomb": "THE_BOMB", "Amplify": "AMPLIFY",
    "DuplicationPower": "DUPLICATION", "Wraith Form v2": "WRAITH_FORM", "Noxious Fumes": "NOXIOUS_FUMES",
    "Envenom": "ENVENOM", "Infinite Blades": "INFINITE_BLADES", "After Image": "AFTER_IMAGE",
    "Accuracy": "ACCURACY", "Tools Of The Trade": "TOOLS_OF_THE_TRADE", "Equilibrium": "EQUILIBRIUM",
    "Phantasmal": "PHANTASMAL", "Constricted": "CONSTRICTED", "Surrounded": "SURROUNDED",
    "Focus": "FOCUS", "Fasting": "FASTING", "Wave of the Hand": "WAVE_OF_THE_HAND", "Echo Form": "ECHO_FORM",
    "Burst": "BURST", "Collect": "COLLECT", "Rebound": "REBOUND", "Static Discharge": "STATIC_DISCHARGE",
    "Electro": "ELECTRO", "Hello World": "HELLO_WORLD", "Creative AI": "CREATIVE_AI", "Loop": "LOOP",
}
MONSTER_POWER = {
    "Strength": "STRENGTH", "Vulnerable": "VULNERABLE", "Weakened": "WEAK", "Artifact": "ARTIFACT",
    "Plated Armor": "PLATED_ARMOR", "Metallicize": "METALLICIZE", "Ritual": "RITUAL", "Curl Up": "CURL_UP",
    "Angry": "ANGRY", "Anger": "ENRAGE", "Mode Shift": "MODE_SHIFT", "Sharp Hide": "SHARP_HIDE",
    "Spore Cloud": "SPORE_CLOUD", "Thievery": "THIEVERY", "Thorns": "THORNS", "Regenerate": "REGEN",
    "Shackled": "SHACKLED", "Minion": "MINION", "Malleable": "MALLEABLE", "Painful Stabs": "PAINFUL_STABS",
    "Invincible": "INVINCIBLE", "Fading": "FADING", "Slow": "SLOW", "Time Warp": "TIME_WARP",
    "Curiosity": "CURIOSITY", "Generic Strength Up Power": "GENERIC_STRENGTH_UP", "Intangible": "INTANGIBLE",
    "Poison": "POISON", "Lockon": "LOCK_ON", "Choked": "CHOKED", "Flight": "FLIGHT", "Barricade": "BARRICADE",
    "Reactive": "REACTIVE", "Shifting": "SHIFTING", "Stasis": "STASIS", "Regrow": "REGROW",
    "BeatOfDeath": "BEAT_OF_DEATH", "Corpse Explosion": "CORPSE_EXPLOSION", "Mark": "MARK",
}

# Neow seçenek metni -> neow.py'nin BONUS anahtarı (İngilizce oyun metni, küçük harfle aranır)
NEOW_BONUS = [
    ("remove 2", "REMOVE_TWO"), ("remove two", "REMOVE_TWO"), ("remove a card", "REMOVE_CARD"),
    ("upgrade a card", "UPGRADE_CARD"), ("max hp", "TEN_PERCENT_HP_BONUS"),
    ("common relic", "RANDOM_COMMON_RELIC"), ("potion", "THREE_SMALL_POTIONS"),
    ("transform 2", "TRANSFORM_TWO_CARDS"), ("transform two", "TRANSFORM_TWO_CARDS"),
    ("transform a card", "TRANSFORM_CARD"), ("250 gold", "TWO_FIFTY_GOLD"), ("100 gold", "HUNDRED_GOLD"),
    ("1 hp", "THREE_ENEMY_KILL"), ("rare card", "ONE_RANDOM_RARE_CARD"), ("colorless", "RANDOM_COLORLESS"),
    ("choose a card", "THREE_CARDS"), ("boss relic", "BOSS_RELIC"),
]


def canon_card(c: dict) -> str:
    return ids.CARD.get(c.get("id", ""), "OTHER")


def _real_potion(p: dict) -> Optional[str]:
    if p.get("id") == "Potion Slot":
        return None
    return ids.POTION.get(p.get("id", ""), "OTHER")


def _alive(m: dict) -> bool:
    return not m.get("is_gone", False) and not m.get("half_dead", False) and m.get("current_hp", 0) > 0


def _powers(powers: List[dict], table: Dict[str, str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for p in powers:
        k = table.get(p.get("id", ""))
        if k:
            out[k] = int(p.get("amount", 1)) or 1
    return out


def neow_key(label: str) -> str:
    t = label.lower()
    bonus = next((k for pat, k in NEOW_BONUS if pat in t), "OTHER")
    if bonus == "BOSS_RELIC":
        return "BOSS_RELIC|NONE"
    drawback = "NONE"
    if bonus == "THREE_ENEMY_KILL":
        return "THREE_ENEMY_KILL|NONE"
    if "lose" in t or "curse" in t or "damage" in t:
        drawback = "DRAWBACK"
    return f"{bonus}|{drawback}"


# ---------------------------------------------------------------- savaş: JSON -> simülatör dict'i
def sim_state(gs: dict) -> Tuple[dict, List[Tuple[int, int, int]], Dict[Tuple[int, int, int], dict]]:
    """CommunicationMod game_state -> (bc.state() formatında dict, geçerli aksiyonlar, aksiyon -> komut bilgisi)."""
    cs = gs["combat_state"]
    p = cs["player"]
    hand = [dict(name=canon_card(c), cost=int(c.get("cost", 0)), upgraded=c.get("upgrades", 0) > 0,
                 playable=bool(c.get("is_playable")), needs_target=bool(c.get("has_target")))
            for c in cs["hand"]]
    enemies = []
    for m in cs["monsters"]:
        alive = _alive(m)
        intent = m.get("intent", "UNKNOWN") if alive else "NONE"
        attacking = alive and intent in ATTACK_INTENTS
        dmg = max(0, int(m.get("move_adjusted_damage", 0))) if attacking else 0
        hits = int(m.get("move_hits", 1) or 1) if attacking else 0
        enemies.append(dict(name=MONSTER.get(m.get("id", ""), "OTHER"), hp=int(m.get("current_hp", 0)),
                            max_hp=int(m.get("max_hp", 1)), block=int(m.get("block", 0)), alive=alive,
                            intent=intent, intent_damage=dmg, intent_hits=hits,
                            statuses=_powers(m.get("powers", []), MONSTER_POWER)))
    potions = [_real_potion(x) for x in gs.get("potions", [])]
    s = dict(hp=int(p["current_hp"]), max_hp=int(p["max_hp"]), block=int(p.get("block", 0)),
             energy=int(p.get("energy", 0)), turn=int(cs.get("turn", 1)), floor=int(gs.get("floor", 0)),
             player_statuses=_powers(p.get("powers", []), PLAYER_POWER), hand=hand,
             draw_pile=[canon_card(c) for c in cs.get("draw_pile", [])],
             discard_pile=[canon_card(c) for c in cs.get("discard_pile", [])],
             exhaust_pile=[canon_card(c) for c in cs.get("exhaust_pile", [])],
             enemies=enemies, relics={ids.RELIC.get(r["id"], "OTHER"): int(r.get("counter", -1))
                                      for r in gs.get("relics", [])},
             potions=potions, input_state="PLAYER_NORMAL", select_options=[])

    acts: List[Tuple[int, int, int]] = []
    info: Dict[Tuple[int, int, int], dict] = {}
    screen = gs.get("screen_type", "NONE")
    cmds = set(gs.get("_available_commands", []))
    if screen in SELECT_SCREENS and "choose" in cmds:
        ss = gs.get("screen_state", {})
        cards = ss.get("hand") if screen == "HAND_SELECT" else ss.get("cards", [])
        s["input_state"] = "CARD_SELECT"
        for k, c in enumerate(cards or []):
            a = (2, k, 0)
            s["select_options"].append(dict(name=canon_card(c), upgraded=c.get("upgrades", 0) > 0,
                                            cost=int(c.get("cost", 0)), action=a))
            acts.append(a)
            info[a] = dict(cmd=f"choose {k}")
        return s, acts, info

    targets = [j for j, m in enumerate(cs["monsters"]) if _alive(m)]
    if "play" in cmds:
        for i, c in enumerate(cs["hand"]):
            if not c.get("is_playable"):
                continue
            card_arg = i + 1 if i < 9 else 0                      # CommunicationMod: 1 tabanlı, 10. kart = 0
            for j in (targets if c.get("has_target") else [0]):
                a = (0, i, j)
                acts.append(a)
                info[a] = dict(cmd=f"play {card_arg} {j}" if c.get("has_target") else f"play {card_arg}")
    if "potion" in cmds:
        for k, x in enumerate(gs.get("potions", [])):
            name = _real_potion(x)
            if name is None or name in MASKED_POTIONS or not x.get("can_use"):
                continue
            for j in (targets if x.get("requires_target") else [0]):
                a = (1, k, j)
                acts.append(a)
                info[a] = dict(cmd=f"potion use {k} {j}" if x.get("requires_target") else f"potion use {k}")
    if "end" in cmds:
        acts.append((4, 0, 0))
        info[(4, 0, 0)] = dict(cmd="end")
    return s, acts, info


def in_combat(gs: dict) -> bool:
    return gs.get("room_phase") == "COMBAT" and gs.get("combat_state") is not None


def intents_pending(gs: dict) -> bool:
    """Savaşın ilk durumunda niyetler henüz atanmamış olabilir (DEBUG). Bir sonraki durumu beklemek gerekir."""
    return any(_alive(m) and m.get("intent") == "DEBUG" for m in gs["combat_state"]["monsters"])


# ---------------------------------------------------------------- adaptör
class Adapter:
    def __init__(self, policy, card_values: Optional[dict] = None, planner: Optional[dict] = None,
                 hp_model: Optional[dict] = None, version: str = "v2"):
        """version: savaş dışı kural sürümü (stsbot/versions.py). Verilen tablolar sürümünkinin üstüne yazar."""
        self.policy = policy
        r = versions.rules(version)
        self.version = version
        self.card_values = card_values if card_values is not None else r["card_values"]
        self.planner = planner if planner is not None else r["planner_config"]
        self.hp_model = hp_model if hp_model is not None else r["hp_model"]
        self.shop = r["shop"]
        self.shop_order = tuple((self.planner or {}).get("shop_order") or shop_rules.DEFAULT_ORDER)
        self._shop_done = set()
        self.fights_done = 0
        self._combat_floor = -1
        self._card_floor = set()
        self._graph = None
        self._graph_act = None
        self.result: Optional[str] = None

    # ---------- savaş
    def observe(self, msg: dict):
        gs = dict(msg["game_state"])
        gs["_available_commands"] = msg.get("available_commands", [])
        s, acts, info = sim_state(gs)
        if not acts:
            return None
        etype = ROOM_TYPE.get(gs.get("room_type", ""), "normal")
        bs, sel_acts = to_battle_state(s, etype)
        mask, table = build_mask(s, acts, sel_acts, LAYOUT, None)
        if not mask.any():
            return None
        obs = build_observation(bs)
        return obs, mask, {k: info[v]["cmd"] for k, v in table.items()}

    def command(self, action: int, table: Dict[int, str]) -> str:
        return table[int(action)]

    # ---------- tek giriş noktası
    def decide(self, msg: dict) -> Optional[str]:
        cmds = msg.get("available_commands", [])
        if not msg.get("in_game"):
            return "start ironclad 0" if "start" in cmds else "state"
        gs = msg["game_state"]
        screen = gs.get("screen_type", "NONE")
        if gs.get("act", 1) >= 2 or screen == "BOSS_REWARD" or (screen == "CHEST" and
                                                                gs.get("screen_state", {}).get("chest_type") == "BossChest"):
            self.result = "ACT1_COMPLETE"
            return None
        if screen == "GAME_OVER":
            self.result = "DIED"
            return None
        if self._confirm_needed(gs, cmds):
            return "confirm"
        if in_combat(gs):
            if gs["floor"] != self._combat_floor:
                self._combat_floor = gs["floor"]
                if gs.get("room_type") == "MonsterRoom":
                    self.fights_done += 1
            if screen == "NONE" and intents_pending(gs):
                return "wait 30"
            o = self.observe(msg)
            if o is None:
                return "wait 30"
            obs, mask, table = o
            return self.command(self.policy.act(obs, mask), table)
        return self.noncombat(msg)

    @staticmethod
    def _confirm_needed(gs: dict, cmds: List[str]) -> bool:
        if "confirm" not in cmds:
            return False
        if "choose" not in cmds:
            return True
        ss = gs.get("screen_state", {})
        need = ss.get("max_cards") or ss.get("num_cards") or 1
        chosen = ss.get("selected") or ss.get("selected_cards") or []
        return len(chosen) >= need

    # ---------- savaş dışı (simülatördeki game_driver ile aynı kurallar)
    def noncombat(self, msg: dict) -> str:
        cmds = msg.get("available_commands", [])
        gs = msg["game_state"]
        screen = gs.get("screen_type", "NONE")
        ss = gs.get("screen_state", {}) or {}
        hp, max_hp = gs.get("current_hp", 1), gs.get("max_hp", 1)
        deck = [canon_card(c) for c in gs.get("deck", [])]
        h = {"EVENT": self._event, "MAP": self._map, "COMBAT_REWARD": self._rewards, "CARD_REWARD": self._card_reward,
             "REST": self._rest, "GRID": self._grid, "HAND_SELECT": self._grid, "CHEST": self._chest,
             "SHOP_ROOM": self._shop_room, "SHOP_SCREEN": self._shop_screen}.get(screen)
        if h is not None:
            c = h(gs, ss, cmds, hp, max_hp, deck)
            if c:
                return c
        for fallback in ("proceed", "confirm", "leave", "skip", "return"):
            if fallback in cmds:
                return fallback
        return "wait 30"

    def _event(self, gs, ss, cmds, hp, max_hp, deck):
        if "choose" not in cmds:
            return None
        opts = [o for o in ss.get("options", []) if not o.get("disabled")]
        if not opts:
            return None
        if len(opts) == 1:
            return f"choose {opts[0].get('choice_index', 0)}"
        all_opts = ss.get("options", [])
        if ss.get("event_id") == "Neow Event":
            keys = [neow_key(o.get("label", "")) for o in all_opts]
            want = neow.neow_choice(keys)
        else:
            valid = [i for i, o in enumerate(all_opts) if not o.get("disabled")]
            want = events.event_choice(ss.get("event_id", ""), valid, hp, max_hp)
        o = all_opts[want] if want < len(all_opts) and not all_opts[want].get("disabled") else opts[-1]
        return f"choose {o.get('choice_index', 0)}"

    def _map(self, gs, ss, cmds, hp, max_hp, deck):
        if "choose" not in cmds:
            return None
        nxt = ss.get("next_nodes", [])
        if ss.get("boss_available") or not nxt:
            return "choose 0"
        if self._graph is None or self._graph_act != gs.get("act"):
            self._graph, self._graph_act = graph_from_comm(gs["map"]), gs.get("act")
        cur = ss.get("current_node", {})
        cur = None if not ss.get("first_node_chosen") or cur.get("y", -1) < 0 else (cur["x"], cur["y"])
        params = rp.load_projected_params(cards_added=max(0, len(deck) - STARTER_DECK_SIZE),
                                          hp_model=self.hp_model, planner=self.planner)
        try:
            want, _, _ = rp.choose_next_projected(self._graph, cur, hp, max_hp, self.fights_done, params)
        except (KeyError, ValueError):
            want = None
        for k, n in enumerate(nxt):
            if want is not None and (n["x"], n["y"]) == tuple(want):
                return f"choose {k}"
        return "choose 0"

    def _rewards(self, gs, ss, cmds, hp, max_hp, deck):
        if "choose" not in cmds:
            return None
        rewards = ss.get("rewards", [])
        free_slot = any(x.get("id") == "Potion Slot" for x in gs.get("potions", []))
        for want in ("GOLD", "STOLEN_GOLD", "RELIC"):
            for k, r in enumerate(rewards):
                if r.get("reward_type") == want:
                    return f"choose {k}"
        for k, r in enumerate(rewards):
            if r.get("reward_type") == "POTION" and free_slot:
                return f"choose {k}"
        for k, r in enumerate(rewards):
            if r.get("reward_type") == "CARD" and gs.get("floor") not in self._card_floor:
                self._card_floor.add(gs.get("floor"))
                return f"choose {k}"
        return "proceed" if "proceed" in cmds else None

    def _card_reward(self, gs, ss, cmds, hp, max_hp, deck):
        offered = [canon_card(c) for c in ss.get("cards", [])]
        pick = card_pick.pick_card(offered, deck, self.card_values) if "choose" in cmds else None
        if pick is not None:
            return f"choose {pick}"
        return "skip" if "skip" in cmds else None

    def _rest(self, gs, ss, cmds, hp, max_hp, deck):
        opts = ss.get("rest_options", [])
        if ss.get("has_rested") or "choose" not in cmds or not opts:
            return "proceed" if "proceed" in cmds else None
        choice = campfire.campfire_choice(hp, max_hp)
        if choice in opts:
            return f"choose {opts.index(choice)}"
        return f"choose {opts.index('rest')}" if "rest" in opts else "choose 0"

    def _grid(self, gs, ss, cmds, hp, max_hp, deck):
        if "choose" not in cmds:
            return None
        cards = ss.get("hand") if gs.get("screen_type") == "HAND_SELECT" else ss.get("cards", [])
        names = [canon_card(c) for c in cards or []]
        if not names:
            return None
        if ss.get("for_upgrade"):
            i = campfire.smith_target(names)
        elif ss.get("for_purge") or ss.get("for_transform"):
            i = min(range(len(names)), key=lambda k: (_WORST.index(names[k]) if names[k] in _WORST else len(_WORST),
                                                      card_pick.card_value(names[k], self.card_values)))
        else:
            i = max(range(len(names)), key=lambda k: card_pick.card_value(names[k], self.card_values))
        return f"choose {i}"

    def _shop_room(self, gs, ss, cmds, hp, max_hp, deck):
        if self.shop and gs.get("floor") not in self._shop_done and "choose" in cmds:
            return "choose 0"                                     # tüccara gir
        return "proceed" if "proceed" in cmds else None

    def _shop_screen(self, gs, ss, cmds, hp, max_hp, deck):
        gold = int(gs.get("gold", 0))
        if not self.shop or "choose" not in cmds:
            self._shop_done.add(gs.get("floor"))
            return "leave" if "leave" in cmds else None
        cards = [(canon_card(c), c.get("upgrades", 0) > 0, int(c.get("price", -1))) for c in ss.get("cards", [])]
        relics = [(ids.RELIC.get(r.get("id", ""), "OTHER"), int(r.get("price", -1))) for r in ss.get("relics", [])]
        pots = [(ids.POTION.get(p.get("id", ""), "OTHER"), int(p.get("price", -1))) for p in ss.get("potions", [])]
        purge = int(ss.get("purge_cost", -1)) if ss.get("purge_available") else -1
        free = sum(1 for x in gs.get("potions", []) if x.get("id") == "Potion Slot")
        want = shop_rules.plan(gold, deck, free, cards, relics, pots, purge, self.card_values, self.shop_order)
        # CommunicationMod'un seçenek sırası: purge, alınabilir kartlar, relic'ler, iksirler (fiyat <= altın)
        order = ([("remove", -1)] if 0 <= purge <= gold else []) + \
                [("card", i) for i, c in enumerate(cards) if 0 <= c[2] <= gold] + \
                [("relic", i) for i, r in enumerate(relics) if 0 <= r[1] <= gold] + \
                [("potion", i) for i, p in enumerate(pots) if 0 <= p[1] <= gold]
        if want is None or want not in order or len(order) != len(gs.get("choice_list") or order):
            self._shop_done.add(gs.get("floor"))
            return "leave" if "leave" in cmds else None
        return f"choose {order.index(want)}"

    def _chest(self, gs, ss, cmds, hp, max_hp, deck):
        if not ss.get("chest_open") and "choose" in cmds:
            return "choose 0"
        return "proceed" if "proceed" in cmds else None


def graph_from_comm(nodes: List[dict]) -> rp.MapGraph:
    """CommunicationMod haritası (game_state.map) -> rota planlayıcının MapGraph'ı (simülatörle aynı biçim)."""
    rooms: Dict[rp.Pos, rp.Room] = {rp.BOSS_POS: rp.Room.BOSS}
    children: Dict[rp.Pos, List[rp.Pos]] = {}
    sym = {r.value: r for r in rp.Room}
    for n in nodes:
        pos = (n["x"], n["y"])
        if n.get("symbol") not in sym or n["y"] > 14:
            continue
        rooms[pos] = sym[n["symbol"]]
        kids = [(c["x"], c["y"]) for c in n.get("children", [])]
        children[pos] = [rp.BOSS_POS] if n["y"] == 14 else [k for k in kids if k[1] <= 14]
    starts = sorted(p for p in rooms if p[1] == 0 and children.get(p))
    return rp.MapGraph(rooms, children, starts)


def random_policy(seed: int = 0):
    """Test ve kuru çalıştırma için: maskeye uyan rastgele politika."""
    rng = np.random.default_rng(seed)

    class _P:
        def act(self, obs, mask):
            return int(rng.choice(np.flatnonzero(mask)))
    return _P()
