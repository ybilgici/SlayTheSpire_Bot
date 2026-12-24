"""
Act 1 rota planlayıcı (kural tabanlı, öğrenme yok).

Fikir:
  1. Mevcut node'dan boss'a giden BÜTÜN yolları DFS ile say.
  2. Her yol için toplam risk ve toplam ödülü hesapla.
  3. Risk min / ödül max olacak şekilde en iyi yolu seç, sadece İLK adımını uygula.
  4. Bir sonraki node'da (HP değişmiş olabilir) baştan tekrar planla.

Harita koordinatları sts_lightspeed ile aynı: x = sütun (0-6), y = kat (0-14).
Boss, y = 15'te tek bir node olarak temsil edilir.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Dict, Iterator, List, Optional, Tuple

Pos = Tuple[int, int]
BOSS_POS: Pos = (3, 15)


class Room(str, Enum):
    MONSTER = "M"
    ELITE = "E"
    REST = "R"
    SHOP = "$"
    EVENT = "?"
    TREASURE = "T"
    BOSS = "B"


@dataclass
class MapGraph:
    rooms: Dict[Pos, Room]
    children: Dict[Pos, List[Pos]]
    starts: List[Pos]              # 0. kattaki başlangıç node'ları


# --------------------------------------------------------------------------
# Ağırlıklar
# --------------------------------------------------------------------------
@dataclass
class Weights:
    # --- risk ağırlıkları ---
    easy: float = 1.0        # ilk `easy_count` normal savaş (easy pool)
    hard: float = 2.0        # sonraki normal savaşlar (hard pool)
    elite: float = 4.0
    boss: float = 5.0        # bütün yollarda aynı -> sıralamayı etkilemez
    event_risk: float = 0.5  # ? odası savaşa dönüşebilir

    # --- ödül ağırlıkları ---
    rest: float = 2.0
    shop: float = 0.0        # shop skip ediliyorsa 0 olmalı
    event_reward: float = 1.0
    treasure: float = 3.0

    # --- sizin listenizde OLMAYAN ödüller (0 = sizin şemanız) ---
    monster_reward: float = 0.0  # kart ödülü + altın
    elite_reward: float = 0.0    # relic + kart

    easy_count: int = 3

    # --- HP projeksiyonu (mode="hp") ---
    # Beklenen HP kayıpları: şimdilik sizin bantlarınızın orta noktaları.
    # Heuristik ajan hazır olunca simülatörde ölçülen ortalamalarla değiştirin.
    loss_easy: float = 3.0     # 0-6 bandı
    loss_hard: float = 10.5    # 6-15 bandı
    loss_elite: float = 17.5   # 15-20 bandı
    burning_blood: float = 6.0     # her savaş sonu iyileşme
    rest_heal_frac: float = 0.30   # kamp ateşinde rest: max HP'nin %30'u
    smith_reward: float = 2.0      # smith seçilirse kazanılan ödül
    hp_margin: float = 12.0        # tahmini HP bunun altına düşerse yol "ölümcül"
    boss_hp_target: float = 0.60   # boss'a girişte istenen HP oranı (H*)
    mu: float = 0.5                # hedefin altındaki her HP için ceza
    # ? odası olasılıkları: simülatördeki monster_chance vb. ile değiştirin
    p_event_monster: float = 0.10
    p_event_treasure: float = 0.02


def node_cost(room: Room, fights_done: int, w: Weights) -> Tuple[float, float, int]:
    """Bir node'un (risk, ödül) değeri. Easy/hard ayrımı node'dan değil,
    yolda kaçıncı normal savaş olduğundan gelir, bu yüzden sayaç taşınır.
    Not: ? odasından çıkan savaşlar sayaca eklenmiyor (basitleştirme)."""
    if room is Room.MONSTER:
        risk = w.easy if fights_done < w.easy_count else w.hard
        return risk, w.monster_reward, fights_done + 1
    if room is Room.ELITE:
        return w.elite, w.elite_reward, fights_done
    if room is Room.BOSS:
        return w.boss, 0.0, fights_done
    if room is Room.EVENT:
        return w.event_risk, w.event_reward, fights_done
    if room is Room.REST:
        return 0.0, w.rest, fights_done
    if room is Room.SHOP:
        return 0.0, w.shop, fights_done
    if room is Room.TREASURE:
        return 0.0, w.treasure, fights_done
    raise ValueError(room)


# --------------------------------------------------------------------------
# DFS: bütün yollar
# --------------------------------------------------------------------------
def all_paths(g: MapGraph, start: Pos) -> Iterator[List[Pos]]:
    """start'tan boss'a kadar bütün yolları üretir (start dahil)."""
    stack: List[Tuple[Pos, List[Pos]]] = [(start, [start])]
    while stack:
        node, path = stack.pop()
        if node == BOSS_POS:
            yield path
            continue
        for child in g.children.get(node, []):
            stack.append((child, path + [child]))


def count_paths(g: MapGraph, start: Pos) -> int:
    memo: Dict[Pos, int] = {}

    def rec(n: Pos) -> int:
        if n == BOSS_POS:
            return 1
        if n not in memo:
            memo[n] = sum(rec(c) for c in g.children.get(n, []))
        return memo[n]

    return rec(start)


@dataclass
class PathEval:
    path: List[Pos]
    risk: float
    reward: float
    elites: int
    fights: int
    rests: int


def evaluate(g: MapGraph, path: List[Pos], fights_done: int, w: Weights) -> PathEval:
    risk = reward = 0.0
    elites = rests = 0
    f = fights_done
    for p in path:
        room = g.rooms[p]
        r, rw, f = node_cost(room, f, w)
        risk += r
        reward += rw
        elites += room is Room.ELITE
        rests += room is Room.REST
    return PathEval(path, risk, reward, elites, f - fights_done, rests)


# --------------------------------------------------------------------------
# Risk min / ödül max: üç seçim yöntemi
# --------------------------------------------------------------------------
def risk_lambda(hp: int, max_hp: int, lambda0: float) -> float:
    """HP düştükçe risk pahalılaşır: 80/80 -> lambda0, 40/80 -> 2*lambda0."""
    return lambda0 * max_hp / max(hp, 1)


def pick_weighted(evals: List[PathEval], lam: float) -> PathEval:
    """skor = ödül - lambda * risk  ->  max."""
    return max(evals, key=lambda e: e.reward - lam * e.risk)


def pick_lexicographic(evals: List[PathEval]) -> PathEval:
    """Önce riski minimize et, eşitlikte ödülü maksimize et."""
    return min(evals, key=lambda e: (e.risk, -e.reward))


def pareto_front(evals: List[PathEval]) -> List[PathEval]:
    """Hiçbir başka yolun hem daha az riskli hem daha ödüllü olmadığı yollar."""
    best: Dict[Tuple[float, float], PathEval] = {}
    for e in evals:
        best.setdefault((e.risk, e.reward), e)
    pts = sorted(best.values(), key=lambda e: (e.risk, -e.reward))
    front, top_reward = [], float("-inf")
    for e in pts:
        if e.reward > top_reward:
            front.append(e)
            top_reward = e.reward
    return front


@dataclass
class HpEval:
    path: List[Pos]
    score: float
    reward: float
    boss_hp: float      # boss'a girişte tahmini HP
    min_hp: float       # yol boyunca en düşük tahmini HP
    elites: int
    rests: int          # kamp ateşinde rest seçilen sayısı
    smiths: int


def evaluate_hp(g: MapGraph, path: List[Pos], hp: float, max_hp: float,
                fights_done: int, w: Weights) -> HpEval:
    """Kamp ateşlerinde rest/smith seçeneklerinin bütün kombinasyonlarını dener
    (karar düğümü = max) ve en iyisini döndürür."""
    n_rest = sum(g.rooms[p] is Room.REST for p in path)
    best = None
    for choice in product((True, False), repeat=n_rest):   # True = rest
        e = _simulate_hp(g, path, hp, max_hp, fights_done, w, list(choice))
        if best is None or (e.score, e.min_hp) > (best.score, best.min_hp):
            best = e
    return best


def _simulate_hp(g: MapGraph, path: List[Pos], hp: float, max_hp: float,
                 fights_done: int, w: Weights, rest_choices: List[bool]) -> HpEval:
    """Yol boyunca HP'yi simüle eder.
    skor = toplam ödül - mu * max(0, H* - boss'a girişteki HP)
    Tahmini HP güvenlik marjının altına düşerse -> -inf"""
    h, f = float(hp), fights_done
    reward, min_h = 0.0, h
    elites = rests = smiths = 0
    for p in path:
        room = g.rooms[p]
        if room is Room.BOSS:
            break
        if room is Room.MONSTER:
            h -= w.loss_easy if f < w.easy_count else w.loss_hard
            f += 1
            reward += w.monster_reward
            fought = True
        elif room is Room.ELITE:
            h -= w.loss_elite
            reward += w.elite_reward
            elites += 1
            fought = True
        elif room is Room.EVENT:   # beklenen değer (expectimax'ın şans düğümü)
            pm = w.p_event_monster
            h -= pm * (w.loss_easy if f < w.easy_count else w.loss_hard)
            reward += w.event_reward + w.p_event_treasure * w.treasure
            fought = False
            h += pm * w.burning_blood
        else:
            fought = False
            if room is Room.REST:
                if rest_choices.pop(0):
                    h += w.rest_heal_frac * max_hp
                    rests += 1
                else:
                    reward += w.smith_reward
                    smiths += 1
            elif room is Room.TREASURE:
                reward += w.treasure
            elif room is Room.SHOP:
                reward += w.shop
        min_h = min(min_h, h)          # savaş sonu, iyileşmeden önce
        if h < w.hp_margin:
            return HpEval(path, float("-inf"), reward, h, h, elites, rests, smiths)
        if fought:
            h += w.burning_blood
        h = min(h, max_hp)
    shortfall = max(0.0, w.boss_hp_target * max_hp - h)
    return HpEval(path, reward - w.mu * shortfall, reward, h, min_h,
                  elites, rests, smiths)


def choose_next_hp(g: MapGraph, current: Optional[Pos], hp: int, max_hp: int,
                   fights_done: int, w: Weights) -> Tuple[Pos, HpEval, int]:
    starts = g.starts if current is None else g.children[current]
    evals = [evaluate_hp(g, p, hp, max_hp, fights_done, w)
             for s in starts for p in all_paths(g, s)]
    best = max(evals, key=lambda e: (e.score, e.min_hp))
    return best.path[0], best, len(evals)


# --------------------------------------------------------------------------
# Güçlendirilmiş versiyon: HP projeksiyonu + kısıt
# --------------------------------------------------------------------------
@dataclass
class ProjectedParams:
    # Beklenen HP kaybı (sizin bantlarınızın ortası). Sonra simülatörden ölçülecek.
    loss_easy: float = 3.0
    loss_hard: float = 10.0
    loss_elite: float = 18.0
    loss_event: float = 3.0       # ? odasının beklenen kaybı
    burning_blood: float = 6.0    # Ironclad: her savaş sonu +6 HP
    rest_heal_frac: float = 0.30  # kamp ateşi: max HP'nin %30'u
    rest_if_below: float = 0.70   # HP bunun altındaysa rest, değilse smith
    # Ödüller
    relic_value: float = 6.0      # elite relic'i, erken alınırsa daha değerli
    card_value: float = 1.0       # savaş kart ödülü
    smith_value: float = 2.0
    treasure: float = 3.0
    event_reward: float = 1.0
    shop: float = 0.0
    # Kısıt ve eşitlik bozucu
    boss_hp_frac: float = 0.50    # boss'a en az max HP'nin %50'si ile gir
    mu: float = 0.05              # boss'a giriş HP'sinin küçük ödülü
    easy_count: int = 3


@dataclass
class ProjectedEval:
    path: List[Pos]
    reward: float
    boss_hp: float
    min_hp: float
    elites: int
    rests_used: int


def evaluate_projected(g: MapGraph, path: List[Pos], hp: float, max_hp: float,
                       fights_done: int, p: ProjectedParams) -> ProjectedEval:
    reward, h, min_h, f = 0.0, float(hp), float(hp), fights_done
    elites = rests = 0
    boss_hp = h
    for (x, y) in path:
        room = g.rooms[(x, y)]
        if room is Room.BOSS:
            boss_hp = h
            break
        if room is Room.MONSTER:
            h -= p.loss_easy if f < p.easy_count else p.loss_hard
            f += 1
            reward += p.card_value
            combat = True
        elif room is Room.ELITE:
            h -= p.loss_elite
            remaining = (15 - y) / 15            # erken relic daha uzun işe yarar
            reward += p.relic_value * remaining + p.card_value
            elites += 1
            combat = True
        else:
            combat = False
            if room is Room.REST:
                if h < p.rest_if_below * max_hp:
                    h += p.rest_heal_frac * max_hp
                    rests += 1
                else:
                    reward += p.smith_value
            elif room is Room.EVENT:
                h -= p.loss_event
                reward += p.event_reward
            elif room is Room.TREASURE:
                reward += p.treasure
            elif room is Room.SHOP:
                reward += p.shop
        min_h = min(min_h, h)                    # savaşın en dibi
        if combat and h > 0:
            h += p.burning_blood
        h = min(h, max_hp)
    return ProjectedEval(path, reward, boss_hp, min_h, elites, rests)


def pick_projected(evals: List[ProjectedEval], max_hp: float,
                   p: ProjectedParams) -> ProjectedEval:
    """max  ödül + mu * boss_HP   kısıt: boss_HP >= eşik  ve  hiçbir an HP <= 0.
    Uygun yol yoksa en güvenli yolu (boss'a en yüksek HP ile varan) seç."""
    ok = [e for e in evals
          if e.min_hp > 0 and e.boss_hp >= p.boss_hp_frac * max_hp]
    if not ok:
        return max(evals, key=lambda e: (e.min_hp > 0, e.boss_hp))
    return max(ok, key=lambda e: e.reward + p.mu * e.boss_hp)


def choose_next_projected(g: MapGraph, current: Optional[Pos], hp: int, max_hp: int,
                          fights_done: int, p: ProjectedParams
                          ) -> Tuple[Pos, ProjectedEval, int]:
    starts = g.starts if current is None else g.children[current]
    evals = [evaluate_projected(g, path, hp, max_hp, fights_done, p)
             for s in starts for path in all_paths(g, s)]
    best = pick_projected(evals, max_hp, p)
    return best.path[0], best, len(evals)


def choose_next(
    g: MapGraph,
    current: Optional[Pos],
    hp: int,
    max_hp: int,
    fights_done: int,
    w: Weights,
    mode: str = "weighted",
    lambda0: float = 1.0,
) -> Tuple[Pos, PathEval, int]:
    """Bir sonraki node'u seçer. current=None ise harita başındayız.
    Dönüş: (sonraki node, seçilen yolun değerlendirmesi, sayılan yol sayısı)."""
    starts = g.starts if current is None else g.children[current]
    evals = [
        evaluate(g, p, fights_done, w)
        for s in starts
        for p in all_paths(g, s)
    ]
    if mode == "weighted":
        best = pick_weighted(evals, risk_lambda(hp, max_hp, lambda0))
    elif mode == "lexicographic":
        best = pick_lexicographic(evals)
    else:
        raise ValueError(mode)
    return best.path[0], best, len(evals)


# --------------------------------------------------------------------------
# Harita kaynakları
# --------------------------------------------------------------------------
def from_sts_lightspeed(spire_map, sts) -> MapGraph:
    """sts_lightspeed SpireMap -> MapGraph.  (Derleme olmadan test EDİLMEDİ.)
    Kullanım: import slaythespire as sts; m = sts.SpireMap(seed, 0, 1, True)"""
    conv = {
        sts.Room.MONSTER: Room.MONSTER, sts.Room.ELITE: Room.ELITE,
        sts.Room.REST: Room.REST, sts.Room.SHOP: Room.SHOP,
        sts.Room.EVENT: Room.EVENT, sts.Room.TREASURE: Room.TREASURE,
    }
    rooms: Dict[Pos, Room] = {BOSS_POS: Room.BOSS}
    children: Dict[Pos, List[Pos]] = {}
    for y in range(15):
        for x in range(7):
            r = spire_map.get_room_type(x, y)
            if r not in conv:
                continue
            rooms[(x, y)] = conv[r]
            if y == 14:
                children[(x, y)] = [BOSS_POS]
            else:
                children[(x, y)] = [(x2, y + 1) for x2 in range(7)
                                    if spire_map.has_edge(x, y, x2)]
    starts = [(x, 0) for x in range(7) if spire_map.has_edge(-1, 0, x)]
    return MapGraph(rooms, children, starts)


def random_map(rng: random.Random) -> MapGraph:
    """Test için YAKLAŞIK bir Act 1 haritası. Oda olasılıkları oyunun gerçek
    değerleri değildir; gerçek harita simülatörden ya da CommunicationMod'dan gelir.
    Uygulanan kurallar: 1. kat savaş, 9. kat sandık, 15. kat kamp ateşi,
    ilk 5 katta elite/kamp yok, 14. katta kamp yok, kesişen kenar yok."""
    edges: Dict[Pos, set] = {}
    for i in range(6):
        x = rng.randrange(7)
        for y in range(14):
            for _ in range(10):
                nx = min(6, max(0, x + rng.choice((-1, 0, 1))))
                # kesişme kontrolü: (x,y)->(nx,y+1) ile (nx,y)->(x,y+1) çaprazlanmasın
                if nx != x and (x, y + 1) in edges.get((nx, y), set()):
                    continue
                break
            else:
                nx = x
            edges.setdefault((x, y), set()).add((nx, y + 1))
            x = nx
        edges.setdefault((x, 14), set())

    rooms: Dict[Pos, Room] = {BOSS_POS: Room.BOSS}
    nodes = set(edges) | {c for cs in edges.values() for c in cs}
    pool = [Room.MONSTER] * 45 + [Room.EVENT] * 22 + [Room.ELITE] * 8 + \
           [Room.REST] * 12 + [Room.SHOP] * 5
    for (x, y) in nodes:
        if y == 0:
            r = Room.MONSTER
        elif y == 8:
            r = Room.TREASURE
        elif y == 14:
            r = Room.REST
        else:
            while True:
                r = rng.choice(pool)
                if y < 5 and r in (Room.ELITE, Room.REST):
                    continue
                if y == 13 and r is Room.REST:
                    continue
                break
        rooms[(x, y)] = r
    children = {n: sorted(edges.get(n, set())) for n in nodes}
    for x in range(7):
        if (x, 14) in children:
            children[(x, 14)] = [BOSS_POS]
    starts = sorted(n for n in nodes if n[1] == 0)
    return MapGraph(rooms, children, starts)


def render(g: MapGraph, highlight: Optional[List[Pos]] = None) -> str:
    """Haritayı yukarıdan aşağı (boss en üstte) yazdırır; [X] seçilen yol."""
    hl = set(highlight or [])
    lines = ["            [B]" if BOSS_POS in hl else "             B"]
    for y in range(14, -1, -1):
        row = f"{y + 1:>2} "
        for x in range(7):
            r = g.rooms.get((x, y))
            if r is None:
                row += "   "
            elif (x, y) in hl:
                row += f"[{r.value}]"
            else:
                row += f" {r.value} "
        lines.append(row)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# sim-env eklemeleri: oyunun kendi haritası + ölçülmüş parametreler
# --------------------------------------------------------------------------
_ROOM_FROM_SIM = {"MONSTER": Room.MONSTER, "ELITE": Room.ELITE, "REST": Room.REST, "SHOP": Room.SHOP,
                  "EVENT": Room.EVENT, "TREASURE": Room.TREASURE}


def from_game_map(d: dict) -> MapGraph:
    """sts.game_map(gc) çıktısı ({"rooms": {(x,y): "MONSTER"...}, "children": {(x,y): [(x,y+1)...]}})
    -> MapGraph. Oyunun KENDİ haritası (ayrı SpireMap üretmeye gerek yok)."""
    rooms: Dict[Pos, Room] = {BOSS_POS: Room.BOSS}
    children: Dict[Pos, List[Pos]] = {}
    for (x, y), r in d["rooms"].items():
        if r not in _ROOM_FROM_SIM:
            continue
        rooms[(x, y)] = _ROOM_FROM_SIM[r]
        children[(x, y)] = [BOSS_POS] if y == 14 else [tuple(c) for c in d["children"][(x, y)]]
    starts = sorted(p for p in rooms if p[1] == 0 and children.get(p))
    return MapGraph(rooms, children, starts)


def load_projected_params(cards_added: int = 0, hp_model: Optional[dict] = None,
                          planner: Optional[dict] = None) -> ProjectedParams:
    """configs/planner.yaml (A6 grid search: boss_hp_frac, relic_value) ve
    data/hp_loss_model.json (karar 11C: kayıp = a + b * alınan kart sayısı) varsa onlarla;
    yoksa varsayılan değerlerle. hp_model / planner verilirse dosyalar yerine onlar kullanılır
    (ölçüm araçları aday değerleri dosyaya yazmadan denemek için)."""
    from stsbot.rules._data import load_json, load_yaml
    p = ProjectedParams()
    planner = planner if planner is not None else (load_yaml("configs/planner.yaml") or {})
    if "boss_hp_frac" in planner:
        p.boss_hp_frac = float(planner["boss_hp_frac"])
    if "relic_value" in planner:
        p.relic_value = float(planner["relic_value"])
    if "shop" in planner:
        p.shop = float(planner["shop"])
    model = hp_model if hp_model is not None else (load_json("data/hp_loss_model.json") or {})
    for key, attr in [("normal_easy", "loss_easy"), ("normal_hard", "loss_hard"), ("elite", "loss_elite")]:
        if key in model:
            m = model[key]
            setattr(p, attr, max(0.0, m["intercept"] + m.get("per_card", 0.0) * cards_added))
    return p
