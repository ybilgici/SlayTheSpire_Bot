"""python -m pytest test_route_planner.py"""
from stsbot.rules.route_planner import BOSS_POS, MapGraph, Room, Weights, choose_next, evaluate


def tiny_map():
    # İki kol: sol = elite, sağ = kamp ateşi. Sonra 4 savaş, sonra boss.
    rooms = {(0, 0): Room.MONSTER, (0, 1): Room.ELITE, (1, 1): Room.REST,
             (0, 2): Room.MONSTER, (0, 3): Room.MONSTER, (0, 4): Room.MONSTER,
             BOSS_POS: Room.BOSS}
    children = {(0, 0): [(0, 1), (1, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)],
                (0, 2): [(0, 3)], (0, 3): [(0, 4)], (0, 4): [BOSS_POS]}
    return MapGraph(rooms, children, [(0, 0)])


def test_easy_then_hard_counting():
    g = tiny_map()
    w = Weights(easy=1, hard=2, boss=0)
    path = [(0, 0), (1, 1), (0, 2), (0, 3), (0, 4), BOSS_POS]
    e = evaluate(g, path, fights_done=0, w=w)
    assert e.risk == 1 + 1 + 1 + 2          # 3 easy + 1 hard
    assert e.fights == 4
    # Daha önce 2 savaş yapılmışsa sadece 1 easy kalır
    assert evaluate(g, path, fights_done=2, w=w).risk == 1 + 2 + 2 + 2


def test_low_hp_avoids_elite():
    g = tiny_map()
    # Tam HP'de elite net +1 (5-4), kamp +0.5 -> elite.  HP 20/80'de lambda=4 -> kamp.
    w = Weights(elite=4, elite_reward=5, rest=0.5)
    nxt_full, _, _ = choose_next(g, (0, 0), 80, 80, 1, w)
    nxt_low, _, _ = choose_next(g, (0, 0), 20, 80, 1, w)
    assert nxt_full == (0, 1)   # tam HP: elite
    assert nxt_low == (1, 1)    # düşük HP: kamp ateşi
