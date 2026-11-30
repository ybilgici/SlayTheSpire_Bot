from stsbot.actions import ActionLayout


def test_layout_size_and_roundtrip():
    L = ActionLayout()
    assert L.n == 76
    seen = set()
    for a in range(L.n):
        d = L.decode(a)
        seen.add(d)
        if d[0] == "card":
            assert L.card(d[1], d[2]) == a
        elif d[0] == "potion":
            assert L.potion(d[1], d[2]) == a
        elif d[0] == "select":
            assert L.select(d[1]) == a
    assert len(seen) == L.n
