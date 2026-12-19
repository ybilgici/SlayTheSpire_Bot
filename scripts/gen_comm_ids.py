"""sts_lightspeed başlıklarından CommunicationMod (oyunun Java ID'leri) -> kanonik isim tablolarını üretir.
    python scripts/gen_comm_ids.py sts_lightspeed/include/constants
Çıktı: stsbot/real_game/ids.py (otomatik; elle değiştirmeyin). Canlı botun simülatöre ihtiyacı olmasın diye
tablolar düz Python dict olarak yazılır.
"""
import os
import re
import sys

src = sys.argv[1]


def read(f):
    return open(os.path.join(src, f), encoding="utf-8").read()


def enum_names(txt, enum):
    body = re.search(r"enum class " + enum + r"\b[^{]*\{(.*?)\};", txt, re.S).group(1)
    body = re.sub(r"//.*", "", body)
    return [re.match(r"\s*([A-Z0-9_]+)", x).group(1) for x in body.split(",") if re.match(r"\s*[A-Z0-9_]+", x)]


def str_array(txt, name):
    body = re.search(name + r"\s*\[\]\s*(?:=\s*)?\{(.*?)\};", txt, re.S).group(1)
    return re.findall(r'"((?:[^"\\]|\\.)*)"', body)


cards_h, rel_h, pot_h = read("Cards.h"), read("Relics.h"), read("Potions.h")
tables = {}
cid, cstr = enum_names(cards_h, "CardId"), str_array(cards_h, "cardStringIds")
assert len(cid) == len(cstr), (len(cid), len(cstr))
tables["CARD"] = {s: n for n, s in zip(cid, cstr) if n != "INVALID"}
renum, rids = str_array(rel_h, "relicEnumNames"), str_array(rel_h, "relicIds")
assert len(renum) == len(rids), (len(renum), len(rids))
tables["RELIC"] = dict(zip(rids, renum))
penum, pids = str_array(pot_h, "potionEnumNames"), str_array(pot_h, "potionIds")
assert len(penum) == len(pids), (len(penum), len(pids))
tables["POTION"] = {i: n for n, i in zip(penum, pids) if n not in ("INVALID", "EMPTY_POTION_SLOT")}

out = os.path.join(os.path.dirname(__file__), "..", "stsbot", "real_game", "ids.py")
with open(out, "w", encoding="utf-8") as f:
    f.write('"""OTOMATİK ÜRETİLDİ (scripts/gen_comm_ids.py). Oyunun Java ID\'si -> kanonik (sts_lightspeed enum) isim."""\n\n')
    for k, d in tables.items():
        f.write(f"{k} = {{\n")
        for a, b in d.items():
            f.write(f"    {a!r}: {b!r},\n")
        f.write("}\n\n")
print({k: len(v) for k, v in tables.items()})
