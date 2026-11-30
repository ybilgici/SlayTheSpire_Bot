"""sts_lightspeed başlık dosyalarından sabit kelime listelerini (vocab) üretir -> stsbot/vocab.py
    python scripts/gen_vocab.py <sts_lightspeed/include/constants>
Kartlar: sadece Ironclad (RED) + renksiz + curse; diğer her kart OTHER'a düşer.
Bu dosya SÖZLEŞMEDİR: üretildikten sonra değiştirilmez (gözlem boyutu buna bağlı).
"""
import os
import re
import sys

src = sys.argv[1]


def enum_names(fname, enum):
    txt = open(os.path.join(src, fname)).read()
    body = re.search(r"enum class " + enum + r"\b[^{]*\{(.*?)\};", txt, re.S).group(1)
    body = re.sub(r"//.*", "", body)
    return [re.match(r"\s*([A-Z0-9_]+)", x).group(1) for x in body.split(",") if re.match(r"\s*[A-Z0-9_]+", x)]


def str_array(fname, arr):
    txt = open(os.path.join(src, fname)).read()
    body = re.search(arr + r"\[\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
    return re.findall(r"[A-Za-z_]+::([A-Z]+)", body)


cards = enum_names("Cards.h", "CardId")
colors = str_array("Cards.h", "cardColors")
assert len(cards) == len(colors), (len(cards), len(colors))
card_vocab = ["OTHER"] + [c for c, col in zip(cards, colors) if col in ("RED", "COLORLESS", "CURSE") and c != "INVALID"]

monsters = [m for m in enum_names("MonsterIds.h", "MonsterId") if m != "INVALID"]
relics = [r for r in enum_names("Relics.h", "RelicId") if r != "INVALID"]
potions = [p for p in enum_names("Potions.h", "Potion") if p not in ("INVALID", "EMPTY_POTION_SLOT")]
pstat = enum_names("PlayerStatusEffects.h", "PlayerStatus")
mstat = enum_names("MonsterStatusEffects.h", "MonsterStatus")

out = os.path.join(os.path.dirname(__file__), "..", "stsbot", "vocab.py")
with open(out, "w") as f:
    f.write('"""OTOMATİK ÜRETİLDİ (scripts/gen_vocab.py, sts_lightspeed enum isimleri). DEĞİŞTİRMEYİN.\n'
            'Kanonik isimler = simülatör enum isimleri. Gerçek oyun tarafı (CommunicationMod) bunlara eşler.\n"""\n\n')
    for name, lst in [("CARDS", card_vocab), ("MONSTERS", ["OTHER"] + monsters), ("RELICS", ["OTHER"] + relics),
                      ("POTIONS", ["OTHER"] + potions), ("PLAYER_STATUSES", pstat), ("MONSTER_STATUSES", mstat)]:
        f.write(f"{name} = {lst!r}\n\n")
print({k: len(v) for k, v in dict(cards=card_vocab, monsters=monsters, relics=relics, potions=potions, pstat=pstat, mstat=mstat).items()})
