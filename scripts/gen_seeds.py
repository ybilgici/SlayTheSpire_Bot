"""Sabit validasyon (50) ve test (200) seed'lerini üretir. BİR KEZ çalıştırılır, sonuç repoya
commit'lenir; herkes aynı dosyayı kullanır. Eğitim seed'leri her episode rastgele çekilir ve
bu listelerdeki seed'ler hariç tutulur (stsbot/seeds.py).
    python scripts/gen_seeds.py Ege Öznehir
"""
import json
import os
import random

rng = random.Random(4501)                     # sabit, tekrar üretilebilir
seeds = rng.sample(range(1, 2**62), 250)
out = {"validation": seeds[:50], "test": seeds[50:]}
path = os.path.join(os.path.dirname(__file__), "..", "configs", "seeds.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
print(f"{len(out['validation'])} validasyon, {len(out['test'])} test seed'i -> {os.path.abspath(path)}")
