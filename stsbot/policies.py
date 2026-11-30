"""Asymmetric actor-critic policy (Bölüm 6 deneyi), sb3-contrib MaskablePPO için (Süleyman).
Gözlem Dict({"obs": ..., "priv": ...}) -> StsAct1Env(asymmetric=True).
  actor  : sadece obs
  critic : obs + priv
Zorunlu test: priv değiştirilince actor çıktısı birebir aynı (tests/test_actor_priv.py).
"""
