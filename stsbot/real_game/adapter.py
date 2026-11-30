"""Sim-to-real köprüsü (Ege). CommunicationMod JSON'u -> BattleState (stsbot/interfaces.py);
aksiyon indeksi (stsbot/actions.py) -> CommunicationMod komutu ("play 1 0", "end", "potion use 0 1"...).
Gözlem: stsbot.observation.build_observation (simülatörle aynı). Çekme destesi sırası kullanılmaz, priv = 0.
Ayrıntılar: docs/SIM_ENV.md > Ege.
"""
