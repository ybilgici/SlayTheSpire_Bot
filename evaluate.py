"""Test değerlendirmesi (Süleyman): configs/seeds.json'daki 200 test seed'i, tam Act 1, deterministik politika.
Bütün ajanlar (random, heuristik, PPO, PPO-asym, DQN) AYNI seed'lerde:
    StsAct1Env(phase=2, fixed_seeds=test_seeds())
Bütün checkpoint'ler toplandıktan sonra TEK makinede çalıştırılır.
Metrikler: Act 1 tamamlama oranı (ana), boss kazanma oranı, savaş başına HP kaybı, ulaşılan kat,
           elite sayısı, rest/smith oranı (env info anahtarları).
"""
