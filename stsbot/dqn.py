"""Kendi maskeli DQN'imiz (Karar 6), PyTorch (Süleyman).
Maske 3 yerde: aksiyon seçimi (-inf), ε keşfi (sadece geçerliler), hedefteki max (sonraki durumun maskesi buffer'da).
ε: ε_k = max(ε_min, ε0 · d^k), k = episode. Hedef ağı, Huber loss, gradyan kırpma.
Env arayüzü: env.action_masks() (sb3-contrib ile aynı).
"""
