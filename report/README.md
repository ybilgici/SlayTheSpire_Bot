# Rapor (CMP4501 şablonu, ana metin 6–8 sayfa)

| Bölüm | İçerik | Sorumlu |
|---|---|---|
| 1 Introduction | Act 1'i bitiren Ironclad botu; neden zor (kısmi gözlem, uzun ufuk, HP = kredi) | Ege |
| 2 Environment & MDP | StsAct1-v0, sts_lightspeed; MDP tablosu (S, A=76 maskeli, P, R, γ=0.99, bitiş); POMDP; φ(s) | Yiğit |
| 3 Methods | MaskablePPO (A), maskeli DQN (B); ödül (formül + potansiyel tabanlı olmadığının gerekçesi); keşif; baseline'lar | Süleyman |
| 4 Experimental Setup | hiperparametre tablosu, 5 seed, 200 test / 50 val seed, metrikler, donanım ve süre | Süleyman |
| 5 Results | ortalama ± std tablosu, öğrenme eğrileri (x = adım, std bandı), gerçek oyun tablosu | Süleyman |
| 6 Design Choices | PPO simetrik vs asymmetric critic (tek faktör) · vakit kalırsa ödül ablasyonu | Süleyman |
| 7 Discussion | başarısızlık videoları, kısıtlar (slot sorunu, kural tabanlı rota, kaba niyet, sim-to-real) | Ege |
| Ek A / Ek B | kim ne yaptı · AI kullanım beyanı (zorunlu) | Ege |
