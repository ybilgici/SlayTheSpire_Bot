# Canlı oyun (CommunicationMod)

Bot gerçek Slay the Spire'da simülatörde eğitilen modelle oynar. Savaşta model (`models/bc_ppo_final.zip`),
savaş dışında simülatördeki kurallar (`stsbot/rules`). Simülatörü derlemek gerekmez.

| Dosya | Görev |
|---|---|
| `stsbot/real_game/adapter.py` | CommunicationMod JSON'u → simülatörün `bc.state()` formatı → gözlem (4.686) ve maske (76); aksiyon → komut; savaş dışı ekranlar → kurallarla komut |
| `stsbot/real_game/comm_bot.py` | CommunicationMod'un başlattığı program: stdin'den durum, stdout'a komut |
| `stsbot/real_game/ids.py` | Oyunun Java ID'leri → kanonik isimler (otomatik: `python scripts/gen_comm_ids.py sts_lightspeed/include/constants`) |
| `scripts/record_comm.py` | Kayıt botu: komut göndermez, elle oynanan run'ı kaydeder |
| `tests/test_real_game_adapter.py` | Elle oynanmış bir Act 1 kaydıyla (`tests/data/comm_record.jsonl.gz`) offline testler |

## Kurulum (Windows)

```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties` (yollarda `/` kullanın):

```
command=C:/.../SlayTheSpire_Bot/.venv/Scripts/python.exe C:/.../SlayTheSpire_Bot/stsbot/real_game/comm_bot.py
runAtGameStart=true
```

Oyunu "Play with mods" ile açın (BaseMod + CommunicationMod). Bot ana menüden Ironclad, Ascension 0 run'ını
kendisi başlatır ve Act 1 bitince ya da ölünce durur.

İsteğe bağlı ortam değişkenleri: `STSBOT_MODEL` (başka model; `random` = rastgele politika, kuru deneme için),
`STSBOT_SEED` (sabit seed ile başlat).

## Çıktılar

- `logs/live_<zaman>.log`: kat kat HP, hatalar ve son satırda sonuç (`ACT1_COMPLETE` ya da `DIED`).
- `logs/live_<zaman>.jsonl`: her durum ve gönderilen komut. Bir hata olursa bu dosya ile log birlikte gönderilir.

## Bilinen kısıtlar

- Savaş ortasındaki el seçim ekranı (`HAND_SELECT`: Armaments, Burning Pact, Warcry, True Grit+) kayıtta yoktu;
  CommunicationMod belgelerine göre yazıldı, canlı denemede doğrulanmalı.
- Neow seçenekleri İngilizce metinden tanınır (oyun dili İngilizce olmalı).
- Shop'a girilmez (simülatördeki kapsam kararı). Event seçenek sırası simülatörünkiyle aynı varsayılır.
