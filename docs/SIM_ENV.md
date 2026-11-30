# sim-env (Yiğit): ne yapıldı, nasıl kullanılır

## Kurulum değişikliği: pybind11 güncellendi (herkes için şart)

sts_lightspeed'in getirdiği pybind11 (v2.7.1) **Python 3.11 ile derlenmiyor**. v2.13.6'ya geçildi:

```bash
cd sts_lightspeed/pybind11 && git fetch --depth 1 origin tag v2.13.6 && git checkout v2.13.6 && cd ../..
```
`sts_lightspeed/pybind11` bir git klasörü değilse: paketteki `sts_lightspeed/pybind11/` klasörünü olduğu gibi üstüne kopyalayın.
Sonra README'deki derleme komutu (önce `rm -rf build`). `python scripts/smoke_test.py` ve `python -m pytest` geçmeli.

## Simülatöre eklenenler (C++)

Sadece yeni bir dosya + iki satırlık kayıt; orijinal simülatör kodu değişmedi.

| Dosya | Değişiklik |
|---|---|
| `sts_lightspeed/bindings/stsbot-bindings.cpp` | yeni: bütün binding'ler |
| `sts_lightspeed/bindings/slaythespire.cpp` | `registerStsBot(m);` çağrısı (2 satır) |
| `sts_lightspeed/CMakeLists.txt` | yeni dosya derlemeye eklendi (1 satır) |

Python'dan (`from stsbot.sim import sts`):

| API | Ne yapar |
|---|---|
| `sts.BattleContext(gc)` | savaşı başlatır (oyun savaş ekranındayken) |
| `sts.BattleContext.from_encounter(gc, "GREMLIN_NOB")` | istenen düşmanla savaş (ölçümler için: HP kaybı, kart değeri) |
| `bc.state()` | oyuncunun görebildiği her şey (dict) |
| `bc.actions()` | geçerli aksiyonlar `[(tür, i1, i2)]`: 0 kart, 1 iksir, 2 seçim, 3 çoklu seçim, 4 tur bitir |
| `bc.step(tür, i1, i2)`, `bc.exit(gc)`, `bc.outcome`, `bc.hp` | aksiyon, savaş sonu |
| `bc.copy()`, `bc.draw_order()`, `bc.randomize_hidden(seed)` | kopya, çekme sırası (SADECE priv), gizli bilgiyi karıştırma |
| `bc.card_damage(el, hedef)`, `bc.card_block(temel)` | ekranda görünen hasar/block |
| `sts.game_actions(gc)`, `sts.game_step(gc, bits)` | savaş dışı aksiyonlar `[(bits, ödül türü, idx1, idx2, açıklama)]` |
| `sts.game_info(gc)`, `sts.game_map(gc)`, `sts.game_copy(gc)` | ekran bilgisi, oyunun kendi haritası, kopya |

## Python tarafı

| Dosya | İçerik |
|---|---|
| `stsbot/env.py` | `StsAct1Env(phase=1\|2, asymmetric=False, rng_seed, fixed_seeds, strict)`: sözleşmedeki arayüz |
| `stsbot/game_driver.py` | savaş dışı ekranları kurallarla oynar, her aksiyonu `trace`e yazar; `replay(seed, trace)` |
| `stsbot/sim_state.py` | simülatör dict → `BattleState` |
| `stsbot/observation.py` | `BattleState` → gözlem (4686) / priv (730). Gerçek oyun da bunu kullanır |
| `stsbot/actions.py` | 76'lık düzen (değişmedi) + `build_mask` + HP kartı maskesi (Karar 4) |
| `stsbot/agents/heuristic_agent.py`, `random_agent.py` | baseline'lar |
| `stsbot/rules/` | kart seçimi, kamp ateşi, event (HP koşullu varsayılan tablo), Neow, shop; rota planlayıcıya `from_game_map` + `load_projected_params` eklendi |
| `scripts/collect_phase1.py` | faz 1 başlangıçları → `data/phase1_starts.json.gz` |
| `replay_check.py` | bağımsız doğrulama (`--selftest 20` ya da kayıt dosyası) |
| `scripts/smoke_test.py` | kurulum + uçtan uca kontrol |

## Diğerleri için notlar

**Süleyman**
- `MockStsEnv` yerine `StsAct1Env(phase=1)` / `StsAct1Env(phase=2)`; asymmetric için `asymmetric=True` (obs Dict olur).
- Validasyon/test: `StsAct1Env(phase=2, fixed_seeds=validation_seeds())`; her `reset()` listedeki sıradaki seed'i alır.
- Faz 1 için `data/phase1_starts.json.gz` gerekli (bir kez `python scripts/collect_phase1.py`; ~10 dk).
- Çok nadir simülatör çıkmazında episode `truncated=True` ve `info["sim_stuck"]` ile biter; ödülsüz say.
- Heuristik ajan `HeuristicAgent(env).act(obs, mask)`; env'in ham durumunu okur (gözlemde olmayan bilgi kullanmaz).
- `info["hp_end_before_heal"]` ek anahtar: Burning Blood'dan önceki HP. HP kaybı modeli (karar 11C) brüt kayıpla kurulmalı, çünkü planlayıcı +6'yı ayrıca ekliyor.
- Ölçümler için hazır yapı taşları: `sts.BattleContext.from_encounter(gc, enc)`, `gc.obtain_card(...)`, `sts.game_copy(gc)`.

**Ege**
- Adaptör `BattleState` üretiyor; `observation.build_observation` aynen kullanılır.
- Niyetler gözlemde kaba kategoriye indiriliyor (ATTACK ailesi → ATTACK, gerisi UNKNOWN/NONE/...); CommunicationMod'un niyet string'ini olduğu gibi verin.
- Maske için `actions.build_mask(state_dict, sim_actions, select_map)` kullanılabilir: `state_dict` simülatörün `bc.state()` formatında (`docs`taki anahtarlar), `sim_actions` `(tür, el/iksir, hedef)` üçlüleri.
- Event tablosu: `stsbot/rules/events.py`'deki `DEFAULT` simülatörün seçenek indekslerine göre yazıldı; `data/events.yaml` aynı formatta ve üstüne yazar. Gerçek oyundaki seçenek sırası farklıysa bunu adaptörde eşleyin.
- Event isimleri simülatörünkiler: "Big Fish", "Golden Wing", "Liars Game", "World of Goop"...

## Ölçülen sonuçlar (bulut makinede, Linux, Python 3.11)

- Dayanıklılık: 5.400 tam Act 1 episode (3.000 random, 2.000 heuristik, 200+200 test seed'i) çökme/takılma olmadan.
- Hız: tam Act 1'de ~5.500–8.000 adım/sn (tek çekirdek, Python dahil), faz 1'de ~12.000 adım/sn.
- Random: ortalama kat ~5.1, Act 1 tamamlama %0. Heuristik: ortalama kat ~11.4, Act 1 tamamlama ~%2.5
  (200 test seed'inde %0). Hepsi kart değerleri tablosu (A1) ve HP kaybı modeli (11C) OLMADAN: kart seçimi
  şimdilik hep skip, yani deste hiç güçlenmiyor.
- Heuristik ajanın ölümlerinin çoğu elite'lerde (Gremlin Nob, Lagavulin): elite başına brüt ~47 HP kaybı
  ölçüldü; planlayıcının varsayılanı 18. Bu yüzden faz 1 toplamasında kalibrasyon yapılıyor (sadece toplamaya
  özel; `data/phase1_calibration.json`).
- Faz 1: 20.000 başlangıç (10.000 normal, 5.000 elite, 5.000 boss: Hexaghost/Slime Boss/Guardian dengeli),
  6.619 run, ~2 dakika. Rastgele 500 başlangıcın hepsi birebir tekrar kuruldu.
- `replay_check.py --selftest`: kayıtlı episode'ların hepsi birebir tekrarlandı.

## Bilinen kısıtlar

- Simülatör niyet türünü (buff/defend/debuff) vermiyor; sadece saldırı/saldırı değil + hasar.
- Relic sayaçları savaş başındaki değerle veriliyor (savaş içinde güncellenmiyor).
- Simülatörde sorun çıkaran birkaç iksir maskeli: Entropic Brew (sonsuz döngü), Stance Potion (çıkmaz),
  Bottled Miracle ve Miracle kartı (uygulanmamış), Fairy (otomatik).
- Kart seçim ekranında aynı karttan birden fazla varsa tek seçenek olarak gösterilir (en fazla 10 seçenek).
