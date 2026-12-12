# Slay the Spire öğrenme ve deneyler ilerleme raporu

**Tarih:** 7 Aralık 2026

**Kapsam:** Süleyman’ın öğrenme ve deneyler çalışmaları; mock geliştirmeden gerçek simülatör değerlendirmesine kadar mevcut durum.

## 1. Mevcut durum

Öğrenme altyapısı, maskeleme, checkpoint yükleme, ölçüm araçları ve gerçek simülatör bağlantısı kuruldu. Heuristik ajandan gösterimler toplandı; PPO actor’ü bu davranışları taklit edecek şekilde eğitildi ve ardından reinforcement learning ile ince ayar yapıldı.

Resmî 200 test seed’inde BC→PPO modeli **124 koşuyu (%62)**, heuristik ajan **122 koşuyu (%61)** tamamladı. İki koşuluk fark istatistiksel olarak anlamlı değildir. Dolayısıyla bugün için doğru sonuç, **öğrenilen modelin heuristiğe yakın performansa ulaştığı, fakat onu güvenilir biçimde geçtiğinin gösterilemediğidir**.

Başlıca sorun boss savaşlarıdır. Daha fazla eğitim her zaman daha iyi sonuç vermedi; son ağırlıkların gerilemesine karşı validasyonla seçilmiş checkpoint’ler korundu. Boss örnekleme ağırlığını artırmak da kontrol deneyinde belirgin net avantaj sağlamadı.

Bu sonuçlar gerçek oyunun canlı istemcisinden değil, **sts_lightspeed tabanlı gerçek oyun simülatöründen** elde edildi. CommunicationMod üzerinden canlı oyun demosu bu rapordaki deneylerle doğrulanmış değildir.

## 2. Sistem ve eğitim aşamaları

Savaş ajanı, hangi kartın hangi hedefe oynanacağı dahil 76 aksiyondan birini seçer. Geçersiz aksiyonlar maskelenir. Rota, kart seçimi, kamp ateşi ve diğer savaş dışı kararlar ortak kurallarla yönetilir. Böylece savaş politikaları aynı sistemin içinde değiştirilebilir.

Public gözlem 4.686 sayıdan oluşur. Asymmetric PPO eğitiminde critic ayrıca 730 boyutlu private girdiyi kullanır; actor bu girdiyi kullanmaz. Bu ayrım değişen private bilgi karşısında actor çıktısının korunmasıyla test edilir.

Act 1 iki parçaya ayrılmadı; eğitim iki aşamaya ayrıldı:

| Aşama | Episode ve amaç |
|---|---|
| Faz 1 | Kaydedilmiş başlangıçlardan tek savaş. Normal, elite ve boss savaşlarında karar vermeyi öğrenme. |
| Faz 2 | Baştan sona Act 1. Art arda savaşlarda HP koruyup boss’u yenme. |

İlk ortak mock planında bütçe %70 Faz 1, %30 Faz 2 idi. Gerçek ortamda yapılan kısa pilotlar ve sonraki BC/PPO geliştirme deneyleri bu final bütçe planıyla aynı deney değildir.

### Ajanların farkı

| Ajan | Karar mekanizması |
|---|---|
| Random | Maskenin izin verdiği aksiyonlar arasında eşit olasılıkla rastgele seçim. Öğrenme yok. |
| Heuristik | Öldürülebilecek hedef, Bash, savunma, power ve enerji başına hasar gibi öncelikli kurallar. Öğrenme yok. |
| PPO | Olasılıksal actor ve değer tahminleyen critic; güncel politikasının topladığı deneyimlerden öğrenir. |
| DQN | Her aksiyon için Q değeri; replay buffer’daki eski deneyimlerden öğrenir. |
| Asymmetric PPO | Public actor ve public+private critic. Ayrı bir savaş ajanı varyantıdır. |
| BC→PPO | Önce heuristiğin davranışını taklit eden actor, sonra PPO ile ince ayar. Saf PPO’dan ayrı yöntemdir. |

## 3. Tamamlanan altyapı geliştirmeleri

### Eğitim ve güvenilirlik

- Maskeli DQN çekirdeği, replay buffer, hedef ağ, Huber loss ve checkpoint kaydı tamamlandı. Maske; rastgele keşif, en iyi aksiyon seçimi ve TD hedefinde uygulanır. Terminal geçişler bootstrap yapmaz.
- PPO ve asymmetric PPO eğitim/validasyon hatları kuruldu. Validasyon PPO optimizer güncellemesinden sonra ve son ağırlıklarda çalışacak şekilde düzeltildi.
- En iyi ve son checkpoint ayrıldı. Kaydedilmiş model yeniden yüklenerek aynı validasyon sonucunu üretmesi kontrol edildi.
- Public `act(obs, mask)` arayüzüyle PPO, asymmetric PPO ve DQN yükleme sağlandı.
- Seed ayrımı, adım bütçeleri, gözlem boyutları, kaynak/veri hash’leri ve koşu metadata’sı kaydedildi.
- Mock ve gerçek ortam seçenekleri ayrıldı. `train.py --env real` gerçek pilot eğitimine, `evaluate.py --env real --model ...` gerçek validasyona gider. Varsayılan mock davranışı korundu.
- PPO için SubprocVecEnv ile paralel gerçek ortam desteği eklendi. DQN pilotu tek ortam kullanır.

### Ölçüm ve deney araçları

| Araç | Sağladığı işlev |
|---|---|
| HP kaybı regresyonu | Karşılaşma türüne göre `kayıp = intercept + per_card × alınan kart sayısı`. Kaynak episode seed’i bazında eğitim/validasyon ayrımı. |
| Kart değeri ölçümü | Aynı başlangıç ve seed’de kart ekleme ile skip arasındaki savaş ödülü farkı; common random numbers yaklaşımı. |
| Planlayıcı grid search | HP eşiği 0,4/0,5/0,6 ve relic değeri 4/6/8 olmak üzere 9 adayın ortak eğitim seed’lerinde karşılaştırılması. |
| BC veri toplama | Public gözlem, maske, heuristik aksiyon, ödül ve dönüş hedeflerinin episode dosyalarında saklanması. |
| Boss karşılaştırması | Aynı checkpoint ve bütçeden standart/boss ağırlıklı Faz 1 eğitimi; karşılaşma bazında yenilgi analizi. |
| Final değerlendirme | Testten önce sabitlenmiş checkpoint’lerin resmî 200 ortak seed’de bir kez karşılaştırılması. |

Ölçüm scriptleri öğrenme tarafında hazırlandı. Gerçek simülatör adaptörleri, ölçülmüş kart/HP/planlayıcı tabloları ve yenilenmiş Faz 1 başlangıçları daha sonra Yiğit’in ekip güncellemesiyle geldi. Bunlar çekilip entegrasyon testleri çalıştırıldı; tüm ekip katkıları tek kişiye aitmiş gibi değerlendirilmemelidir.

Kart ölçümü adaptörü snapshot relic’lerini bütünüyle yeniden kurmaz; başlangıç relic’iyle sınırlıdır. Aynı seed kullanılsa da aksiyonlar ayrıştığında simülatörün sıralı RNG akışı ayrışabilir. Bu nedenle kart değerleri tam RNG eşleşmesi veya tüm deste/relic dağılımları için kesin nedensel değerler değildir.

Kodun ana girişleri: [train.py](../train.py), [evaluate.py](../evaluate.py), [DQN](../stsbot/dqn.py), [policies](../stsbot/policies.py), [policy_io](../stsbot/policy_io.py). Deney araçları ve test eşleştirmeleri [proje haritasında](../Project_map.md) listelenmiştir.

## 4. Mock aşamasında ne öğrendik

İlk PPO geliştirme koşularında tek bir model 50 mock validasyon koşusunun tamamını bitirdi. **50/50 gözlemi, genel veya gerçek oyun başarısının %100 olduğu anlamına gelmez.** Mock ortam beş oyuncak savaştan oluşur; gerçek kart mekaniğini ve Act 1 zorluğunu temsil etmez.

DQN CartPole ve maskeleme doğruluk kontrollerinde çalıştı; fakat standart mock görevinde başarı sınırlı kaldı. Uzun eğitim, epsilon süresi, girdi boyutu, başarılı geçişleri koruma, öğrenme oranı ve hedef ağ sıklığı gibi teşhis deneyleri yapıldı. Bazı azaltılmış girdili koşularda ilerleme görüldü; bunlar standart tam gözlemli final karşılaştırması sayılmadı. Bazı tarihsel koşularda gizli ReLU aktivasyonlarının sönmesi de tespit edildi. Bu bulgu bütün DQN başarısızlıklarını tek başına açıklamaz.

Sonrasında üç yöntem × beş seed ile ortak mock çalışması yapıldı. Her model 716.800 Faz 1 + 307.200 Faz 2 adımı aldı. Aynı 200 mock test seed’inde Act 1 tamamlama:

| Yöntem | Beş eğitim seed’i üzerinden ortalama ± örnek standart sapma |
|---|---:|
| PPO | %0 |
| DQN | %0 |
| Asymmetric PPO | %67,50 ± 33,61 |
| Random | %0 |

Bu deney, önceki uzun/tuned PPO koşusuyla aynı checkpoint veya bütçe değildir. Sonuçların farklı olması çelişki değildir. Geçmiş geliştirme/ayar arama bütçeleri de geriye dönük eşitlenmiş değildir.

Mock’ta %100 veren PPO modeli gerçek simülatörde 10.000 farklı seed’de ayrıca denendi: **39 tamamlama (%0,39)**, ortalama kat **8,17**. Geçersiz aksiyon, çalışma hatası ve truncation görülmedi. Bu aktarım deneyi, mock başarısının gerçek oyuna taşınmadığını gösterdi.

Kaynak: [10.000 koşu özeti](results/ppo_real_transfer_10000_20261207/summary.json).

## 5. Gerçek simülatöre geçiş ve hız ölçümü

Yeni ekip kodu ve verileri alındıktan sonra simülatör, gerçek ortam, maskeler, Faz 1 başlangıçları ve ölçüm adaptörleri tekrar kontrol edildi. 20 koşuluk kontrolde heuristik 13/20, random 0/20 tamamladı; 20 deterministik replay birebir eşleşti.

Eski ve yeni sürüm ayrıca aynı 200 eğitim seed’inde heuristikle karşılaştırıldı:

| Sürüm | Act 1 tamamlama | Ortalama kat |
|---|---:|---:|
| Eski kod/veri | 5/200 — %2,5 | 11,33 |
| Yeni kod/veri | 133/200 — %66,5 | 15,84 |

Bu, kod ve ölçüm tablolarının **birlikte** etkisidir. Tek tek kart değerlerinin veya planlayıcı parametresinin katkısını ayırmaz. Kaynak: [önce/sonra karşılaştırması](results/heuristic_before_after_20261207/comparison.json).

Gerçek ortamda PPO, asymmetric PPO ve DQN için Faz 1 ve Faz 2’de 4.096’şar adımlık pilotlar yapıldı. Adım sayıları ve checkpoint yeniden yükleme sonuçları doğrulandı. Bu kadar kısa koşular, özellikle yalnızca beş validasyon seed’iyle, yöntemlerin yakınsadığını kanıtlamaz. DQN pilotunda ödül geriledi.

PPO’nun eşit 4.096 geçişlik hız benchmark’ında rollout toplamı 2.048 geçişte tutuldu:

| Paralel ortam | Eğitim adımı/sn | Kurulum, validasyon ve reload dahil toplam süre |
|---|---:|---:|
| 1 | 1.768 | 7,88 sn |
| 4 | 2.004 | 8,70 sn |
| 8 | 2.447 | 9,40 sn |

Sekiz ortam eğitim sırasında daha hızlıdır; kısa koşularda süreç açma maliyeti ağır basar. Bu ölçüm uzun eğitim süresinin garantisi değildir. Kaynaklar: [pilotlar](results/real_pilot_v3_20261207/summary.json), [bağımsız benchmark](results/real_vector_benchmark_isolated_20261207/summary.json).

## 6. Davranış klonlama ile başlangıç

Heuristik ajanla gerçek simülatörde **2.000 ayrı oyun seed’i** oynatıldı. Bütün bir oyun aynı kümede kalacak şekilde veri baştan ayrıldı:

| Küme | Koşu | Hamle örneği |
|---|---:|---:|
| Eğitim | 1.600 | 186.457 |
| Validasyon | 400 | 47.349 |
| Toplam | 2.000 | 233.806 |

Public gözlemler float32, maskeler boolean ve aksiyonlar tamsayı olarak kayıpsız sıkıştırılmış NPZ dosyalarına yazıldı. Private critic girdisi, draw order veya ham RNG durumu öğrenci girdisi olarak saklanmadı. Başarısız koşular da tutuldu. Truncation durumunda actor etiketi korunur, fakat sıfır bootstrap varsayımıyla yanlış critic hedefi kullanılmaması için dönüş hedefi geçersiz işaretlenir.

2.000 dosyanın hash’leri, maske–aksiyon uyumu ve dönüş hesapları doğrulandı. Seed’lerin iki küme arasında, ayrılmış takım seed’leriyle ve pilot seed’leriyle çakışmadığı kontrol edildi. Kaynak: [veri denetimi](results/bc_demonstrations_2000_20261207/audit.json).

İlk aşamada yalnızca actor, maskeli çapraz entropiyle eğitildi. Critic değişmedi; PPO güncellemesi yapılmadı. Actor mimarisi 128–128, Adam öğrenme oranı 0,0003 ve batch boyutu 512 idi. Checkpoint, validasyon etiket kaybına göre seçildi.

| Eğitim | Validasyon taklit doğruluğu | İlk 100 validasyon koşusunda tamamlama |
|---|---:|---:|
| Eğitimsiz actor | %18,0 | 4/100 |
| BC 5 epoch | %74,5 | 55/100 |
| BC 20 epoch | %86,8 | 59/100 |
| Aynı 100 seed’de heuristik | Uygulanmaz | 72/100 |

Taklit doğruluğundaki artış koşu başarısına aynı oranda yansımadı. Olası açıklama, küçük hamle hatalarının öğrenciyi öğretmenin veri dağılımından uzaklaştırmasıdır; bu mekanizma henüz bağımsız bir deneyle ayrıştırılmadı. Klonlamanın öğretmenin başarı oranını garanti edeceği varsayımı doğrulanmadı.

Kaynaklar: [BC 5 epoch](results/bc_actor_20261207/summary.json), [BC 20 epoch](results/bc_actor_20epochs_20261207/summary.json).

## 7. Critic hazırlığı ve PPO ince ayarı

BC 20 epoch checkpoint’inden sonra actor korunarak critic, gösterimlerin geçerli gamma=0,99 dönüş hedefleriyle eğitildi. Üç epoch denendi; validasyon hatası en düşük critic saklandı. MSE yaklaşık **22,31 → 1,92** düştü. Actor’ün bu aşamada değişmediği kontrol edildi.

Ardından değişmemiş gerçek Faz 2 ortamında PPO ince ayarı yapıldı:

| Ayar | Değer |
|---|---:|
| Paralel ortam | 8 |
| Öğrenme oranı | 0,00001 |
| Ortam başına rollout | 256 adım |
| Toplam rollout | 2.048 geçiş |
| Batch / PPO epoch | 256 / 4 |
| Clip / entropy katsayısı / target KL | 0,1 / 0,001 / 0,01 |
| İlk koşu bütçesi | 131.072 adım |
| En iyi checkpoint’ten devam bütçesi | 262.144 adım |

Toplam denenmiş ek bütçe 393.216 adımdır. **Seçilmiş checkpoint bu toplam bütçenin son ağırlıkları değildir.** Validasyon gerilemesi nedeniyle daha erken bir checkpoint korunmuştur. Bu deneyde boss ağırlığı veya yardımcı klonlama kaybı yoktur.

İlk 100 geliştirme seed’inde en iyi sonuç 65/100 oldu; heuristik 72/100 idi. Sonra aynı model ailesi 400 BC-validasyon seed’inde karşılaştırıldı:

| Yöntem | Tamamlama |
|---|---:|
| BC 5 epoch | 207/400 — %51,75 |
| BC 20 epoch | 237/400 — %59,25 |
| BC→PPO | 247/400 — %61,75 |
| Heuristik | 280/400 — %70 |

Bu 400 seed geliştirme validasyonudur; ilk 100’ü tekrar tekrar model seçmek için kullanılmıştır. Sonuçlar final test başarısı gibi sunulamaz. Ayrıca critic hazırlığı ve PPO etkisini ayrı ayrı kesin olarak ölçen tam bir faktöriyel deney yapılmadı. Kaynak: [400 seed karşılaştırması](results/heuristic_challenge_20261207/summary.json).

## 8. Boss yenilgileri ve kontrollü Faz 1 deneyi

BC→PPO modelinin 400 validasyon koşusunda 153 yenilgisi vardı. Bunların **134’ü boss’ta (%87,6)** gerçekleşti: Guardian 67, Hexaghost 44, Slime Boss 23. Normal savaşlarda 8, elite’lerde 11 yenilgi görüldü. Ana darboğazın boss olduğu bu modelde de doğrulandı.

Aynı checkpoint’ten iki kol başlatıldı. Her biri 65.536 adım, aynı PPO ayarları ve aynı eğitim RNG seed’leriyle çalıştı. Yalnızca savaş türü örnekleme olasılıkları değişti. Faz 1 paneli, kaynak oyun seed’leri eğitimden ayrılmış başlangıçlardan oluşturuldu. Son sabit bütçe ağırlıkları değerlendirildi; iki kol için farklı checkpoint araması yapılmadı.

| Kol | Normal / elite / boss | Act 1 tamamlama | Ayrı boss paneli |
|---|---|---:|---:|
| Başlangıç modeli | Ek eğitim yok | 247/400 — %61,75 | 25/40 |
| Standart Faz 1 | %50 / %25 / %25 | 250/400 — %62,50 | 25/40 |
| Boss ağırlıklı Faz 1 | %20 / %20 / %60 | 249/400 — %62,25 | 26/40 |

Boss ağırlıklı modelin boss yenilgileri 134’ten 129’a düştü, fakat boss dışı yenilgileri 19’dan 22’ye çıktı. Standart kola karşı eşleşmiş 26 iyileşme ve 27 gerileme vardı. **Bu bütçe ve tek eğitim seed’inde boss ağırlığının net avantajı gösterilemedi.** Bu ayarı varsayılan yapmak için yeterli kanıt yoktur. Kaynak: [boss deneyi](results/boss_ablation_20261207/summary.json).

## 9. Resmî 200 final test seed’i

Kullanıcının isteğiyle, geliştirme sonunda checkpoint’ler ve hash’leri testten önce sabitlendi. Beş model, heuristik ve random ajan resmî 200 test seed’inde bir kez değerlendirildi. Bu sonuçlardan sonra aynı test kümesiyle ayar seçilmemelidir.

| Yöntem | Tamamlama | Oran |
|---|---:|---:|
| Random | 0/200 | %0 |
| Heuristik | 122/200 | %61 |
| BC 5 epoch | 104/200 | %52 |
| BC 20 epoch | 117/200 | %58,5 |
| BC→PPO | 124/200 | %62 |
| Ek standart Faz 1 | 117/200 | %58,5 |
| Ek boss ağırlıklı Faz 1 | 123/200 | %61,5 |

BC→PPO sayısal olarak heuristikten iki koşu daha fazla tamamladı. Aynı seed’lerde 25 kez heuristik başarısızken model başarılı, 23 kez model başarısızken heuristik başarılıydı. İki yönlü exact McNemar testi **p ≈ 0,885** verdi. Bu fark, üstünlük iddiasını desteklemez. Birden fazla model birlikte değerlendirildiğinden küçük sıralama farkları ayrıca temkinli yorumlanmalıdır.

Final BC→PPO modelinin 76 yenilgisinin 64’ü boss’tadır: Guardian 27, Hexaghost 27, Slime Boss 10. Boss darboğazı final sette de sürmektedir.

400 validasyonda heuristiğin %70, final sette %61 olması farklı seed dağılımları ve örnekleme değişkenliğiyle uyumludur; aynı modelin bozulduğunu tek başına göstermez. Validasyon ve test oranları birbiri yerine kullanılmamalıdır.

Her model tek eğitim seed’ine dayanır. Dolayısıyla burada beş eğitim seed’i üzerinden ortalama ± standart sapma raporlanamaz. Kaynaklar: [final sonuçlar](results/final_bc_test_200_20261207/summary.json), [test öncesi sabitlenmiş girdiler](results/final_bc_test_200_20261207/frozen_inputs.json).

## 10. Sorunlar ve henüz tamamlanmayan işler

| Sorun veya eksik | Kanıt ve etkisi |
|---|---|
| Boss başarısı | Geliştirme ve testte yenilgilerin çoğu boss’ta. Özellikle Guardian ve Hexaghost zorlayıcı. |
| Taklit ile oyun başarısı arasındaki fark | %86,8 hamle taklit doğruluğu tek başına öğretmenin koşu başarısını yakalamadı. |
| RL kararlılığı | Devam eğitiminde son checkpoint’ler gerileyebiliyor. En iyi checkpoint’i korumak gerekli. |
| Boss ağırlığının sınırlı katkısı | Tek-savaş panelindeki küçük artış tam koşularda belirgin kazanca dönüşmedi. |
| DQN ve asymmetric PPO’nun gerçek ortam kapsamı | Bağlantı ve kısa pilotlar var; uzun, adil, beş seed’lik gerçek ortam çalışması yok. |
| Saf PPO kontrolü | Gerçek ortamda yeterli bütçeli saf PPO ile BC→PPO karşılaştırması tamamlanmadı. |
| Eğitim bütçesi adaleti | BC gösterim toplama, gözetimli eğitim ve critic hazırlığı ek maliyetlerdir. Saf PPO/DQN bütçesine dahil edilmeden adil üstünlük çıkarılamaz. |
| Final test kullanımı | Resmî 200 seed artık kullanıldı. Bu sonuçlarla geliştirilen sonraki yöntemler için bağımsız yeni test planı gerekir. |
| Genellenebilirlik | Tek eğitim seed’i ve tekrar kullanılan geliştirme validasyonu güçlü yöntem üstünlüğü iddiasına yetmez. |
| Canlı oyun demosu | Simülatör sonuçları var; mevcut modelin canlı oyun istemcisindeki uçtan uca başarısı bu çalışmada doğrulanmadı. |

Rapor hazırlanırken güncel kodla tekrarlanan toplu test çalışması **143 geçti, 1 atlandı, 3 subtest geçti** sonucunu verdi. Atlanan test isteğe bağlı uzun CartPole öğrenme kontrolüdür. Final-test scripti ayrıca yedi ajan/model koşusunu tamamladı. Geçen yazılım testleri, yüksek oyun başarı oranının kanıtı değildir.

## 11. Önerilen sonraki çalışma

1. Mevcut checkpoint, kod, veri hash’leri ve sonuçları arşivleyerek bu deney sürümünü sabitlemek. Yeni scriptler ve sonuçların tamamı otomatik olarak GitHub’a gönderilmiş değildir; commit/push kapsamı ayrıca kontrol edilmelidir.
2. Yeni ayar denemelerini mevcut geliştirme validasyonunda sürdürmek; kullanılmış resmî test sonuçlarına göre ayar seçmemek. Yeni final deney ailesi için ekipçe bağımsız test planı tanımlamak.
3. Boss karar hatalarını hamle düzeyinde incelemek: örneğin hangi HP/deste durumlarında, hangi kart ve hedef seçimleriyle yenilgi geldiğini karşılaştırmak. Şu anki karşılaşma sayımları davranışın nedenini tek başına açıklamıyor.
4. BC→PPO, saf PPO, DQN ve asymmetric PPO için gösterim maliyeti dahil açık ve adil bütçe protokolü kurmak; uygulanabilir yöntemleri birden fazla eğitim seed’iyle tekrarlamak.
5. Demo politikasını testteki iki koşuluk sıralamaya göre kesin kazanan ilan etmeden; validasyon, kararlılık ve canlı adaptör uyumuyla birlikte belirlemek.

## 12. Dosyaları okuyacak kişi için başlangıç noktaları

| İhtiyaç | Dosya |
|---|---|
| Kod ve test sahipliği | [Project_map.md](../Project_map.md) |
| Gerçek eğitim pilotu | [real_training.py](../stsbot/experiments/real_training.py) |
| Gösterim toplayıcı | [collect_bc.py](../stsbot/experiments/collect_bc.py) |
| Actor klonlama | [behavior_clone.py](../stsbot/experiments/behavior_clone.py) |
| Critic hazırlığı ve PPO | [bc_finetune.py](../stsbot/experiments/bc_finetune.py) |
| Boss katkı deneyi | [boss_ablation.py](../stsbot/experiments/boss_ablation.py) |
| Sabit final karşılaştırması | [final_bc_test.py](../stsbot/experiments/final_bc_test.py) |
| Nihai sayısal sonuç | [final test summary.json](results/final_bc_test_200_20261207/summary.json) |

Raporda kullanılan küçük JSON özetlerinin kopyaları `report/results/` altında paylaşılır. Ham koşu verileri, gösterim dosyaları ve checkpoint’ler yerel `runs/` klasöründe kalır; bu büyük dosyalar ayrıca paylaşılmadan deneyler bütünüyle yeniden analiz edilemez.
