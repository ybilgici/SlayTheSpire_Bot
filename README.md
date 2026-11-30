# Slay the Spire Botu (CMP4501)

Ironclad, Ascension 0, Act 1'i bitiren bir ajan. Eğitim [sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed) simülatöründe (repo içinde, `sts_lightspeed/`), demo gerçek oyunda ([CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod)).

## Kurulum

```bash
conda create -n sts python=3.11 -y && conda activate sts
pip install -r requirements.txt
cd sts_lightspeed && rm -rf build && cmake -B build -DCMAKE_BUILD_TYPE=Release -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$(which python3)" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build build --target slaythespire -j8 && cd ..
python scripts/smoke_test.py
python -m pytest
```
Simülatör her makinede ayrı derlenir (derlenmiş modül kopyalanamaz). Modül başka bir klasöre düşerse `STS_BUILD_DIR` ortam değişkenini o klasöre ayarlayın.

## Çalıştırma

```bash
python scripts/collect_phase1.py                          # faz 1 başlangıçları (repo'da hazır: data/phase1_starts.json.gz)
python train.py --config configs/ppo.yaml --seed 0        # Yöntem A
python train.py --config configs/ppo_asym.yaml --seed 0   # Bölüm 6 deneyi
python train.py --config configs/dqn.yaml --seed 0        # Yöntem B
python evaluate.py                                        # test
python replay_check.py --selftest 20                      # bağımsız doğrulama
tensorboard --logdir runs
```
Mac'te uyku moduna geçmemesi için: `caffeinate -i python train.py ...`
