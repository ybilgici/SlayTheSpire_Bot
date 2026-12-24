"""CommunicationMod'un başlattığı bot (Adım 3c). stdin'den durum JSON'u okur, karar verir, stdout'a komut yazar.
Savaşta model (models/bc_ppo_final.zip), savaş dışında simülatördeki kurallar (adapter.Adapter).

config.properties:
    command=<repo>/.venv/Scripts/python.exe <repo>/stsbot/real_game/comm_bot.py
    runAtGameStart=true

Model seçimi: komut satırındaki ilk argüman ya da STSBOT_MODEL ortam değişkeni.
    sürüm adı (önerilen): v1 | v2 | v3   -> model + savaş dışı kurallar birlikte (stsbot/versions.py)
    ya da model yolu (kurallar v2 = v1):  models/bc_ppo_final.zip (varsayılan) | models/bc_ppo_improved.zip
    "random" = rastgele politika
    örnek: command=<python> <repo>/stsbot/real_game/comm_bot.py v3
    model yolu + kural sürümü:  comm_bot.py models/stages/v3_bc_only.zip v3   |   comm_bot.py random v3
Ortam değişkenleri (isteğe bağlı):
    STSBOT_SEED    oyunu bu seed ile başlat (boşsa rastgele)

Çıktı: <repo>/logs/live_<zaman>.jsonl (her durum + komut), <repo>/logs/live_<zaman>.log (özet, hatalar).
ÖNEMLİ: stdout CommunicationMod'a aittir; komut dışında hiçbir şey yazılmaz.
"""
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def send(cmd: str) -> None:
    sys.stdout.write(cmd + "\n")
    sys.stdout.flush()


def main():
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    data = open(os.path.join(ROOT, "logs", f"live_{stamp}.jsonl"), "w", encoding="utf-8")
    log = open(os.path.join(ROOT, "logs", f"live_{stamp}.log"), "w", encoding="utf-8")

    def note(s: str) -> None:
        log.write(time.strftime("%H:%M:%S ") + s + "\n")
        log.flush()

    send("ready")
    try:
        from stsbot.real_game.adapter import Adapter, random_policy
        from stsbot import versions
        arg = (sys.argv[1] if len(sys.argv) > 1 else
               os.environ.get("STSBOT_MODEL", os.path.join(ROOT, "models", "bc_ppo_final.zip")))
        version = "v2"                                            # v1 ve v2'nin savaş dışı kuralları aynı
        if arg in versions.VERSIONS:                              # sürüm adı: model + kurallar birlikte
            version, model = arg, versions.VERSIONS[arg]["model"]
        else:
            model = arg
            if len(sys.argv) > 2 and sys.argv[2] in versions.VERSIONS:   # model yolu + kural sürümü
                version = sys.argv[2]
        if model != "random" and not os.path.isabs(model):
            model = os.path.join(ROOT, model)
        if model == "random":
            policy = random_policy()
        else:
            from stsbot import policy_io
            policy = policy_io.load_policy(model)
        bot = Adapter(policy, version=version)
        note(f"model: {model}  kurallar: {version}")
    except Exception:
        note("BAŞLATMA HATASI:\n" + traceback.format_exc())
        raise

    seed = os.environ.get("STSBOT_SEED", "").strip()
    i, last_floor, stopped = 0, None, False
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            note(f"parse hatası: {line[:300]}")
            continue
        if msg.get("error"):
            note(f"CommunicationMod hata: {msg['error']}")
        if stopped or not msg.get("ready_for_command", True):
            continue
        try:
            cmd = bot.decide(msg)
            if cmd and cmd.startswith("start") and seed:
                cmd = f"{cmd} {seed}"
        except Exception:
            note(f"{i} karar hatası:\n{traceback.format_exc()}")
            cmd = "wait 30"
        gs = msg.get("game_state") or {}
        data.write(json.dumps({"i": i, "t": time.time(), "cmd": cmd, "state": msg}) + "\n")
        data.flush()
        if gs.get("floor") != last_floor:
            last_floor = gs.get("floor")
            note(f"kat {last_floor}  HP {gs.get('current_hp')}/{gs.get('max_hp')}  ekran {gs.get('screen_type')}")
        if cmd is None:
            note(f"BİTTİ: {bot.result}  kat {gs.get('floor')}  HP {gs.get('current_hp')}/{gs.get('max_hp')}")
            stopped = True
            continue
        send(cmd)
        i += 1
    data.close()
    log.close()


if __name__ == "__main__":
    main()
