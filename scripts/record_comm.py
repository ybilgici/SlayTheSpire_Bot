"""CommunicationMod kayıt botu (Adım 3a). Komut göndermez: oyunu insan oynar, bu script
CommunicationMod'un gönderdiği her durumu satır satır kaydeder.

Çıktı: <repo>/records/session_<zaman>.jsonl   (her satır: {"i", "t", "screen", "state"})
       <repo>/records/session_<zaman>.log     (özet: hangi ekranlar görüldü, hatalar)

ÖNEMLİ: stdout CommunicationMod'a aittir. "ready" dışında stdout'a hiçbir şey yazılmaz.
"""
import json
import os
import sys
import time
import traceback
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "records")


def screen_of(msg: dict) -> str:
    gs = msg.get("game_state")
    if not msg.get("in_game") or not gs:
        return "MAIN_MENU"
    s = gs.get("screen_type", "?")
    if s == "NONE" and gs.get("room_phase") == "COMBAT":
        return "COMBAT/" + gs.get("room_type", "?")
    if s == "EVENT":
        return "EVENT/" + str(gs.get("screen_state", {}).get("event_id", "?"))
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    data = open(os.path.join(OUT, f"session_{stamp}.jsonl"), "w", encoding="utf-8")
    log = open(os.path.join(OUT, f"session_{stamp}.log"), "w", encoding="utf-8")
    seen = Counter()
    print("ready", flush=True)
    i = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            scr = screen_of(msg)
            seen[scr] += 1
            data.write(json.dumps({"i": i, "t": time.time(), "screen": scr, "state": msg}) + "\n")
            data.flush()
            if seen[scr] == 1:
                log.write(f"{i}\tilk kez: {scr}\n")
            if msg.get("error"):
                log.write(f"{i}\tCommunicationMod hata: {msg['error']}\n")
            log.flush()
            i += 1
        except Exception:
            log.write(f"{i}\tparse hatası: {traceback.format_exc()}\n{line[:500]}\n")
            log.flush()
    log.write("\nözet:\n" + "\n".join(f"{n}\t{s}" for s, n in sorted(seen.items())) + "\n")
    log.close()
    data.close()


if __name__ == "__main__":
    main()
