"""TORGO: English speakers with dysarthria (cerebral palsy / ALS) and matched controls (LDC2012S02).

<anywhere under root>/data/<spk>/Session*/{wav_headMic,wav_arrayMic}/NNNN.wav with prompts/NNNN.txt
Speakers F01, M03, ... have dysarthria; FC01, MC02, ... are controls. root may be the folder that holds the
four LDC discs. Prompts are single words, sentences, or instructions; instructions ("[say Ah for 5 seconds]")
and picture descriptions (an image path, no transcript) are skipped, and "tear [as in tear up that paper]"
is reduced to "tear".
Options: mics = order of preference, one recording per prompt is kept (keep_all_mics: true keeps both);
min_words = 2 keeps sentences only. There is no official split: src/data/manifest.py makes one.
"""
import os, re

_HINT = re.compile(r"\[[^\]]*\]")


def prompt_text(raw):
    raw = raw.strip()
    if not raw or raw.startswith("[") or "/" in raw or raw.lower().endswith((".jpg", ".png")) or raw == "xxx":
        return None
    return " ".join(_HINT.sub(" ", raw).split()) or None


def load(root, mics=("headMic", "arrayMic"), keep_all_mics=False, min_words=1, **_):
    rows = []
    for d, dirs, _files in os.walk(root):
        if "prompts" not in dirs:
            continue
        session, spk = os.path.basename(d), os.path.basename(os.path.dirname(d))
        for fn in sorted(os.listdir(os.path.join(d, "prompts"))):
            if not fn.endswith(".txt"):
                continue
            text = prompt_text(open(os.path.join(d, "prompts", fn), errors="replace").read())
            if text is None or len(text.split()) < min_words:
                continue
            for mic in mics:
                wav = os.path.join(d, f"wav_{mic}", fn[:-4] + ".wav")
                if os.path.exists(wav):
                    rows.append({"utt_id": f"torgo_{spk}_{session}_{mic}_{fn[:-4]}", "wav": wav, "text": text,
                                 "speaker": spk, "group": "control" if "C" in spk else "dysarthric", "split": None,
                                 "utt_type": "word" if len(text.split()) == 1 else "sentence"})
                    if not keep_all_mics:
                        break
    return rows
