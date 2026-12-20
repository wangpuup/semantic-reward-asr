"""My Science Tutor (MyST) children's conversational speech, English, grades 3-5 (LDC2021S05).

root/data/{train,development,test}/<student>/<session>/<utt>.flac with <utt>.trn next to it.
Only utterances that have a transcript are used (about half of the corpus is untranscribed).
"""
import os, re

_SPLIT = {"train": "train", "development": "dev", "test": "test"}
_BAD = re.compile(r"<\s*(DISCARD|NO[ _]*SIGNAL|NO[ _]*VOICE)\s*>", re.I)   # nothing usable in the recording
_TAG = re.compile(r"<[^>]*>")                                              # <BREATH>, <NOISE>, <SIDE_SPEECH>, ...
_MARK = re.compile(r"\(\(|\)\)|[*+]")                                      # (( uncertain )), *, + (truncations)


def clean(t):
    t = t.replace("\u2019", "'").replace("\u2018", "'")          # curly apostrophes -> plain, so "I'M" stays one word
    return " ".join(_MARK.sub(" ", _TAG.sub(" ", t)).split())


def load(root, **_):
    rows = []
    for name, split in _SPLIT.items():
        for d, _dirs, files in os.walk(os.path.join(root, "data", name)):
            have = set(files)
            for f in files:
                if not f.endswith(".trn"):
                    continue
                utt = f[:-4]
                audio = next((utt + e for e in (".flac", ".wav") if utt + e in have), None)
                if audio is None:
                    continue
                raw = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
                if _BAD.search(raw):
                    continue
                rows.append({"utt_id": utt, "wav": os.path.join(d, audio), "text": clean(raw),
                             "speaker": utt.split("_")[1], "group": "child_grade3-5", "split": split})
    return rows
