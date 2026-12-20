"""CMU Kids read speech, English, ages 6-11 (LDC97S63), in a prepared Kaldi-style layout:

root/data/{train,dev,test}/{wav.scp,text,utt2spk}, wav.scp paths absolute or relative to root.
The speaker id starts with the gender letter (f/m).
"""
import os


def _kv(path):
    with open(path) as f:
        return dict(l.rstrip("\n").split(" ", 1) for l in f if " " in l)


def load(root, **_):
    rows = []
    for split in ("train", "dev", "test"):
        d = os.path.join(root, "data", split)
        wav, text, spk = _kv(f"{d}/wav.scp"), _kv(f"{d}/text"), _kv(f"{d}/utt2spk")
        for utt in sorted(wav):
            if utt not in text:
                continue
            path = wav[utt] if os.path.isabs(wav[utt]) else os.path.join(root, wav[utt])
            rows.append({"utt_id": utt, "wav": path, "text": text[utt].replace("-", " "),
                         "speaker": spk[utt], "group": "child_6-11", "split": split})
    return rows
