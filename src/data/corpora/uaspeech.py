"""UA-Speech: isolated words by English speakers with dysarthria (cerebral palsy) plus healthy controls.

root/audio/<spk>/<spk>_<block>_<word>_<mic>.wav and root/audio/control/<spk>/...   (blocks B1-B3, mics M2-M8)
root/mlf/<spk>/<spk>_word.mlf                                                       word labels (HTK MLF)

Every utterance is one word: digits (D), letters (L), commands (C), common words (CW), uncommon words (UW;
different in each block). Standard split: blocks B1 and B3 = train, B2 = test (the same speakers in both).
Options: mics (default one microphone; all seven are recorded at the same time, so they are near-duplicates),
include_control. Group = intelligibility band of the speaker.
"""
import os, re

BAND = {"M04": "very_low", "F03": "very_low", "M12": "very_low", "M01": "very_low",
        "M07": "low", "F02": "low", "M16": "low", "M06": "low",
        "M05": "mid", "M11": "mid", "F04": "mid",
        "M09": "high", "M14": "high", "M10": "high", "M08": "high", "F05": "high"}
_NAME = re.compile(r"^(C?[FM]\d+)_(B\d)_([A-Z]+\d+)_(M\d)$")


def word_table(root):
    """(block, code) -> word for uncommon words, code -> word otherwise, collected from all label files."""
    table = {}
    mlf_root = os.path.join(root, "mlf")
    for spk in sorted(os.listdir(mlf_root)):
        path = os.path.join(mlf_root, spk, f"{spk}_word.mlf")
        if not os.path.isfile(path):
            continue
        lines = [l.strip() for l in open(path, errors="replace")]
        for i, l in enumerate(lines[:-1]):
            m = _NAME.match(os.path.basename(l.strip('"')).rsplit(".", 1)[0]) if l.startswith('"') else None
            if m and lines[i + 1] not in (".", ""):
                _, block, code, _ = m.groups()
                table[(block, code) if code.startswith("UW") else code] = lines[i + 1]
    return table


def load(root, mics=("M5",), include_control=True, **_):
    words, rows = word_table(root), []
    dirs = [os.path.join(root, "audio")] + ([os.path.join(root, "audio", "control")] if include_control else [])
    for base in dirs:
        for spk in sorted(os.listdir(base)):
            d = os.path.join(base, spk)
            if not os.path.isdir(d) or spk == "control":
                continue
            for fn in sorted(os.listdir(d)):
                m = _NAME.match(fn[:-4]) if fn.endswith(".wav") else None
                if not m or m.group(4) not in mics:
                    continue
                _, block, code, _ = m.groups()
                word = words.get((block, code) if code.startswith("UW") else code)
                if word is None:
                    continue
                rows.append({"utt_id": fn[:-4], "wav": os.path.join(d, fn), "text": word, "speaker": spk,
                             "group": "control" if spk.startswith("C") else BAND.get(spk, "unknown"),
                             "split": "test" if block == "B2" else "train", "word_type": re.sub(r"\d+", "", code)})
    return rows
