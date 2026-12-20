"""JASMIN-CGN: Dutch and Flemish speech of children, non-native speakers and elderly people.

root/audio/wav/<component>/<lang>/<rec>.wav          long recordings, 16 kHz
root/annot/text/ort/<component>/<lang>/<rec>.ort     Praat TextGrid (short format, latin-1) with time-stamped utterances
root/meta/text/<lang>/recordings.txt                 recording -> speaker, component, group, age, gender

components: comp-q = read speech, comp-p = human-machine dialogue;  lang: nl = Netherlands, vl = Flanders.
Options: lang, components, groups (lists) select a subset; drop_unintelligible removes utterances with "xxx".
There is no official split: src/data/manifest.py makes a speaker-independent one, stratified by group.
"""
import csv, os, re

GROUPS = {"1": "child_7-11", "2": "child_12-16", "3": "nonnative_child", "4": "nonnative_adult", "5": "elderly"}
_CODE = re.compile(r"\*[a-z]+\b")        # CGN word codes: *a broken-off, *u mispronounced, *v foreign, *d dialect, ...
_NONSPEECH = re.compile(r"\b(ggg|xxx)\b", re.I)


def read_textgrid(path):
    """Yield (tier_name, start, end, text) for every interval of a short-format TextGrid."""
    lines = [l.strip() for l in open(path, encoding="latin-1").read().splitlines()]
    i = lines.index("<exists>") + 1
    n_tiers = int(lines[i]); i += 1
    for _ in range(n_tiers):
        kind, name = lines[i].strip('"'), lines[i + 1].strip('"')
        n = int(lines[i + 4]); i += 5
        for _ in range(n):
            if kind == "IntervalTier":
                yield name, float(lines[i]), float(lines[i + 1]), lines[i + 2].strip('"')
                i += 3
            else:                         # TextTier: time + mark
                i += 2


def load(root, lang=("nl", "vl"), components=("comp-q", "comp-p"), groups=("1", "2", "3", "4", "5"),
         drop_unintelligible=True, **_):
    groups = {str(g) for g in groups}
    rows = []
    for lg in lang:
        with open(os.path.join(root, "meta", "text", lg, "recordings.txt"), encoding="latin-1") as f:
            meta = {r["Root"]: r for r in csv.DictReader(f, delimiter="\t")}
        for comp in components:
            ort_dir = os.path.join(root, "annot", "text", "ort", comp, lg)
            for fn in sorted(os.listdir(ort_dir)):
                rec = fn[:-4]
                m = meta.get(rec)
                wav = os.path.join(root, "audio", "wav", comp, lg, rec + ".wav")
                if not fn.endswith(".ort") or m is None or m["Group"] not in groups or not os.path.exists(wav):
                    continue
                for tier, start, end, text in read_textgrid(os.path.join(ort_dir, fn)):
                    if tier != m["SpeakerID"] or not text.strip():
                        continue
                    if drop_unintelligible and re.search(r"\bxxx\b", text, re.I):
                        continue
                    text = " ".join(_NONSPEECH.sub(" ", _CODE.sub("", text)).split())
                    rows.append({"utt_id": f"{rec}_{int(round(start * 100)):07d}", "wav": wav, "start": start, "end": end,
                                 "text": text, "speaker": m["SpeakerID"], "group": GROUPS[m["Group"]], "split": None,
                                 "lang": lg, "component": comp})
    return rows
