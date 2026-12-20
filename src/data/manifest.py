"""Build the jsonl manifests (one line per utterance) that every later stage reads.

Two kinds of source, chosen by data.corpus:
  kaldi (default)   an ESPnet/Kaldi recipe: data.kaldi_root + splits.<split>.kaldi_dir, each holding
                    wav.scp, text, utt2spk, utt2num_samples
  a corpus name     a raw corpus read by a loader in src/data/corpora (myst, cmu_kids, jasmin, uaspeech, torgo):
                    data.root + optional data.options; several corpora can be mixed with data.sources

Manifest row: utt_id, wav (+ start, end), n_samples, text (normalized), speaker, group, corpus, split, feat.
"""
import argparse, json, os, random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import yaml
from src.data.audio import SR, num_samples
from src.data.corpora import get_loader
from src.data.normalize import normalize


def read_kv(path):
    out = {}
    with open(path) as f:
        for line in f:
            k, _, v = line.rstrip("\n").partition(" ")
            out[k] = v
    return out


def kaldi_rows(cfg, split, spec):
    d = os.path.join(cfg["data"]["kaldi_root"], spec["kaldi_dir"])
    wav, text, spk = read_kv(f"{d}/wav.scp"), read_kv(f"{d}/text"), read_kv(f"{d}/utt2spk")
    nsamp = read_kv(f"{d}/utt2num_samples")
    return [{"utt_id": u, "wav": wav[u], "n_samples": int(nsamp[u]), "text": text[u], "speaker": spk[u],
             "group": "", "corpus": "kaldi", "split": split}
            for u in sorted(wav) if not (spec.get("exclude_prefix") and u.startswith(spec["exclude_prefix"]))]


def assign_splits(rows, opt):
    """Give a split to rows that have none, then make a dev set from train if the corpus has none.

    by: speaker   whole speakers go to dev/test (speaker-independent), chosen per group so every group is covered
    by: utterance random utterances go to dev/test (the same speakers appear in all splits)
    dev_speakers / test_speakers: explicit lists, override the random choice.
    """
    by, seed = opt.get("by", "speaker"), opt.get("seed", 0)
    frac = {"dev": opt.get("dev", 0.1), "test": opt.get("test", 0.1)}
    fixed = {s: set(map(str, opt.get(f"{s}_speakers", []))) for s in ("dev", "test")}

    def carve(pool, targets):
        for r in pool:
            r["split"] = next((s for s in targets if r["speaker"] in fixed[s]), "train")
        free = [r for r in pool if r["split"] == "train"]
        targets = [s for s in targets if not fixed[s]]
        if by == "speaker":
            per_group = defaultdict(set)
            for r in free:
                per_group[r["group"]].add(r["speaker"])
            for g in sorted(per_group):
                spk = sorted(per_group[g]); random.Random(f"{seed}{g}").shuffle(spk)
                i = 0
                for s in targets:
                    n = max(1, round(frac[s] * len(spk))) if len(spk) > len(targets) else 0
                    chosen = set(spk[i:i + n]); i += n
                    for r in free:
                        if r["group"] == g and r["speaker"] in chosen:
                            r["split"] = s
        else:
            idx = list(range(len(free))); random.Random(seed).shuffle(idx)
            i = 0
            for s in targets:
                n = round(frac[s] * len(free))
                for j in idx[i:i + n]:
                    free[j]["split"] = s
                i += n

    unsplit = [r for r in rows if r["split"] is None]
    if unsplit:
        carve(unsplit, ["dev", "test"])
    if not any(r["split"] == "dev" for r in rows):
        carve([r for r in rows if r["split"] == "train"], ["dev"])
    return rows


def corpus_rows(cfg):
    data = cfg["data"]
    sources = data.get("sources") or [{"corpus": data["corpus"], "root": data["root"], "options": data.get("options", {})}]
    rows = []
    for src in sources:
        part = get_loader(src["corpus"])(src["root"], **(src.get("options") or {}))
        for r in part:
            r["corpus"] = src["corpus"]
        print(f"{src['corpus']}: {len(part)} transcribed utterances found", flush=True)
        rows += assign_splits(part, data.get("split", {}))
    with ThreadPoolExecutor(16) as ex:                       # durations from the file headers
        todo = [r for r in rows if r.get("end") is None]
        for r, n in zip(todo, ex.map(lambda r: _safe_len(r["wav"]), todo)):
            r["n_samples"] = n
    for r in rows:
        if r.get("end") is not None:
            r["n_samples"] = int(round((r["end"] - r["start"]) * SR))
    return rows


def _safe_len(path):
    try:
        return num_samples(path)
    except Exception:
        return 0                                             # unreadable file -> dropped by the length filter


def build(cfg):
    data = cfg["data"]
    is_kaldi = data.get("corpus", "kaldi") == "kaldi" and not data.get("sources")
    lo, hi = int(data.get("min_seconds", 0.1) * SR), int(data["max_seconds"] * SR)
    all_rows = None if is_kaldi else corpus_rows(cfg)
    os.makedirs(data["manifest_dir"], exist_ok=True)
    for split, spec in data["splits"].items():
        spec = spec or {}
        rows = kaldi_rows(cfg, split, spec) if is_kaldi else [r for r in all_rows if r["split"] == split]
        for r in rows:
            r["text"] = normalize(r["text"])
        rows = sorted((r for r in rows if r["text"] and lo <= r["n_samples"] <= hi), key=lambda r: r["utt_id"])
        n_max = spec.get("max_utts")
        if n_max and len(rows) > n_max:
            if data.get("subset_seed") is not None:          # random subset (covers all speakers) instead of the first N
                rows = sorted(random.Random(data["subset_seed"]).sample(rows, n_max), key=lambda r: r["utt_id"])
            else:
                rows = rows[:n_max]
        for r in rows:
            r["feat"] = os.path.join(data["feature_dir"], split, r["utt_id"] + ".npy")
        out = os.path.join(data["manifest_dir"], f"{split}.jsonl")
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        hours = sum(r["n_samples"] for r in rows) / SR / 3600
        groups = ", ".join(f"{g or '-'}: {n}" for g, n in sorted(Counter(r["group"] for r in rows).items()))
        print(f"{split}: {len(rows)} utts, {hours:.1f} h, {len({r['speaker'] for r in rows})} speakers  [{groups}] -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    build(yaml.safe_load(open(a.config)))
