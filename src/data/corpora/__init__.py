"""Corpus loaders. Each loader turns one raw corpus into a list of utterance dicts in a common format.

    load(root, **options) -> list of dict with keys
        utt_id   unique, filesystem-safe id
        wav      absolute path of an audio file (wav / flac)
        text     reference transcript, corpus markup already removed (the shared normalizer runs later)
        speaker  speaker id
        group    label used for the per-group evaluation breakdown (age band, severity, ...)
        split    "train" | "dev" | "test" if the corpus defines it, else None (src/data/manifest.py assigns it)
        start, end   optional, seconds: the utterance is this part of `wav`

Adding a corpus = one module here with a `load` function, registered in CORPORA below.
"""
import importlib

CORPORA = ("myst", "cmu_kids", "jasmin", "uaspeech", "torgo")


def get_loader(name):
    if name not in CORPORA:
        raise ValueError(f"unknown corpus '{name}'; available: kaldi, {', '.join(CORPORA)}")
    return importlib.import_module(f"src.data.corpora.{name}").load
