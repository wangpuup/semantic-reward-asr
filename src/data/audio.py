"""Read the audio of one manifest row as mono float32 at 16 kHz."""
import os
import numpy as np

SR = 16000


def num_samples(path):
    """Length of an audio file at 16 kHz, from the header only."""
    import soundfile as sf
    info = sf.info(path)
    return int(round(info.frames * SR / info.samplerate))


def load_audio(row, root=""):
    """row['wav'] is an audio file (wav/flac; optional row['start'], row['end'] in seconds) or a Kaldi
    'file.ark:offset' entry. Relative paths are resolved against `root`."""
    spec = row["wav"]
    path, _, off = spec.rpartition(":")
    if path and off.isdigit():                                   # Kaldi ark entry
        import kaldiio
        sr, wav = kaldiio.load_mat(f"{os.path.join(root, path)}:{off}")
        wav = wav.astype(np.float32) / 32768.0 if wav.dtype == np.int16 else wav.astype(np.float32)
    else:
        import soundfile as sf
        f = os.path.join(root, spec)
        sr = sf.info(f).samplerate
        start = int(round(row["start"] * sr)) if row.get("start") is not None else 0
        stop = int(round(row["end"] * sr)) if row.get("end") is not None else None
        wav, sr = sf.read(f, start=start, stop=stop, dtype="float32", always_2d=True)
        wav = wav.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        wav = resample_poly(wav, SR, sr).astype(np.float32)
    return wav
