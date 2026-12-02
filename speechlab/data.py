"""Read the instructor's original speaker-separated 16 kHz WAV layout."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf

VOWELS = ('a', 'e', 'i', 'o', 'u')

@dataclass(frozen=True)
class Record:
    path: Path
    speaker: str
    label: str


def load_manifest(folder: Path):
    folder = Path(folder)
    records = []
    for path in sorted(folder.glob('*/*.wav')):
        label = path.stem.lower()
        if label not in VOWELS:
            raise ValueError(f'Unexpected vowel label: {path}')
        records.append(Record(path, path.parent.name, label))
    if not records:
        raise FileNotFoundError(f'No WAV files in {folder}')
    return records


def read_wav(path, sample_rate=16000):
    signal, rate = sf.read(path, dtype='float64', always_2d=False)
    if signal.ndim != 1:
        raise ValueError(f'Mono required: {path}')
    if rate != sample_rate:
        raise ValueError(f'Expected {sample_rate} Hz, found {rate}: {path}')
    if not np.isfinite(signal).all() or signal.size < 320:
        raise ValueError(f'Invalid audio: {path}')
    return signal


def verify_speakers(train, test):
    overlap = {r.speaker for r in train} & {r.speaker for r in test}
    if overlap:
        raise ValueError(f'Speaker leakage between train and test: {sorted(overlap)}')
