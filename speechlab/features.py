"""VAD, stable-vowel extraction, FFT and MFCC with identical train/test preprocessing."""
import numpy as np
from scipy.fft import dct
from scipy.signal import get_window
from .data import read_wav

FS = 16000
FRAME = 400       # 25 ms
HOP = 160         # 10 ms


def frame_signal(signal, frame=FRAME, hop=HOP):
    y = np.asarray(signal, dtype=float)
    if len(y) < frame:
        y = np.pad(y, (0, frame-len(y)))
    n = 1 + (len(y)-frame)//hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return y[idx]


def segment_speech(y, frame=FRAME, hop=HOP, threshold_ratio=0.12, min_frames=3):
    """Find an energy-active vowel interval with a robust silence-relative threshold.

    Use 10th-percentile noise estimate + 12% of peak dynamic energy. Fill short
    gaps; return full waveform as a conservative fallback on VAD failure.
    """
    x = frame_signal(y, frame, hop)
    energy = np.mean(x*x, axis=1)
    if np.max(energy) <= 1e-12:
        return 0, len(y)
    noise = np.percentile(energy, 10)
    thresh = noise + threshold_ratio * (np.max(energy)-noise)
    active = energy > thresh
    # Fill small holes of at most 2 frames in the central vowel.
    for i in range(1, len(active)-2):
        if active[i-1] and active[i+2]:
            active[i:i+2] = True
    ids = np.flatnonzero(active)
    if len(ids) < min_frames:
        return 0, len(y)
    # Prefer longest activity region, avoid accidental initial clicks.
    pieces = np.split(ids, np.where(np.diff(ids) > 1)[0]+1)
    chosen = max(pieces, key=len)
    start = max(0, int(chosen[0]*hop))
    end = min(len(y), int(chosen[-1]*hop+frame))
    if end-start < frame:
        return 0, len(y)
    return start,end


def stable_segment(y, bounds):
    start,end = bounds
    n = end-start
    return y[start+n//3 : start+2*n//3]


def normalized_frames(y, whole_word=False):
    a,b = segment_speech(y)
    part = y[a:b] if whole_word else stable_segment(y, (a,b))
    frames = frame_signal(part)
    return frames * get_window('hamming', FRAME, fftbins=False)[None,:]


def fft_frames(y, n_fft=512):
    """The requested N_FFT-dimensional two-sided magnitude FFT."""
    return np.abs(np.fft.fft(normalized_frames(y), n=n_fft, axis=1))


def mel_bank(n_fft=512, n_mels=26, sr=FS, fmin=0, fmax=None):
    """HTK mel triangles; explicit implementation avoids hidden library defaults."""
    fmax = sr/2 if fmax is None else fmax
    hz_to_mel = lambda f: 2595*np.log10(1+np.asarray(f)/700)
    mel_to_hz = lambda m: 700*(10**(np.asarray(m)/2595)-1)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin),hz_to_mel(fmax),n_mels+2))
    freqs = np.fft.rfftfreq(n_fft, 1/sr)
    bank = np.zeros((n_mels,len(freqs)))
    for i in range(n_mels):
        l,c,r = edges[i:i+3]
        bank[i] = np.maximum(0,np.minimum((freqs-l)/max(c-l,1e-12),(r-freqs)/max(r-c,1e-12)))
    return bank


def mfcc_frames(y, dims=13, whole_word=False, n_fft=512, n_mels=26):
    """13 static MFCC (C0..C12), optionally deltas and delta-deltas.

    Deltas are a five-frame regression with edge padding. Dynamic derivatives
    for a single utterance are computed before any train/test concatenation.
    """
    if dims not in (13,26,39):
        raise ValueError('dims must be 13, 26 or 39')
    frames = normalized_frames(y, whole_word=whole_word)
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    powers = np.abs(spectrum)**2 / n_fft
    mel = powers @ mel_bank(n_fft, n_mels).T
    coefs = dct(np.log(np.maximum(mel,1e-10)), type=2, axis=1, norm='ortho')[:,:13]
    if dims==13:
        return coefs
    d1 = delta(coefs)
    if dims==26:
        return np.hstack((coefs,d1))
    return np.hstack((coefs,d1,delta(d1)))


def delta(x):
    padded = np.pad(x, ((2,2),(0,0)), mode='edge')
    # conventional symmetric regression window N=2; denominator 2*(1^2+2^2)=10.
    return (padded[3:-1]-padded[1:-3]+2*(padded[4:]-padded[:-4]))/10


def per_file(record, method='fft', n_fft=512, dims=13):
    x = read_wav(record.path)
    if method=='fft':
        return fft_frames(x,n_fft)
    return mfcc_frames(x, dims, whole_word=method=='hmm')
