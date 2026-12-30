"""Keyword spotting without neural networks. Inference needs NumPy only.

    python kws.py clip.wav            # 16 kHz mono 16-bit

Every feature below is a fixed formula. The model file only holds a linear projection and the weights of a
degree-2 polynomial, both solved in closed form by train.py. The same feature code runs on NumPy (here and in
the browser) and on PyTorch tensors (train.py, only to batch the arithmetic on a GPU).
"""
import os
import sys
import wave

import numpy as np

LABELS = "yes no up down left right on off stop go _silence_ _unknown_".split()
RATE, BANDS, FRAMES, NFFT, HOP = 16000, 40, 101, 512, 160
SILENCE_BONUS = 0.3


# ---- fixed matrices ------------------------------------------------------------------------------------------

def mel_bank(low=20, high=7600):
    """Triangular mel filters, each normalised to unit sum: bands x FFT bins."""
    hz, mel = np.linspace(0, RATE/2, NFFT//2+1), lambda h: 2595*np.log10(1+h/700)
    edge = 700*(10**(np.linspace(mel(low), mel(high), BANDS+2)/2595)-1)
    bank = np.stack([np.clip(np.minimum((hz-l)/(c-l), (r-hz)/(r-c)), 0, None)
                     for l, c, r in zip(edge, edge[1:], edge[2:])])
    return bank/bank.sum(1, keepdims=True)


def blur(n):
    """[1 4 6 4 1]/16 smoothing with repeated edges."""
    m = np.zeros((n, n))
    for k, g in enumerate((1, 4, 6, 4, 1)):
        np.add.at(m, (np.arange(n), np.clip(np.arange(n)+k-2, 0, n-1)), g/16)
    return m


def triangles(cells, n):
    """Overlapping triangular pooling windows."""
    centre = (np.arange(cells)+.5)*n/cells-.5
    w = np.maximum(1-abs(np.arange(n)-centre[:, None])*cells/n, 0)
    return w/w.sum(1, keepdims=True)


def boxes(cells, n):
    """Plain averaging over (almost) equal cells."""
    a = np.arange(n)
    w = np.stack([(a >= i*n//cells) & (a < -(-(i+1)*n//cells)) for i in range(cells)]).astype(float)
    return w/w.sum(1, keepdims=True)


def halve(n):
    """Three-point average at every second position."""
    return (abs(np.arange(n)-np.arange(0, n, 2)[:, None]) <= 1)/3


class Features:
    """log-mel picture -> centre and stretch the word -> gradient directions and their co-occurrences."""

    def __init__(self, xp=np, to=lambda a: a.astype("f4") if a.dtype.kind == "f" else a):
        self.xp, self.to = xp, to
        at = np.abs(np.arange(FRAMES)[:, None]*HOP+np.arange(NFFT)-NFFT//2)            # reflected at both ends
        self.at = to(np.where(at >= RATE, 2*(RATE-1)-at, at))
        window = np.zeros(NFFT)
        window[56:456] = .5-.5*np.cos(2*np.pi*np.arange(400)/400)
        self.window, self.mel, self.time = to(window), to(mel_bank().T), to(np.arange(FRAMES)*1.)
        self.shrink = to(halve(BANDS)), to(halve(FRAMES).T)
        self.density = to(boxes(20, BANDS)), to(boxes(25, FRAMES).T)
        self.fine = self.gradient_kit(BANDS, FRAMES, 8, 9, 14)
        self.coarse = self.gradient_kit(20, 51, 8, 8, 12)
        self.pairs = self.gradient_kit(BANDS, FRAMES, 6, 5, 8)

    def gradient_kit(self, bands, frames, directions, rows, cols):
        bf, bt, angle = blur(bands), blur(frames), np.arange(directions)*2*np.pi/directions
        return [self.to(m) for m in (bf[2:]-bf[:-2], bt[1:-1].T, bf[1:-1], (bt[2:]-bt[:-2]).T,
                np.sin(angle)[:, None, None], np.cos(angle)[:, None, None],
                triangles(rows, bands-2), triangles(cols, frames-2).T)]

    def unit(self, v):
        v = v.reshape(len(v), -1)
        return v/self.xp.sqrt((v*v).sum(1)[:, None]).clip(1e-6)

    def logmel(self, x):
        """Log-mel picture of each clip, normalised by that clip's own mean and spread."""
        x = x/32768
        x = x-x.mean(1)[:, None]
        x = self.xp.concatenate([x[:, :1], x[:, 1:]-.97*x[:, :-1]], 1)
        power = self.xp.abs(self.xp.fft.rfft(x[:, self.at]*self.window))**2
        pic = self.xp.log(self.xp.swapaxes(power@self.mel, 1, 2)+1e-5)
        pic = pic-pic.mean((1, 2))[:, None, None]
        spread = self.xp.sqrt((pic*pic).sum((1, 2))/(BANDS*FRAMES-1))
        return pic/(spread+.5)[:, None, None]

    def align(self, pic):
        """Rule: put the energy centroid in the middle and go half way towards a standard duration."""
        t, loud = self.time, pic.mean(1)
        loud = (loud-self.xp.quantile(loud, .5, 1)[:, None]).clip(0)**3+1e-6
        centre = ((loud*t).sum(1)/loud.sum(1))[:, None]
        width = self.xp.sqrt((loud*(t-centre)**2).sum(1)/loud.sum(1))[:, None]
        source = ((t-(FRAMES-1)/2)*(width/14).clip(.6, 1.7)**.5+centre).clip(0, FRAMES-1)
        return pic@(1-self.xp.abs(source[:, None, :]-t[:, None])).clip(0)               # linear interpolation

    def gradients(self, pic, kit):
        """Strength of the smoothed picture's slope in each direction: clips x directions x bands x frames."""
        df, st, sf, dt, sin, cos = kit[:6]
        return (((df@pic@st)[:, None]*sin+(sf@pic@dt)[:, None]*cos).clip(0))**1.5

    def histogram(self, pic, kit):
        return self.unit(self.xp.sqrt((kit[6]@self.gradients(pic, kit)@kit[7]).clip(0)))

    def cooccurrence(self, pic, kit):
        """Which direction follows which, three cells away in time and/or frequency, in each region."""
        g, (rows, cols), out = self.xp.sqrt(self.gradients(pic, kit)), kit[6:], []
        bands, frames = g.shape[2:]
        for f, t in ((0, 3), (3, 0), (3, 3), (-3, 3)):
            a, b = slice(max(-f, 0), bands-max(f, 0)), slice(max(f, 0), bands-max(-f, 0))
            both = g[:, :, None, a, :frames-t]*g[:, None, :, b, t:]
            out.append((rows[:, a]@both@cols[:frames-t]).reshape(len(g), -1))
        return self.unit(self.xp.sqrt(self.xp.concatenate(out, 1).clip(0)))

    def describe(self, pic):
        small = self.shrink[0]@pic@self.shrink[1]
        return self.xp.concatenate([self.histogram(pic, self.fine),
                                    .35*self.unit(self.density[0]@pic@self.density[1]),
                                    .7*self.histogram(small, self.coarse),
                                    self.cooccurrence(pic, self.pairs)], 1)

    def __call__(self, x):
        return self.describe(self.align(self.logmel(x)))

    def swing(self, x):
        """Loudest frame against the typical frame (log10 energy). Speech rises and falls, a hum does not."""
        energy = self.xp.log10((((x/32768)[:, self.at]*self.window)**2).sum(2)+1e-10)
        return energy.max(1)-self.xp.quantile(energy, .5, 1) if self.xp is np else \
            energy.max(1)[0]-self.xp.quantile(energy, .5, 1)


# ---- classifier ----------------------------------------------------------------------------------------------

class KeywordSpotter:
    def __init__(self, path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")):
        with np.load(path) as f:
            self.m = {k: f[k].astype("f4") for k in f.files}
        self.features = Features()
        self.pair = np.triu_indices(self.m["project"].shape[1])

    def explain(self, x):
        """Scores of one clip (int16, one second) and the pictures behind them."""
        x, m, f = np.asarray(x, "f4")[None], self.m, self.features
        heard = f.logmel(x)
        aligned = f.align(heard)
        z = ((f.describe(aligned)@m["project"]-m["mean"])/m["scale"])[0]
        s = np.concatenate([[1], z, z[self.pair[0]]*z[self.pair[1]]/len(z)**.5]).astype("f4")@m["weights"]
        flat = bool(f.swing(x)[0] < m["swing"])
        s[LABELS.index("_silence_")] += SILENCE_BONUS*flat                              # rule: flat loudness
        return s, heard[0], aligned[0], flat

    def scores(self, x):
        return self.explain(x)[0]


def fit_length(x):
    """Pad to one second, or keep the loudest second of a longer recording."""
    x = np.asarray(x)
    if len(x) <= RATE:
        left = (RATE-len(x))//2
        return np.pad(x, (left, RATE-len(x)-left))
    energy = np.cumsum(np.r_[0, (x-x.mean())**2.])
    start = np.argmax(energy[RATE:]-energy[:-RATE])
    return x[start:start+RATE]


def read_wav(path):
    with wave.open(path) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise SystemExit("expected a 16 kHz mono 16-bit WAV file")
        return np.frombuffer(f.readframes(f.getnframes()), "<i2")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    spotter = KeywordSpotter()
    for name in sys.argv[1:]:
        s = spotter.scores(fit_length(read_wav(name)))
        print(name, " ".join(f"{LABELS[i]}={s[i]:.2f}" for i in np.argsort(-s)[:3]))
