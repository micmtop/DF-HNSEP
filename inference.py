"""Minimal reference inference for DF-HNSEP (ONNX Runtime).

Core class uses only numpy + onnxruntime (no PyTorch dependency).
Input audio must be mono float32 at 44.1 kHz; outputs are harmonic and noise
waveforms of the exact same length.

CLI usage:
  python inference.py <model.onnx> <input.wav> <output_dir>
"""
from __future__ import annotations

import os
import sys

import numpy as np
import onnxruntime as ort

N_FFT = 2048
HOP = 512
SEG_FRAMES = 32
SEG_SAMPLES = SEG_FRAMES * HOP
SPEC_BINS = N_FFT // 2 + 1
MAX_BIN = N_FFT // 2


def _periodic_hann(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)


class DFHNSEP:
    def __init__(self, model_path: str, intra_threads: int = 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.window = _periodic_hann(N_FFT)

    def _pad_plan(self, samples: int):
        t1 = samples + HOP
        target = SEG_SAMPLES * ((t1 - 1) // SEG_SAMPLES + 1)
        t_pad = target - t1
        left = (t_pad // 2) // HOP * HOP
        return left, samples + t_pad

    def separate(self, wave: np.ndarray):
        """wave: 1-D float32 numpy array at 44.1 kHz -> (harmonic, noise)."""
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        n = wave.size
        if n == 0:
            return wave.copy(), wave.copy()
        left, padded_len = self._pad_plan(n)
        frames = padded_len // HOP + 1
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[left:left + n] = wave

        # STFT (center=True, periodic Hann, zero padding)
        re = np.empty((frames, SPEC_BINS), dtype=np.float32)
        im = np.empty((frames, SPEC_BINS), dtype=np.float32)
        buf = np.zeros(N_FFT, dtype=np.float32)
        half = N_FFT // 2
        for t in range(frames):
            s = t * HOP - half
            a, b = max(0, s), min(padded_len, s + N_FFT)
            buf[:] = 0.0
            if b > a:
                buf[a - s:b - s] = padded[a:b]
            X = np.fft.rfft(buf * self.window)
            re[t], im[t] = X.real, X.imag

        spec_in = np.stack([re.T, im.T], axis=0)[None]  # (1, 2, 1025, T)
        mask = self.session.run(None, {self.input_name: spec_in})[0][0]
        mre, mim = mask[0].T, mask[1].T

        # Harmonic = spec * mask (complex multiply)
        h_re = re * mre - im * mim
        h_im = re * mim + im * mre
        # Noise = spec - harmonic (so harmonic + noise == input reconstruction)
        n_re = re - h_re
        n_im = im - h_im

        harmonic = self._istft(h_re, h_im, padded_len)[left:left + n]
        noise = self._istft(n_re, n_im, padded_len)[left:left + n]
        return harmonic.astype(np.float32), noise.astype(np.float32)

    def _istft(self, re: np.ndarray, im: np.ndarray, padded_len: int) -> np.ndarray:
        frames = re.shape[0]
        full_len = N_FFT + HOP * (frames - 1)
        acc = np.zeros(full_len, dtype=np.float64)
        env = np.zeros(full_len, dtype=np.float64)
        win2 = self.window.astype(np.float64) ** 2
        for t in range(frames):
            fr, fi = re[t], im[t]
            buf = np.zeros(N_FFT, dtype=np.complex128)
            buf[:SPEC_BINS] = fr + 1j * fi
            for k in range(1, MAX_BIN):
                buf[N_FFT - k] = np.conj(buf[k])
            buf[0] = complex(fr[0], 0.0)
            buf[MAX_BIN] = complex(fr[MAX_BIN], 0.0)
            y = np.fft.irfft(buf, n=N_FFT).real  # irfft already includes 1/N scaling
            s = t * HOP
            acc[s:s + N_FFT] += y * self.window.astype(np.float64)
            env[s:s + N_FFT] += win2
        out = np.zeros(padded_len, dtype=np.float32)
        idx = np.arange(padded_len) + (N_FFT // 2)
        valid = (idx < full_len) & (env[np.minimum(idx, full_len - 1)] > 1e-11)
        out[valid] = (acc[idx[valid]] / env[idx[valid]]).astype(np.float32)
        return out


def main():
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python inference.py <model.onnx> <input.wav> <output_dir>")
    model_path, in_wav, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    import soundfile as sf

    wav, sr = sf.read(in_wav, dtype="float32", always_2d=True)
    if sr != 44100:
        raise SystemExit(f"Expected 44.1 kHz mono/stereo wav, got {sr} Hz (resample to 44100 Hz first)")
    wav = wav.mean(axis=1).astype(np.float32)

    model = DFHNSEP(model_path)
    harmonic, noise = model.separate(wav)
    os.makedirs(out_dir, exist_ok=True)
    sf.write(os.path.join(out_dir, "harmonic.wav"), harmonic, sr)
    sf.write(os.path.join(out_dir, "noise.wav"), noise, sr)
    print(f"Wrote harmonic.wav and noise.wav to {out_dir}")


if __name__ == "__main__":
    main()
