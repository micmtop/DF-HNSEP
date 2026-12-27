"""HN-SEP structured channel pruning + teacher distillation fine-tuning.

Run from the repository root (so `tools` and `backend` are importable):
  python -m tools.hnsep_prune.train_distill \
      --teacher-ckpt /path/to/hnsep/model.pt \
      --gtsinger-root /path/to/gtsinger \
      --work-dir ./runs --run-name Light_4M --preset Light_4M --steps 4000

Source audio folders and the teacher checkpoint are opened read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import glob
from math import gcd

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
NEO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if NEO_ROOT not in sys.path:
    sys.path.insert(0, NEO_ROOT)

from backend.vocoder.hnsep_nets import CascadedNet  # noqa: E402
from tools.hnsep_prune.model import PrunedCascadedNet, MaskExport  # noqa: E402
from tools.hnsep_prune.prune import (  # noqa: E402
    build_prune_plan, apply_prune_plan, compute_conv_importance,
)

N_FFT = 2048
HOP = 512
SR = 44100
SEG_LEN = 32 * HOP

PRESETS = {
    "B": {
        "b1": 12, "c_aux1": 6, "b2": 20, "c_aux2": 10, "b3": 20, "aspp_ratio": 0.625,
        "lstm_s1_low": 64, "lstm_s1_high": 48, "lstm_s2_low": 64, "lstm_s2_high": 48, "lstm_s3": 64,
    },
    "C": {
        "b1": 10, "c_aux1": 6, "b2": 16, "c_aux2": 8, "b3": 16, "aspp_ratio": 0.5,
        "lstm_s1_low": 64, "lstm_s1_high": 32, "lstm_s2_low": 64, "lstm_s2_high": 32, "lstm_s3": 64,
    },
    "Light_4M": {
        "b1": 12, "c_aux1": 8, "b2": 16, "c_aux2": 8, "b3": 16, "aspp_ratio": 0.5,
        "lstm_s1_low": 64, "lstm_s1_high": 64, "lstm_s2_low": 64, "lstm_s2_high": 64, "lstm_s3": 96,
    },
    "Bal_5M": {
        "b1": 12, "c_aux1": 8, "b2": 20, "c_aux2": 12, "b3": 20, "aspp_ratio": 0.5,
        "lstm_s1_low": 64, "lstm_s1_high": 64, "lstm_s2_low": 80, "lstm_s2_high": 64, "lstm_s3": 96,
    },
    "B_plus": {
        # slightly wider stage3 / aux than B (middle ground)
        "b1": 12, "c_aux1": 6, "b2": 22, "c_aux2": 12, "b3": 22, "aspp_ratio": 0.625,
        "lstm_s1_low": 64, "lstm_s1_high": 48, "lstm_s2_low": 80, "lstm_s2_high": 64, "lstm_s3": 80,
    },
}

HOLDOUT_SINGERS = {"ZH-Tenor-1", "EN-Alto-2", "JA-Tenor-1"}
DENY_PATTERNS = ("singers", "voicebank", "oto.ini", "teto", "lianyu")


def log(msg):
    print(msg, flush=True)


def is_deny_path(p: str) -> bool:
    lp = p.replace("\\", "/").lower()
    return any(pat in lp for pat in DENY_PATTERNS)


def list_dataset_files(gt_root: str, op_root: str = ""):
    if not gt_root or not os.path.isdir(gt_root):
        raise FileNotFoundError(f"GTSinger root directory not found: {gt_root!r}")
    train_files, val_gt_files, val_op_files = [], [], []
    # GTSinger by singer directory
    for lang in sorted(os.listdir(gt_root)):
        lang_dir = os.path.join(gt_root, lang)
        if not os.path.isdir(lang_dir):
            continue
        for singer in sorted(os.listdir(lang_dir)):
            sdir = os.path.join(lang_dir, singer)
            if not os.path.isdir(sdir):
                continue
            ws = []
            for dp, _, fn in os.walk(sdir):
                for f in fn:
                    if f.lower().endswith(".wav"):
                        full = os.path.join(dp, f)
                        if not is_deny_path(full):
                            ws.append(full)
            ws.sort()
            if singer in HOLDOUT_SINGERS:
                val_gt_files.extend(ws)
            else:
                train_files.extend(ws)
    # Opencpop: official test.txt -> validation only, train.txt -> training (non-test)
    if os.path.isdir(os.path.join(op_root, "wavs")):
        test_ids = set()
        for name in ("test.txt", "train.txt"):
            p = os.path.join(op_root, name)
            if os.path.exists(p):
                with open(p, encoding="utf-8", errors="ignore") as fh:
                    ids = [ln.strip().split("\t")[0].strip() for ln in fh if ln.strip()]
                if name == "test.txt":
                    test_ids = set(ids)
                    for i in ids:
                        w = os.path.join(op_root, "wavs", i if i.endswith(".wav") else i + ".wav")
                        if os.path.exists(w) and not is_deny_path(w):
                            val_op_files.append(w)
                else:
                    for i in ids:
                        if i in test_ids:
                            continue
                        w = os.path.join(op_root, "wavs", i if i.endswith(".wav") else i + ".wav")
                        if os.path.exists(w) and not is_deny_path(w):
                            train_files.append(w)
    return sorted(set(train_files)), sorted(set(val_gt_files)), sorted(set(val_op_files))


def load_wav_44k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1).astype(np.float32)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def fixed_crop(x: np.ndarray, seg_samples: int, offset_seed: int = 0) -> np.ndarray:
    if len(x) >= seg_samples:
        # deterministic start near 1.0s (or scaled by seed for variety)
        max_off = len(x) - seg_samples
        off = min(max_off, int((offset_seed % 7) * 0.4 * SR) + min(max_off, SR // 2))
        return x[off:off + seg_samples].copy()
    out = np.zeros(seg_samples, dtype=np.float32)
    out[:len(x)] = x
    return out


def stft_padded(x_wave: torch.Tensor, window: torch.Tensor):
    """x_wave: (B, T_samples) -> complex spec (B, 1025, frames) with frames % 32 == 0."""
    B, T = x_wave.shape
    t1 = T + HOP
    t_pad = SEG_LEN * ((t1 - 1) // SEG_LEN + 1) - t1
    nl_pad = (t_pad // 2) // HOP
    tl_pad = nl_pad * HOP
    xp = F.pad(x_wave, (tl_pad, t_pad - tl_pad))
    spec = torch.stft(xp, n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True, pad_mode="constant")
    return spec, tl_pad, T


def si_sdr(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # est, ref: (B, samples)
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    dot = (est * ref).sum(dim=-1, keepdim=True)
    proj = dot * ref / (ref.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
    noise = est - proj
    ratio = proj.pow(2).sum(dim=-1) / (noise.pow(2).sum(dim=-1) + 1e-12)
    return 10.0 * torch.log10(ratio.clamp_min(1e-12))


def snr_db(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    num = ref.pow(2).sum(dim=-1)
    den = (est - ref).pow(2).sum(dim=-1).clamp_min(1e-12)
    return 10.0 * torch.log10(num / den)


def hnr_db(harm: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.log10((harm.pow(2).sum(dim=-1) + 1e-9) / (noise.pow(2).sum(dim=-1) + 1e-9))


def make_synth_pool(n=256, seconds=4.0, seed=777):
    """Synthetic harmonic (with vibrato) + noise mixtures for distillation augmentation.

    Teacher computes masks on these on the fly; no labels needed.
    """
    rng = np.random.RandomState(seed)
    sr = SR
    n_samples = int(seconds * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr
    pool = []
    for i in range(n):
        f0 = float(np.exp(rng.uniform(np.log(85.0), np.log(420.0))))
        vib_depth = float(rng.uniform(0.0, 0.008))  # 0-0.8% vibrato depth
        vib_rate = float(rng.uniform(3.5, 6.5))
        phase_inst = 2 * np.pi * (f0 * t + (f0 * vib_depth / (2 * np.pi * vib_rate)) * np.sin(2 * np.pi * vib_rate * t))
        nh = int(rng.randint(8, 22))
        alpha = float(rng.uniform(0.8, 1.6))
        harm = np.zeros(n_samples, dtype=np.float64)
        for k in range(1, nh + 1):
            if k * f0 >= sr / 2 - 200:
                break
            amp = (1.0 / (k ** alpha)) * float(rng.uniform(0.6, 1.3))
            harm += amp * np.sin(k * phase_inst + float(rng.uniform(0, 2 * np.pi)))
        # normalize harmonic RMS to ~0.2
        harm /= (np.sqrt(np.mean(harm ** 2)) + 1e-9)
        harm *= 0.2
        # noise: white + band-emphasized colored component (breath-like)
        noise = rng.randn(n_samples) * float(rng.uniform(0.6, 1.0))
        # simple spectral color via cumulative-like lowpass blend or highpass blend
        spec_n = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(n_samples, 1.0 / sr)
        tilt = float(rng.uniform(-0.8, 1.2))  # negative = low-freq heavy, positive = bright breath
        spec_n *= np.power(np.maximum(freqs, 50.0) / 1000.0, tilt * 0.5)
        noise = np.fft.irfft(spec_n, n=n_samples)
        noise /= (np.sqrt(np.mean(noise ** 2)) + 1e-9)
        hnr_target = float(rng.uniform(3.0, 22.0))  # target H/N in dB
        noise_amp = 0.2 / (10.0 ** (hnr_target / 20.0))
        mix = (harm + noise_amp * noise).astype(np.float32)
        pool.append((torch.from_numpy(mix), f"synth_{i}"))
    return pool


@torch.no_grad()
def evaluate(student, teacher_wrap, val_batch_specs, window, device):
    """val_batch_specs: list of (spec_ri (1,2,1025,T) cpu or cuda, tags dict)."""
    student.eval()
    metrics = {"all": [], "breathy": []}
    for spec_ri, tag in val_batch_specs:
        s_in = spec_ri.to(device=device, dtype=torch.float32)
        mt_raw = teacher_wrap(s_in).float()
        ms_raw = student_wrap_eval(student, s_in).float()
        mt = torch.complex(mt_raw[:, 0], mt_raw[:, 1])
        ms = torch.complex(ms_raw[:, 0], ms_raw[:, 1])
        spec_c = torch.complex(s_in[:, 0], s_in[:, 1])
        zt, zs = spec_c * mt, spec_c * ms
        yt = torch.istft(zt, N_FFT, HOP, window=window)
        ys = torch.istft(zs, N_FFT, HOP, window=window)
        nt = torch.istft(spec_c - zt, N_FFT, HOP, window=window)
        ns = torch.istft(spec_c - zs, N_FFT, HOP, window=window)
        row = {
            "si_sdr_h": float(si_sdr(ys, yt).item()),
            "snr_h": float(snr_db(ys, yt).item()),
            "snr_n": float(snr_db(ns, nt).item()),
            "mask_l1": float((ms - mt).abs().mean().item()),
            "teacher_hnr": float(hnr_db(yt, nt).item()),
            "student_hnr": float(hnr_db(ys, ns).item()),
            "hnr_gap": float((hnr_db(ys, ns) - hnr_db(yt, nt)).item()),
            "loss": float(((zs - zt).abs().mean() + 0.5 * (ms - mt).abs().mean() + 10.0 * (ys - yt).abs().mean()).item()),
        }
        metrics["all"].append(row)
        if tag.get("breathy", False):
            metrics["breathy"].append(row)
    def mean_rows(rows):
        if not rows:
            return {}
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out = {"all": mean_rows(metrics["all"]), "breathy": mean_rows(metrics["breathy"])}
    student.train()
    return out


def student_wrap_eval(student, s_in):
    return MaskExport(student)(s_in)


def build_val_specs(val_files, val_op_files, window, device, per_clip_sec=3.2):
    items = []
    seg_n = int(per_clip_sec * SR)
    chosen = []
    # Balance GTSinger holdout singers: prefer Breathy and other clips evenly
    gt_breathy = [p for p in val_files if "Breathy" in p]
    gt_other = [p for p in val_files if "Breathy" not in p]
    chosen += [(p, True) for p in gt_breathy[:16]]
    chosen += [(p, False) for p in gt_other[:16]]
    # For opencpop test clips we do not load all if too many: take first 16 evenly spaced
    op_sel = val_op_files[::max(1, len(val_op_files) // 16)][:16]
    chosen += [(p, False) for p in op_sel]
    for idx, (p, is_b) in enumerate(chosen):
        try:
            x = load_wav_44k(p)
        except Exception as e:
            log(f"skip val {p}: {e}")
            continue
        seg = fixed_crop(x, seg_n, idx)
        spec, _, _ = stft_padded(torch.from_numpy(seg).reshape(1, -1).to(device), window)
        s_ri = torch.stack([spec.real, spec.imag], dim=1).detach().cpu()
        items.append((s_ri, {"path": p, "breathy": is_b}))
    return items


def export_onnx_and_bench(student, onnx_path: str, device, baseline_onnx: str | None = None):
    import onnx
    import onnxruntime as ort

    student_cpu = student.cpu().eval()
    wrap = MaskExport(student_cpu).eval()
    seq = 160
    dummy = torch.zeros(1, 2, N_FFT // 2 + 1, seq, dtype=torch.float32)
    torch.onnx.export(
        wrap, (dummy,), onnx_path,
        input_names=["spec"], output_names=["mask"],
        dynamic_axes={"spec": {0: "batch", 3: "frames"}, "mask": {0: "batch", 3: "frames"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    m = onnx.load(onnx_path)
    onnx.checker.check_model(m)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    worst = 0.0
    rng = np.random.default_rng(0)
    for n in (32, 160, 320):
        xx = (rng.standard_normal((1, 2, 1025, n)) * 0.05).astype(np.float32)
        with torch.no_grad():
            want = wrap(torch.from_numpy(xx)).numpy()
        got = sess.run(["mask"], {"spec": xx})[0]
        worst = max(worst, float(np.abs(got - want).max()))

    def bench(s):
        res = {}
        for T in (128, 256):
            x = (rng.standard_normal((1, 2, 1025, T)) * 0.05).astype(np.float32)
            for _ in range(2):
                s.run(["mask"], {"spec": x})
            ts = []
            for _ in range(6):
                t0 = time.perf_counter()
                s.run(["mask"], {"spec": x})
                ts.append(time.perf_counter() - t0)
            med = float(np.median(ts))
            audio_sec = T * HOP / SR
            res[f"T{T}_ms"] = med * 1000.0
            res[f"T{T}_rtf"] = med / audio_sec
        return res

    cand_bench = bench(sess)
    out = {
        "onnx_path": onnx_path,
        "onnx_mb": os.path.getsize(onnx_path) / 1e6,
        "parity_max_abs_diff": worst,
        "cpu_bench": cand_bench,
    }
    if baseline_onnx and os.path.exists(baseline_onnx):
        sess_b = ort.InferenceSession(baseline_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        base_bench = bench(sess_b)
        out["baseline_cpu_bench"] = base_bench
        for T in (128, 256):
            out[f"speedup_T{T}x"] = base_bench[f"T{T}_ms"] / cand_bench[f"T{T}_ms"]
    return out


def count_params_and_macs(net, T=128):
    total_macs = 0
    def make_hook():
        def hook(mod, inp, out):
            nonlocal total_macs
            n, c, h, w = out.shape
            kh, kw = mod.kernel_size
            total_macs += int(n * c * h * w * kh * kw * (mod.in_channels // mod.groups))
        return hook
    handles = []
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d):
            handles.append(m.register_forward_hook(make_hook()))
    with torch.no_grad():
        dev = next(net.parameters()).device
        MaskExport(net).eval()(torch.randn(1, 2, 1025, T, device=dev))
    for h in handles:
        h.remove()
    params = sum(p.numel() for p in net.parameters())
    sec = T * HOP / SR
    return params, total_macs / sec / 1e9


def save_audio_samples(student, teacher_wrap, val_items, window, device, out_dir, max_clips=4):
    os.makedirs(out_dir, exist_ok=True)
    was_training = student.training
    student.eval()
    saved = 0
    with torch.no_grad():
        for spec_ri, tag in val_items:
            if not tag.get("breathy", False):
                continue
            s_in = spec_ri.to(device=device, dtype=torch.float32)
            mt_raw = teacher_wrap(s_in).float()
            ms_raw = student_wrap_eval(student, s_in).float()
            mt = torch.complex(mt_raw[:, 0], mt_raw[:, 1])
            ms = torch.complex(ms_raw[:, 0], ms_raw[:, 1])
            spec_c = torch.complex(s_in[:, 0], s_in[:, 1])
            yt = torch.istft(spec_c * mt, N_FFT, HOP, window=window)
            nt = torch.istft(spec_c - spec_c * mt, N_FFT, HOP, window=window)
            ys = torch.istft(spec_c * ms, N_FFT, HOP, window=window)
            ns = torch.istft(spec_c - spec_c * ms, N_FFT, HOP, window=window)
            stem = os.path.splitext(os.path.basename(tag["path"]))[0][:32]
            d = os.path.join(out_dir, f"breathy_{saved}_{stem}")
            os.makedirs(d, exist_ok=True)
            for nm, arr in [("harm_teacher", yt), ("harm_student", ys), ("noise_teacher", nt), ("noise_student", ns)]:
                a = arr[0].cpu().numpy()
                sf.write(os.path.join(d, nm + ".wav"), a, SR)
            saved += 1
            if saved >= max_clips:
                break
    if was_training:
        student.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", required=True, help="Path to original HN-SEP model.pt checkpoint")
    ap.add_argument("--gtsinger-root", default=os.environ.get("GTSINGER_ROOT", ""), help="Root directory of GTSinger dataset (or set GTSINGER_ROOT)")
    ap.add_argument("--opencpop-root", default="", help="Optional OpenCpop root directory (with wavs/ and test.txt)")
    ap.add_argument("--work-dir", default="./runs", help="Output directory for checkpoints, logs and ONNX exports")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--preset", default="B")
    ap.add_argument("--cfg-json", default=None)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--crop-seconds", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--cache-train-clips", type=int, default=900)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resume", default="")
    ap.add_argument("--max-steps-this-run", type=int, default=0)
    ap.add_argument("--no-final-export", type=int, default=0)
    ap.add_argument("--init-weights", default="")
    ap.add_argument("--synth-frac", type=float, default=0.0)
    ap.add_argument("--log-spec-weight", type=float, default=0.0)
    ap.add_argument("--hf-cutoff-hz", type=float, default=3000.0)
    ap.add_argument("--hf-spec-weight", type=float, default=0.0)
    ap.add_argument("--hf-log-weight", type=float, default=0.0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random_seed = args.seed
    import random
    random.seed(random_seed)

    from torch.utils.tensorboard import SummaryWriter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.work_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    tb_dir = os.path.join(args.work_dir, "tb_logs", args.run_name)
    writer = SummaryWriter(log_dir=tb_dir)
    log(f"[{args.run_name}] device={device}, run_dir={run_dir}, tb_dir={tb_dir}")

    cfg = dict(PRESETS.get(args.preset, {}))
    if args.cfg_json:
        cfg.update(json.loads(args.cfg_json))

    # Teacher
    teacher = CascadedNet(n_fft=N_FFT, hop_length=HOP, nout=32, nout_lstm=128,
                          is_complex=True, is_mono=True, fixed_length=True)
    ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    teacher.load_state_dict(sd, strict=True)
    teacher.eval().to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_wrap = MaskExport(teacher).eval()
    window = torch.hann_window(N_FFT, device=device)

    # Baseline ONNX (export once, shared across runs)
    baseline_onnx = os.path.join(args.work_dir, "teacher_baseline.onnx")
    if not os.path.exists(baseline_onnx):
        log("exporting teacher baseline ONNX for apples-to-apples speed comparison...")
        export_onnx_and_bench(teacher, baseline_onnx, device)
    teacher.to(device).eval()

    # Datasets
    log("listing dataset files...")
    train_files, val_gt_files, val_op_files = list_dataset_files(args.gtsinger_root, args.opencpop_root)
    log(f"found train files={len(train_files)}, holdout GTSinger files={len(val_gt_files)}, holdout opencpop files={len(val_op_files)}")

    # Build fixed validation specs first
    val_items = build_val_specs(val_gt_files, val_op_files, window, device)
    log(f"built {len(val_items)} fixed val clips ({sum(1 for _, t in val_items if t['breathy'])} breathy)")

    # Pre-cache subset of training audio in RAM (speaker-balanced + Breathy included)
    train_pool = list(train_files)
    random.Random(2026).shuffle(train_pool)
    # Ensure Breathy clips well represented in cache: prioritize ~40% breathy if available
    breathy_pool = [p for p in train_pool if "Breathy" in p]
    other_pool = [p for p in train_pool if "Breathy" not in p]
    n_b = min(len(breathy_pool), int(args.cache_train_clips * 0.4))
    ordered_cache = breathy_pool[:n_b] + other_pool[:max(0, args.cache_train_clips - n_b)]
    random.Random(99).shuffle(ordered_cache)

    log(f"caching {len(ordered_cache)} train clips into RAM...")
    t0 = time.time()
    cached_wavs = []
    for p in ordered_cache:
        try:
            w = load_wav_44k(p)
            if len(w) >= SR:  # at least 1s
                cached_wavs.append((torch.from_numpy(w), p))
        except Exception as e:
            log(f"skip train {p}: {e}")
    log(f"cached {len(cached_wavs)} clips in {time.time()-t0:.1f}s")

    crop_n = int(args.crop_seconds * SR)
    val0 = None
    student = PrunedCascadedNet(cfg)
    start_step = 0
    resume_ckpt = None
    is_init_weights = bool(args.init_weights)
    if is_init_weights:
        log(f"initializing model weights only from {args.init_weights} (fresh optimizer & schedule)")
        w_ckpt = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        student.load_state_dict(w_ckpt["model"], strict=True)
        start_step = 0
    elif args.resume:
        log(f"resuming from {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        student.load_state_dict(resume_ckpt["model"], strict=True)
        start_step = int(resume_ckpt.get("step", 0))
    else:
        # Importance calibration on real singing specs (64 crops)
        log("computing teacher channel importance on real singing calibration batch...")
        cal_specs = []
        for i in range(64):
            wav, _ = cached_wavs[(i * 13) % len(cached_wavs)]
            if len(wav) > crop_n:
                st = int(np.random.randint(0, len(wav) - crop_n))
                seg = wav[st:st + crop_n]
            else:
                seg = fixed_crop(wav.numpy(), crop_n)
            seg_t = torch.as_tensor(seg, dtype=torch.float32).reshape(1, -1).to(device)
            spec, _, _ = stft_padded(seg_t, window)
            cal_specs.append(torch.stack([spec.real, spec.imag], dim=1).detach().cpu())
        cal_tensor = torch.cat(cal_specs, dim=0)
        imp = compute_conv_importance(teacher, cal_tensor)
        lstm_hid_scores = {}
        for name, m in teacher.named_modules():
            if type(m).__name__ == "LSTMModule":
                H = m.lstm.hidden_size
                wf = m.lstm.weight_hh_l0.detach().abs().reshape(4, H, -1).sum(dim=(0, 2)).cpu()
                wb = m.lstm.weight_hh_l0_reverse.detach().abs().reshape(4, H, -1).sum(dim=(0, 2)).cpu()
                lstm_hid_scores[name] = torch.cat([wf, wb], dim=0)
        del cal_tensor
        torch.cuda.empty_cache()
        plan = build_prune_plan(teacher, student, imp, lstm_hid_scores)
        apply_prune_plan(teacher, student, plan)

    student.to(device)
    student.train()
    params, gmacs = count_params_and_macs(student)
    log(f"[{args.run_name}] student params={params/1e6:.3f}M, GMACs/s={gmacs:.2f}, start_step={start_step}")

    if not args.resume or is_init_weights:
        with torch.no_grad():
            test_s = torch.randn(1, 1, 1025, 64, dtype=torch.complex64, device=device)
            m_complex = student(test_s)
            s_ri = torch.stack([test_s[:, 0].real, test_s[:, 0].imag], dim=1).float()
            m_mask = MaskExport(student)(s_ri)
            m_c_ri = torch.stack([m_complex[:, 0].real, m_complex[:, 0].imag], dim=1).float()
            diff_ce = (m_c_ri - m_mask).abs().max().item()
        log(f"MaskExport vs complex forward max diff check: {diff_ce:.2e}")
        assert diff_ce < 1e-3, f"MaskExport mismatch {diff_ce}"

        torch.save({"cfg": cfg, "model": student.state_dict()}, os.path.join(run_dir, "init_weights.pt"))
        val0 = evaluate(student, teacher_wrap, val_items, window, device)
        log(f"INIT val ALL: {json.dumps(val0['all'])}")
        log(f"INIT val BREATHY: {json.dumps(val0['breathy'])}")
    else:
        hist_p = os.path.join(run_dir, "history.json")
        if os.path.exists(hist_p):
            hj = json.load(open(hist_p, encoding="utf-8"))
            val0 = hj.get("warmstart")

    # Optimizer (no weight decay on BN/bias)
    decay_params, no_decay_params = [], []
    for n, p in student.named_parameters():
        if p.ndim <= 1 or "bias" in n:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=args.lr)
    use_amp = bool(args.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warmup = max(10, int(args.steps * 0.05))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    best_metric = -1e9
    best_step = 0
    history = []
    if resume_ckpt is not None:
        random.seed(args.seed + start_step)
        np.random.seed(args.seed + start_step)
        if "opt" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["opt"])
        best_metric = float(resume_ckpt.get("best_metric", -1e9))
        best_step = int(resume_ckpt.get("best_step", 0))
        hist_p = os.path.join(run_dir, "history.json")
        if os.path.exists(hist_p):
            history = json.load(open(hist_p, encoding="utf-8")).get("history", [])
    t_start = time.time()
    writer.add_text("config", json.dumps({"args": vars(args), "cfg": cfg, "val0": val0}, indent=2))

    synth_wavs = []
    if args.synth_frac > 0:
        log("generating synthetic harmonic+noise augmentation pool...")
        synth_wavs = make_synth_pool(n=256, seconds=4.0)
        log(f"synthetic pool ready: {len(synth_wavs)} clips")

    end_step = args.steps if args.max_steps_this_run <= 0 else min(args.steps, start_step + args.max_steps_this_run)
    student.train()
    log(f"training steps {start_step + 1}..{end_step} (total schedule {args.steps})")
    for step in range(start_step + 1, end_step + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step - 1)

        batch_segs = []
        for _ in range(args.batch_size):
            if synth_wavs and random.random() < args.synth_frac:
                wav, _ = synth_wavs[random.randrange(len(synth_wavs))]
            else:
                wav, _ = cached_wavs[random.randrange(len(cached_wavs))]
            wn = wav.numpy()
            if len(wn) > crop_n:
                st = random.randint(0, len(wn) - crop_n)
                seg = wn[st:st + crop_n]
            else:
                seg = fixed_crop(wn, crop_n)
            gain = 10.0 ** random.uniform(-0.12, 0.12)
            batch_segs.append(torch.from_numpy(seg.astype(np.float32)) * gain)
        xb = torch.stack(batch_segs, dim=0).to(device, non_blocking=True)
        with torch.no_grad():
            spec_c, _, _ = stft_padded(xb, window)
            spec_ri = torch.stack([spec_c.real, spec_c.imag], dim=1).float()

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            with torch.no_grad():
                mask_t = teacher_wrap(spec_ri)
            mask_s = MaskExport(student)(spec_ri)
        with torch.autocast("cuda", enabled=False):
            mt = torch.complex(mask_t[:, 0].float(), mask_t[:, 1].float())
            ms = torch.complex(mask_s[:, 0].float(), mask_s[:, 1].float())
            sc = spec_c.to(torch.complex64)
            zt = sc * mt
            zs = sc * ms
            l_spec = (zs - zt).abs().mean()
            l_mask = (ms - mt).abs().mean()
            yt = torch.istft(zt, N_FFT, HOP, window=window.float())
            ys = torch.istft(zs, N_FFT, HOP, window=window.float())
            l_wav = (ys - yt).abs().mean()
            loss = l_spec + 0.5 * l_mask + 10.0 * l_wav
            if args.log_spec_weight > 0:
                l_log = F.l1_loss(torch.log(zs.abs() + 1e-3), torch.log(zt.abs() + 1e-3))
                loss = loss + args.log_spec_weight * l_log
            if args.hf_spec_weight > 0 or args.hf_log_weight > 0:
                hf_bin0 = int(args.hf_cutoff_hz / (SR / N_FFT))
                zsh = zs[:, hf_bin0:, :]
                zth = zt[:, hf_bin0:, :]
                if args.hf_spec_weight > 0:
                    loss = loss + args.hf_spec_weight * (zsh - zth).abs().mean()
                if args.hf_log_weight > 0:
                    # smooth log-magnitude (eps=0.02) avoids huge gradients on near-silent HF bins
                    loss = loss + args.hf_log_weight * F.l1_loss(torch.log(zsh.abs() + 0.02), torch.log(zth.abs() + 0.02))

        if not torch.isfinite(loss).item():
            log(f"[{args.run_name}] WARNING non-finite loss at step {step}, skipping step")
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        writer.add_scalar("loss/total", float(loss.item()), step)
        writer.add_scalar("loss/spec", float(l_spec.item()), step)
        writer.add_scalar("loss/mask", float(l_mask.item()), step)
        writer.add_scalar("loss/wav", float(l_wav.item()), step)
        writer.add_scalar("lr", lr_at(step - 1), step)

        if step == 1 or step % 20 == 0:
            el = time.time() - t_start
            log(f"[{args.run_name}] step {step}/{args.steps} loss={loss.item():.4f} (spec={l_spec.item():.4f}, mask={l_mask.item():.4f}, wav={l_wav.item():.4f}) lr={lr_at(step-1):.2e} elapsed={el/60:.1f}m")

        if step % args.eval_every == 0 or step == end_step:
            valm = evaluate(student, teacher_wrap, val_items, window, device)
            a, b = valm["all"], valm["breathy"]
            for k, v in a.items():
                writer.add_scalar(f"val_all/{k}", v, step)
            for k, v in b.items():
                writer.add_scalar(f"val_breathy/{k}", v, step)
            log(f"[{args.run_name}] EVAL step {step} ALL: si_sdr_h={a['si_sdr_h']:.2f} snr_h={a['snr_h']:.2f} snr_n={a['snr_n']:.2f} hnr_gap={a['hnr_gap']:.3f} (S_HNR={a['student_hnr']:.2f}, T_HNR={a['teacher_hnr']:.2f}) | BREATHY: si_sdr_h={b.get('si_sdr_h',0):.2f} hnr_gap={b.get('hnr_gap',0):.3f} snr_n={b.get('snr_n',0):.2f}", )
            history.append({"step": step, "val_all": a, "val_breathy": b, "time_min": (time.time()-t_start)/60})
            # best metric: average of SI-SDR on all and breathy
            sel_metric = a["si_sdr_h"] * 0.6 + b.get("si_sdr_h", a["si_sdr_h"]) * 0.4
            if math.isfinite(sel_metric) and sel_metric > best_metric:
                best_metric = sel_metric
                best_step = step
                torch.save({"cfg": cfg, "model": student.state_dict(), "step": step, "val": valm, "sel_metric": sel_metric},
                           os.path.join(run_dir, "best.pt"))
            # last.pt with optimizer for resume (overwrite)
            torch.save({"cfg": cfg, "model": student.state_dict(), "opt": optimizer.state_dict(), "step": step,
                        "best_metric": best_metric, "best_step": best_step},
                       os.path.join(run_dir, "last.pt"))
            with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as fh:
                json.dump({"warmstart": val0, "history": history}, fh, indent=2)
            writer.flush()

    if args.no_final_export and end_step < args.steps:
        writer.close()
        log(f"[{args.run_name}] chunk done at step {end_step} (saved last.pt/best.pt; skipping final export)")
        return

    # Final evaluation on best checkpoint (fallback to last.pt if none saved)
    best_path = os.path.join(run_dir, "best.pt")
    if not os.path.exists(best_path):
        best_path = os.path.join(run_dir, "last.pt")
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    student.load_state_dict(best_ckpt["model"])
    student.eval()
    val_best = evaluate(student, teacher_wrap, val_items, window, device)
    log(f"BEST (step {best_ckpt['step']}) val ALL: {json.dumps(val_best['all'])}")
    log(f"BEST val BREATHY: {json.dumps(val_best['breathy'])}")

    # Export ONNX & benchmark CPU
    student_cpu = PrunedCascadedNet(cfg)
    student_cpu.load_state_dict(best_ckpt["model"], strict=True)
    student_cpu.eval()
    onnx_path = os.path.join(run_dir, f"{args.run_name}.onnx")
    onnx_info = export_onnx_and_bench(student_cpu, onnx_path, device, baseline_onnx)
    log(f"ONNX export & bench: {json.dumps(onnx_info)}")

    save_audio_samples(student_cpu.to(device), teacher_wrap, val_items, window, device,
                       os.path.join(run_dir, "audio_best"), max_clips=4)

    summary = {
        "run_name": args.run_name,
        "cfg": cfg,
        "params": params,
        "params_m": params / 1e6,
        "gmacs_per_sec": gmacs,
        "best_step": best_ckpt["step"],
        "sel_metric": best_metric,
        "val0_warmstart": val0,
        "val_best": val_best,
        "onnx": onnx_info,
        "teacher_ckpt_sha256": hashlib.sha256(open(args.teacher_ckpt, "rb").read()).hexdigest(),
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    writer.close()
    log(f"[{args.run_name}] DONE. Summary written to {os.path.join(run_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
