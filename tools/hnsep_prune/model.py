"""Prunable CascadedNet variants for HN-SEP lightweighting.

Does not modify production `backend/vocoder/hnsep_nets.py`.
`PrunedCascadedNet` subclasses `CascadedNet` so STFT/ISTFT, `forward`,
`bounded_mask` and `predict_fromaudio` are inherited unchanged. Only the
submodule widths differ (base width per stage, ASPP output width, LSTM width,
aux band widths).
"""
from __future__ import annotations

import torch
from torch import nn

from backend.vocoder.hnsep_nets import (
    BaseNet,
    CascadedNet,
    Conv2DBNActiv,
    Encoder,
    Decoder,
    ASPPModule,
    LSTMModule,
)

# Defaults reproduce the original HN-SEP model exactly (verified by identity test).
DEFAULT_CFG = {
    # stg1_low BaseNet width (orig nout//2 = 16); final 1x1 projects to c_aux1
    "b1": 16,
    # channels of l1 and h1 (orig nout//4 = 8); must be shared between low/high
    "c_aux1": 8,
    # stg2_low BaseNet width (orig nout = 32); final 1x1 projects to c_aux2
    "b2": 32,
    # channels of l2 and h2 (orig nout//2 = 16)
    "c_aux2": 16,
    # stg3_full BaseNet width (orig nout = 32)
    "b3": 32,
    # ASPP output channels = round(8 * b * aspp_ratio), can be a float or dict of floats
    "aspp_ratio": 1.0,
    # LSTM hidden width (total bidirectional output = nout_lstm)
    "lstm_s1_low": 128,
    "lstm_s1_high": 64,
    "lstm_s2_low": 128,
    "lstm_s2_high": 64,
    "lstm_s3": 128,
}


def _aspp_out(b: int, ratio) -> int:
    if isinstance(ratio, dict):
        # handled per key by caller
        raise ValueError("pass resolved float aspp ratio")
    r = float(ratio)
    return max(8, int(round(8 * b * r)))


class PrunedBaseNet(BaseNet):
    """Same topology/forward as BaseNet, with independent ASPP output width."""

    def __init__(self, nin, nout, nin_lstm, nout_lstm, aspp_out=None,
                 dilations=((4, 2), (8, 4), (12, 6)), fixed_length=True):
        nn.Module.__init__(self)
        self.enc1 = Conv2DBNActiv(nin, nout, 3, 1, 1)
        self.enc2 = Encoder(nout, nout * 2, 3, 2, 1)
        self.enc3 = Encoder(nout * 2, nout * 4, 3, 2, 1)
        self.enc4 = Encoder(nout * 4, nout * 6, 3, 2, 1)
        self.enc5 = Encoder(nout * 6, nout * 8, 3, 2, 1)

        if aspp_out is None:
            aspp_out = nout * 8
        self.aspp = ASPPModule(nout * 8, aspp_out, dilations, dropout=True)

        self.dec4 = Decoder(nout * 6 + aspp_out, nout * 6, 3, 1, 1)
        self.dec3 = Decoder(nout * (4 + 6), nout * 4, 3, 1, 1)
        self.dec2 = Decoder(nout * (2 + 4), nout * 2, 3, 1, 1)
        self.lstm_dec2 = LSTMModule(nout * 2, nin_lstm, nout_lstm)
        self.dec1 = Decoder(nout * (1 + 2) + 1, nout * 1, 3, 1, 1)
        self.fixed_length = fixed_length

    def __call__(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        h = self.aspp(e5)

        h = self.dec4(h, e4, fixed_length=self.fixed_length)
        h = self.dec3(h, e3, fixed_length=self.fixed_length)
        h = self.dec2(h, e2, fixed_length=self.fixed_length)
        h = torch.cat([h, self.lstm_dec2(h)], dim=1)
        h = self.dec1(h, e1, fixed_length=self.fixed_length)
        return h

    forward = __call__


def _ratio_for(aspp_ratio, key: str) -> float:
    if isinstance(aspp_ratio, dict):
        return float(aspp_ratio.get(key, aspp_ratio.get("default", 1.0)))
    return float(aspp_ratio)


class PrunedCascadedNet(CascadedNet):
    def __init__(self, cfg: dict | None = None, n_fft: int = 2048,
                 hop_length: int = 512, fixed_length: bool = True):
        nn.Module.__init__(self)
        c = dict(DEFAULT_CFG)
        if cfg:
            c.update(cfg)
        self.cfg = c

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.seg_length = 32 * hop_length
        self.is_complex = True
        self.is_mono = True
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.max_bin = n_fft // 2
        self.output_bin = n_fft // 2 + 1
        self.nin_lstm = self.max_bin // 2  # 512
        self.offset = 64
        nin = 2

        b1, ca1 = int(c["b1"]), int(c["c_aux1"])
        b2, ca2 = int(c["b2"]), int(c["c_aux2"])
        b3 = int(c["b3"])
        ar = c["aspp_ratio"]

        self.stg1_low_band_net = nn.Sequential(
            PrunedBaseNet(nin, b1, self.nin_lstm // 2, int(c["lstm_s1_low"]),
                          aspp_out=_aspp_out(b1, _ratio_for(ar, "s1_low")),
                          fixed_length=fixed_length),
            Conv2DBNActiv(b1, ca1, 1, 1, 0),
        )
        self.stg1_high_band_net = PrunedBaseNet(
            nin, ca1, self.nin_lstm // 2, int(c["lstm_s1_high"]),
            aspp_out=_aspp_out(ca1, _ratio_for(ar, "s1_high")),
            fixed_length=fixed_length,
        )
        self.stg2_low_band_net = nn.Sequential(
            PrunedBaseNet(nin + ca1, b2, self.nin_lstm // 2, int(c["lstm_s2_low"]),
                          aspp_out=_aspp_out(b2, _ratio_for(ar, "s2_low")),
                          fixed_length=fixed_length),
            Conv2DBNActiv(b2, ca2, 1, 1, 0),
        )
        self.stg2_high_band_net = PrunedBaseNet(
            nin + ca1, ca2, self.nin_lstm // 2, int(c["lstm_s2_high"]),
            aspp_out=_aspp_out(ca2, _ratio_for(ar, "s2_high")),
            fixed_length=fixed_length,
        )
        self.stg3_full_band_net = PrunedBaseNet(
            nin + ca1 + ca2, b3, self.nin_lstm, int(c["lstm_s3"]),
            aspp_out=_aspp_out(b3, _ratio_for(ar, "s3")),
            fixed_length=fixed_length,
        )
        self.out = nn.Conv2d(b3, nin, 1, bias=False)
        self.aux_out = nn.Conv2d(3 * b3 // 4, nin, 1, bias=False)


class MaskExport(nn.Module):
    """Pure real/imag mask wrapper matching rust/tools/export_hnsep.py.

    Input "spec": (1, 2, 1025, T) float32, Output "mask": (1, 2, 1025, T).
    """

    def __init__(self, net: CascadedNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        net = self.net
        x = spec[:, :, : net.max_bin]
        bandw = x.size()[2] // 2
        l1_in = x[:, :, :bandw]
        h1_in = x[:, :, bandw:]
        l1 = net.stg1_low_band_net(l1_in)
        h1 = net.stg1_high_band_net(h1_in)
        aux1 = torch.cat([l1, h1], dim=2)

        l2_in = torch.cat([l1_in, l1], dim=1)
        h2_in = torch.cat([h1_in, h1], dim=1)
        l2 = net.stg2_low_band_net(l2_in)
        h2 = net.stg2_high_band_net(h2_in)
        aux2 = torch.cat([l2, h2], dim=2)

        f3_in = torch.cat([x, aux1, aux2], dim=1)
        f3 = net.stg3_full_band_net(f3_in)

        mask = net.out(f3)
        real, imag = mask[:, :1], mask[:, 1:]
        # smooth sqrt inside prevents 0/0 NaN gradients at zero mask magnitude
        mag = torch.sqrt(real * real + imag * imag + 1e-6)
        scale = torch.tanh(mag) / (mag + 1e-8)
        mask = mask * scale
        return torch.nn.functional.pad(mask, (0, 0, 0, 1), mode="replicate")
