from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CRNStreamState:
    enc_caches: List[torch.Tensor]
    lstm_state: Tuple[torch.Tensor, torch.Tensor]


class _CausalConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (2, 1),
    ) -> None:
        super().__init__()
        kf, kt = kernel_size
        self.kf = int(kf)
        self.kt = int(kt)
        self.pad_f = self.kf // 2
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(self.pad_f, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.kt - 1, 0, 0, 0))
        y = self.conv(x)
        y = self.bn(y)
        return self.act(y)

    def stream(self, x: torch.Tensor, cache: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if cache is None:
            cache = x.new_zeros((x.shape[0], x.shape[1], x.shape[2], self.kt - 1))
        x_cat = torch.cat([cache, x], dim=-1)
        y = self.conv(x_cat)
        y = self.bn(y)
        y = self.act(y)
        new_cache = x_cat[..., -(self.kt - 1) :]
        return y, new_cache


class _ConvT2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=(3, 1),
            stride=(2, 1),
            padding=(1, 0),
            output_padding=(1, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.deconv(x)
        y = self.bn(y)
        return self.act(y)


class CausalCRNAEC(nn.Module):
    def __init__(
        self,
        n_freq: int,
        enc_channels: Tuple[int, int, int, int, int] = (16, 32, 64, 128, 256),
        lstm_hidden: int = 512,
        lstm_layers: int = 2,
    ) -> None:
        super().__init__()
        self.n_freq = int(n_freq)
        self.n_freq_pad = int(((self.n_freq + 31) // 32) * 32)
        self.freq_pad = int(self.n_freq_pad - self.n_freq)
        self.enc_channels = tuple(int(c) for c in enc_channels)

        self.enc1 = _CausalConv2d(2, self.enc_channels[0])
        self.enc2 = _CausalConv2d(self.enc_channels[0], self.enc_channels[1])
        self.enc3 = _CausalConv2d(self.enc_channels[1], self.enc_channels[2])
        self.enc4 = _CausalConv2d(self.enc_channels[2], self.enc_channels[3])
        self.enc5 = _CausalConv2d(self.enc_channels[3], self.enc_channels[4])

        bottleneck_f = self.n_freq_pad // 32
        bottleneck_c = self.enc_channels[4]
        self.bottleneck_f = int(bottleneck_f)
        self.bottleneck_c = int(bottleneck_c)
        self.lstm_in = int(self.bottleneck_c * self.bottleneck_f)

        self.lstm = nn.LSTM(
            input_size=self.lstm_in,
            hidden_size=int(lstm_hidden),
            num_layers=int(lstm_layers),
            batch_first=True,
            bidirectional=False,
        )
        self.proj = nn.Linear(int(lstm_hidden), self.lstm_in)

        self.dec1 = _ConvT2d(self.bottleneck_c, self.enc_channels[3])
        self.dec2 = _ConvT2d(self.enc_channels[3] + self.enc_channels[3], self.enc_channels[2])
        self.dec3 = _ConvT2d(self.enc_channels[2] + self.enc_channels[2], self.enc_channels[1])
        self.dec4 = _ConvT2d(self.enc_channels[1] + self.enc_channels[1], self.enc_channels[0])
        self.dec5 = _ConvT2d(self.enc_channels[0] + self.enc_channels[0], self.enc_channels[0])

        self.mask_head = nn.Conv2d(self.enc_channels[0], 1, kernel_size=1)
        self.mask_act = nn.Sigmoid()

    def _pad_freq(self, x: torch.Tensor) -> torch.Tensor:
        if self.freq_pad <= 0:
            return x
        return F.pad(x, (0, 0, 0, self.freq_pad))

    def forward(self, mag_far: torch.Tensor, mag_mic: torch.Tensor) -> torch.Tensor:
        if mag_far.ndim == 3:
            mag_far = mag_far.unsqueeze(1)
        if mag_mic.ndim == 3:
            mag_mic = mag_mic.unsqueeze(1)
        x = torch.cat([mag_far, mag_mic], dim=1)
        x = self._pad_freq(x)

        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        z = self.enc5(s4)

        b, c, f, t = z.shape
        seq = z.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        seq, _ = self.lstm(seq)
        seq = self.proj(seq)
        z = seq.view(b, t, c, f).permute(0, 2, 3, 1).contiguous()

        y = self.dec1(z)
        y = torch.cat([y, s4], dim=1)
        y = self.dec2(y)
        y = torch.cat([y, s3], dim=1)
        y = self.dec3(y)
        y = torch.cat([y, s2], dim=1)
        y = self.dec4(y)
        y = torch.cat([y, s1], dim=1)
        y = self.dec5(y)

        m = self.mask_act(self.mask_head(y))
        m = m[:, :, : self.n_freq, :]
        return m

    def init_stream_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CRNStreamState:
        device = device if device is not None else next(self.parameters()).device
        dtype = dtype if dtype is not None else next(self.parameters()).dtype

        f1 = self.n_freq_pad
        f2 = f1 // 2
        f3 = f2 // 2
        f4 = f3 // 2
        f5 = f4 // 2

        kt = self.enc1.kt
        caches = [
            torch.zeros((batch_size, 2, f1, kt - 1), device=device, dtype=dtype),
            torch.zeros((batch_size, self.enc_channels[0], f2, kt - 1), device=device, dtype=dtype),
            torch.zeros((batch_size, self.enc_channels[1], f3, kt - 1), device=device, dtype=dtype),
            torch.zeros((batch_size, self.enc_channels[2], f4, kt - 1), device=device, dtype=dtype),
            torch.zeros((batch_size, self.enc_channels[3], f5, kt - 1), device=device, dtype=dtype),
        ]

        h0 = torch.zeros((self.lstm.num_layers, batch_size, self.lstm.hidden_size), device=device, dtype=dtype)
        c0 = torch.zeros((self.lstm.num_layers, batch_size, self.lstm.hidden_size), device=device, dtype=dtype)
        return CRNStreamState(enc_caches=caches, lstm_state=(h0, c0))

    @torch.no_grad()
    def forward_stream(
        self,
        mag_far: torch.Tensor,
        mag_mic: torch.Tensor,
        state: CRNStreamState,
    ) -> Tuple[torch.Tensor, CRNStreamState]:
        if mag_far.ndim == 3:
            mag_far = mag_far.unsqueeze(1)
        if mag_mic.ndim == 3:
            mag_mic = mag_mic.unsqueeze(1)
        x = torch.cat([mag_far, mag_mic], dim=1)
        x = self._pad_freq(x)

        s1, c1 = self.enc1.stream(x, state.enc_caches[0])
        s2, c2 = self.enc2.stream(s1, state.enc_caches[1])
        s3, c3 = self.enc3.stream(s2, state.enc_caches[2])
        s4, c4 = self.enc4.stream(s3, state.enc_caches[3])
        z, c5 = self.enc5.stream(s4, state.enc_caches[4])

        b, c, f, t = z.shape
        seq = z.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        seq, new_lstm_state = self.lstm(seq, state.lstm_state)
        seq = self.proj(seq)
        z = seq.view(b, t, c, f).permute(0, 2, 3, 1).contiguous()

        y = self.dec1(z)
        y = torch.cat([y, s4], dim=1)
        y = self.dec2(y)
        y = torch.cat([y, s3], dim=1)
        y = self.dec3(y)
        y = torch.cat([y, s2], dim=1)
        y = self.dec4(y)
        y = torch.cat([y, s1], dim=1)
        y = self.dec5(y)

        m = self.mask_act(self.mask_head(y))
        m = m[:, :, : self.n_freq, :]

        new_state = CRNStreamState(enc_caches=[c1, c2, c3, c4, c5], lstm_state=new_lstm_state)
        return m, new_state


def _smoke_test() -> None:
    torch.manual_seed(0)
    b = 2
    n_freq = 257
    t = 40
    model = CausalCRNAEC(n_freq=n_freq).eval()
    mag_far = torch.rand((b, n_freq, t))
    mag_mic = torch.rand((b, n_freq, t))

    full = model(mag_far, mag_mic)
    st = model.init_stream_state(batch_size=b, device=full.device, dtype=full.dtype)
    outs = []
    chunk = 7
    for i in range(0, t, chunk):
        o, st = model.forward_stream(mag_far[:, :, i : i + chunk], mag_mic[:, :, i : i + chunk], st)
        outs.append(o)
    stream = torch.cat(outs, dim=-1)
    diff = (full - stream).abs().max().item()
    print("max_abs_diff", diff)


if __name__ == "__main__":
    _smoke_test()

