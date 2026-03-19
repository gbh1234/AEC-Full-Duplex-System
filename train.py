import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from crn_aec import CausalCRNAEC


def read_wav_mono(path: Path, sr: int) -> torch.Tensor:
    x, x_sr = sf.read(str(path), dtype="float32", always_2d=False)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if int(x_sr) != int(sr):
        import librosa

        x = librosa.resample(x, orig_sr=int(x_sr), target_sr=int(sr), res_type="kaiser_best").astype(np.float32)
    return torch.from_numpy(x)


def stft_mag(
    x: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: torch.Tensor,
) -> torch.Tensor:
    if x.ndim == 1:
        x = x.unsqueeze(0)
    X = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=False,
        return_complex=True,
    )
    mag = X.abs()
    return mag


def irm_from_mags(mag_near: torch.Tensor, mag_mic: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    irm = mag_near / (mag_mic + eps)
    irm = torch.clamp(irm, 0.0, 1.0)
    return irm


@dataclass
class TrainBatch:
    mag_far: torch.Tensor
    mag_mic: torch.Tensor
    irm: torch.Tensor
    lengths: torch.Tensor


def pad_time(x: torch.Tensor, t: int) -> torch.Tensor:
    if x.shape[-1] == t:
        return x
    pad = t - x.shape[-1]
    return torch.nn.functional.pad(x, (0, pad))


def collate_train(batch: List[Dict[str, torch.Tensor]]) -> TrainBatch:
    lengths = torch.tensor([int(b["mag_far"].shape[-1]) for b in batch], dtype=torch.long)
    t_max = int(lengths.max().item())
    mag_far = torch.stack([pad_time(b["mag_far"], t_max) for b in batch], dim=0)
    mag_mic = torch.stack([pad_time(b["mag_mic"], t_max) for b in batch], dim=0)
    irm = torch.stack([pad_time(b["irm"], t_max) for b in batch], dim=0)
    return TrainBatch(mag_far=mag_far, mag_mic=mag_mic, irm=irm, lengths=lengths)


class AECDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sr: int = 16000,
        win_ms: float = 32.0,
        hop_ms: float = 16.0,
        max_seconds: Optional[float] = None,
        eps: float = 1e-8,
    ) -> None:
        self.root = Path(root_dir)
        self.sr = int(sr)
        self.win_length = int(round(self.sr * (win_ms / 1000.0)))
        self.hop_length = int(round(self.sr * (hop_ms / 1000.0)))
        self.n_fft = 1
        while self.n_fft < self.win_length:
            self.n_fft *= 2
        self.eps = float(eps)

        self._build_index()

        self.max_samples = None
        if max_seconds is not None:
            self.max_samples = int(round(float(max_seconds) * self.sr))

        self.window_cpu = torch.hann_window(self.win_length, periodic=True)

    def _build_index(self):
        samples = []
        # 兼容两种格式：
        # 1. 本项目合成的数据格式 (包含 meta.json)
        # 2. AEC Challenge 官方数据集格式 (每个子文件夹包含 farend.wav, nearend_mic.wav, nearend.wav, echo.wav 等，或者平铺带前缀的文件)
        
        # 尝试按文件夹扫描
        for d in self.root.iterdir():
            if not d.is_dir():
                continue
            
            far_path = d / "farend.wav"
            mic_path = d / "nearend_mic.wav"
            near_path = d / "nearend.wav"
            
            if far_path.exists() and mic_path.exists() and near_path.exists():
                samples.append(
                    {
                        "far": far_path,
                        "mic": mic_path,
                        "near": near_path,
                    }
                )
        
        # 如果没有扫描到文件夹格式，尝试扫描平铺前缀格式（比如 farend_0001.wav, nearend_mic_0001.wav...）
        if len(samples) == 0:
            import re
            far_files = list(self.root.glob("*farend*.wav"))
            for far_p in far_files:
                # 提取 file_id
                m = re.search(r"farend_(.+)\.wav", far_p.name)
                if m:
                    file_id = m.group(1)
                    mic_p = self.root / f"nearend_mic_{file_id}.wav"
                    near_p = self.root / f"nearend_{file_id}.wav"
                    if mic_p.exists() and near_p.exists():
                        samples.append({"far": far_p, "mic": mic_p, "near": near_p})
                else:
                    # 尝试匹配 AEC challenge 的可能平铺命名
                    pass
        
        self.samples = samples
        if len(self.samples) == 0:
            raise RuntimeError(f"未在目录中找到有效样本：{self.root}")
        print(f"找到 {len(self.samples)} 条训练样本。")

    def __len__(self) -> int:
        return len(self.samples)

    def _maybe_crop(self, x: torch.Tensor) -> torch.Tensor:
        if self.max_samples is None:
            return x
        if x.numel() <= self.max_samples:
            return x
        return x[: self.max_samples]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[int(idx)]
        far = read_wav_mono(sample["far"], sr=self.sr)
        near = read_wav_mono(sample["near"], sr=self.sr)
        mic = read_wav_mono(sample["mic"], sr=self.sr)

        n = min(int(far.numel()), int(near.numel()), int(mic.numel()))
        far = self._maybe_crop(far[:n])
        near = self._maybe_crop(near[:n])
        mic = self._maybe_crop(mic[:n])

        win = self.window_cpu
        mag_far = stft_mag(far, self.n_fft, self.hop_length, self.win_length, win)
        mag_near = stft_mag(near, self.n_fft, self.hop_length, self.win_length, win)
        mag_mic = stft_mag(mic, self.n_fft, self.hop_length, self.win_length, win)

        irm = irm_from_mags(mag_near, mag_mic, eps=self.eps)

        return {
            "mag_far": mag_far.squeeze(0),
            "mag_mic": mag_mic.squeeze(0),
            "irm": irm.squeeze(0),
        }


@dataclass
class TrainConfig:
    data_dir: str
    save_dir: str
    sr: int
    win_ms: float
    hop_ms: float
    max_seconds: Optional[float]
    batch_size: int
    num_workers: int
    lr: float
    epochs: int
    grad_clip: float
    seed: int
    device: str


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    b, f, t = target.shape
    mask = torch.arange(t, device=target.device).unsqueeze(0) < lengths.to(target.device).unsqueeze(1)
    mask = mask.unsqueeze(1).to(target.dtype)
    diff2 = (pred - target).pow(2) * mask
    denom = mask.sum().clamp_min(1.0)
    return diff2.sum() / denom


def save_checkpoint(
    save_dir: Path,
    epoch: int,
    model: nn.Module,
    optim: torch.optim.Optimizer,
    cfg: TrainConfig,
    loss: float,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optim": optim.state_dict(),
        "config": asdict(cfg),
        "loss": float(loss),
    }
    path = save_dir / f"crn_aec_epoch_{epoch:04d}.pt"
    torch.save(ckpt, str(path))
    with (save_dir / "latest.json").open("w", encoding="utf-8") as f:
        json.dump({"path": str(path), "epoch": int(epoch), "loss": float(loss)}, f, ensure_ascii=False, indent=2)
    return path


def calc_erle(mic_signal: torch.Tensor, out_signal: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """计算 ERLE (回声返回损失增强) - 仅在单讲(只有回声无近端语音)时有意义
    公式: 10 * log10( E[y^2(n)] / E[s^2(n)] )
    """
    e_mic = torch.mean(mic_signal ** 2, dim=-1)
    e_out = torch.mean(out_signal ** 2, dim=-1)
    erle = 10 * torch.log10((e_mic + eps) / (e_out + eps))
    return erle.mean()

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optim: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    losses: List[float] = []
    for batch in loader:
        mag_far = batch.mag_far.to(device)
        mag_mic = batch.mag_mic.to(device)
        irm = batch.irm.to(device)
        lengths = batch.lengths.to(device)

        pred = model(mag_far, mag_mic).squeeze(1)
        loss = masked_mse(pred, irm, lengths)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
        optim.step()

        losses.append(float(loss.detach().cpu().item()))
    return float(sum(losses) / max(len(losses), 1))


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--save_dir", type=str, default="./checkpoints")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--win_ms", type=float, default=32.0)
    p.add_argument("--hop_ms", type=float, default=16.0)
    p.add_argument("--max_seconds", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    return TrainConfig(
        data_dir=a.data_dir,
        save_dir=a.save_dir,
        sr=int(a.sr),
        win_ms=float(a.win_ms),
        hop_ms=float(a.hop_ms),
        max_seconds=None if a.max_seconds is None else float(a.max_seconds),
        batch_size=int(a.batch_size),
        num_workers=int(a.num_workers),
        lr=float(a.lr),
        epochs=int(a.epochs),
        grad_clip=float(a.grad_clip),
        seed=int(a.seed),
        device=str(a.device),
    )


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    device = torch.device(cfg.device)
    ds = AECDataset(
        root_dir=cfg.data_dir,
        sr=cfg.sr,
        win_ms=cfg.win_ms,
        hop_ms=cfg.hop_ms,
        max_seconds=cfg.max_seconds,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_train,
        drop_last=False,
    )

    n_freq = ds.n_fft // 2 + 1
    model = CausalCRNAEC(n_freq=n_freq).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    save_dir = Path(cfg.save_dir)
    best = math.inf
    for epoch in range(1, cfg.epochs + 1):
        avg_loss = train_one_epoch(model, loader, optim, device=device, grad_clip=cfg.grad_clip)
        is_best = avg_loss < best
        best = min(best, avg_loss)
        ckpt_path = save_checkpoint(save_dir, epoch, model, optim, cfg, avg_loss)
        print(f"epoch={epoch} loss={avg_loss:.6f} saved={ckpt_path} best={is_best}")


if __name__ == "__main__":
    main()

