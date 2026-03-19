import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

def _require(pkg: str) -> None:
    try:
        __import__(pkg)
    except Exception as e:
        raise RuntimeError(
            f"缺少依赖：{pkg}。请先安装 requirements.txt 中的依赖后再运行。"
        ) from e


_require("numpy")
_require("soundfile")
_require("pyroomacoustics")
_require("scipy")
_require("librosa")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import librosa  # noqa: E402
import pyroomacoustics as pra  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402


def list_audio_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    exts = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
    files = []
    for p in path.rglob("*"):
        # 忽略 mac/linux 产生的隐藏文件 ._xxxx
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("._"):
            files.append(p)
    files.sort()
    return files


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x
    if x.ndim == 2:
        return np.mean(x, axis=1)
    raise ValueError(f"不支持的音频维度：{x.shape}")


def rms(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + eps))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def normalize_to_rms_dbfs(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    r = rms(x)
    if r <= 0:
        return x
    target_rms = 10 ** (target_dbfs / 20.0)
    g = target_rms / r
    return (x * g).astype(np.float32, copy=False)


def read_audio(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    x = to_mono(np.asarray(x))
    if sr != target_sr:
        x = librosa.resample(x, orig_sr=sr, target_sr=target_sr, res_type="kaiser_best")
        sr = target_sr
    return x.astype(np.float32, copy=False), sr


def extract_or_pad(x: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    if x.size == 0:
        return np.zeros((length,), dtype=np.float32)
    if x.shape[0] >= length:
        start = int(rng.integers(0, x.shape[0] - length + 1))
        return x[start : start + length].astype(np.float32, copy=False)
    reps = int(math.ceil(length / x.shape[0]))
    y = np.tile(x, reps)[:length]
    return y.astype(np.float32, copy=False)


def db_to_amp(db: float) -> float:
    return float(10 ** (db / 20.0))


def scale_to_match_rms(x: np.ndarray, target_rms: float) -> np.ndarray:
    r = rms(x)
    if r <= 0:
        return x.astype(np.float32, copy=False)
    return (x * (target_rms / r)).astype(np.float32, copy=False)


def generate_rir(
    sr: int,
    rt60_s: float,
    rng: np.random.Generator,
    rir_max_seconds: float = 1.5,
) -> np.ndarray:
    for _ in range(30):
        room_dim = rng.uniform([3.0, 3.0, 2.2], [8.0, 8.0, 3.5]).astype(np.float32)
        try:
            absorption, max_order = pra.inverse_sabine(rt60_s, room_dim)
        except Exception:
            continue
        if not (0.01 <= float(absorption) <= 0.99):
            continue

        margin = 0.15
        mic = rng.uniform(room_dim * margin, room_dim * (1.0 - margin))
        ok = False
        for _ in range(10):
            src = rng.uniform(room_dim * margin, room_dim * (1.0 - margin))
            if float(np.linalg.norm(mic - src)) >= 0.5:
                ok = True
                break
        if not ok:
            continue

        room = pra.ShoeBox(
            room_dim.tolist(),
            fs=sr,
            materials=pra.Material(float(absorption)),
            max_order=int(max_order),
        )
        room.add_source(src.tolist())
        room.add_microphone_array(pra.MicrophoneArray(np.c_[mic], room.fs))
        room.compute_rir()
        rir = np.asarray(room.rir[0][0], dtype=np.float32)
        if rir.size == 0:
            continue
        max_len = int(sr * rir_max_seconds)
        rir = rir[:max_len]
        p = peak(rir)
        if p > 0:
            rir = (rir / p).astype(np.float32, copy=False)
        return rir

    raise RuntimeError("RIR 生成失败：多次尝试仍未成功，请检查 pyroomacoustics 安装或参数范围。")


def convolve_same(x: np.ndarray, h: np.ndarray, length: int) -> np.ndarray:
    y = fftconvolve(x, h, mode="full").astype(np.float32, copy=False)
    if y.shape[0] >= length:
        return y[:length]
    out = np.zeros((length,), dtype=np.float32)
    out[: y.shape[0]] = y
    return out


@dataclass
class SampleMeta:
    index: int
    far_path: str
    near_path: str
    sr: int
    segment_seconds: float
    rt60_s: float
    snr_db: float
    echo_to_near_db: float
    gain_applied: float


def safe_global_gain(signals: Iterable[np.ndarray], peak_target: float = 0.99) -> float:
    m = 0.0
    for s in signals:
        m = max(m, peak(s))
    if m <= 0:
        return 1.0
    if m <= peak_target:
        return 1.0
    return float(peak_target / m)


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32)
    x = np.clip(x, -1.0, 1.0)
    sf.write(str(path), x, sr, subtype="PCM_16")


def synth_one(
    far_path: Path,
    near_path: Path,
    out_dir: Path,
    index: int,
    sr: int,
    segment_seconds: float,
    rt60_range: Tuple[float, float],
    snr_range: Tuple[float, float],
    echo_to_near_db_range: Tuple[float, float],
    target_rms_dbfs: float,
    save_echo: bool,
    rng: np.random.Generator,
) -> SampleMeta:
    far, _ = read_audio(far_path, target_sr=sr)
    near, _ = read_audio(near_path, target_sr=sr)

    length = int(round(segment_seconds * sr))
    far = extract_or_pad(far, length, rng)
    near = extract_or_pad(near, length, rng)

    far = normalize_to_rms_dbfs(far, target_rms_dbfs)
    near = normalize_to_rms_dbfs(near, target_rms_dbfs)

    rt60_s = float(rng.uniform(rt60_range[0], rt60_range[1]))
    rir = generate_rir(sr=sr, rt60_s=rt60_s, rng=rng)

    echo_raw = convolve_same(far, rir, length=length)
    echo_to_near_db = float(rng.uniform(echo_to_near_db_range[0], echo_to_near_db_range[1]))
    echo_target_rms = rms(near) * db_to_amp(echo_to_near_db)
    echo = scale_to_match_rms(echo_raw, target_rms=echo_target_rms)

    mic_clean = (near + echo).astype(np.float32, copy=False)

    snr_db = float(rng.uniform(snr_range[0], snr_range[1]))
    noise = rng.normal(loc=0.0, scale=1.0, size=(length,)).astype(np.float32)
    noise_target_rms = rms(mic_clean) / db_to_amp(snr_db)
    noise = scale_to_match_rms(noise, target_rms=noise_target_rms)

    mic = (mic_clean + noise).astype(np.float32, copy=False)

    g = safe_global_gain([far, near, echo, mic], peak_target=0.99)
    if g != 1.0:
        far = (far * g).astype(np.float32, copy=False)
        near = (near * g).astype(np.float32, copy=False)
        echo = (echo * g).astype(np.float32, copy=False)
        mic = (mic * g).astype(np.float32, copy=False)

    sample_dir = out_dir / f"sample_{index:05d}"
    write_wav(sample_dir / "farend.wav", far, sr)
    write_wav(sample_dir / "nearend.wav", near, sr)
    write_wav(sample_dir / "nearend_mic.wav", mic, sr)
    if save_echo:
        write_wav(sample_dir / "echo.wav", echo, sr)

    meta = SampleMeta(
        index=index,
        far_path=str(far_path),
        near_path=str(near_path),
        sr=sr,
        segment_seconds=float(segment_seconds),
        rt60_s=rt60_s,
        snr_db=snr_db,
        echo_to_near_db=echo_to_near_db,
        gain_applied=float(g),
    )
    with (sample_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, ensure_ascii=False, indent=2)
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AEC 三元组数据合成：nearend(目标) / farend(参考) / nearend_mic(混合)",
    )
    p.add_argument("--far", type=str, help="远端纯净语音文件或目录", required=False)
    p.add_argument("--near", type=str, help="近端纯净语音文件或目录", required=False)
    p.add_argument("--out", type=str, help="输出目录", required=True)
    p.add_argument("--num_samples", type=int, default=100, help="生成样本数量")
    p.add_argument("--sr", type=int, default=16000, help="采样率")
    p.add_argument("--segment_seconds", type=float, default=10.0, help="每条样本时长(秒)")
    p.add_argument("--rt60_min", type=float, default=0.2, help="RT60 最小值(秒)")
    p.add_argument("--rt60_max", type=float, default=0.8, help="RT60 最大值(秒)")
    p.add_argument("--snr_min", type=float, default=5.0, help="白噪声 SNR 最小值(dB)")
    p.add_argument("--snr_max", type=float, default=15.0, help="白噪声 SNR 最大值(dB)")
    p.add_argument("--echo_near_db_min", type=float, default=-6.0, help="回声相对近端 RMS 比例(dB)最小值")
    p.add_argument("--echo_near_db_max", type=float, default=0.0, help="回声相对近端 RMS 比例(dB)最大值")
    p.add_argument("--target_rms_dbfs", type=float, default=-28.0, help="far/near 归一化 RMS(dBFS)")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--save_echo", action="store_true", help="额外保存 echo.wav")
    p.add_argument(
        "--demo",
        action="store_true",
        help="不依赖输入文件，生成随机示例数据(用于验证脚本可运行)",
    )
    return p.parse_args()


def gen_demo_wavs(tmp_dir: Path, sr: int, rng: np.random.Generator) -> Tuple[Path, Path]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * 12.0), dtype=np.float32) / float(sr)
    far = 0.08 * (np.sin(2 * np.pi * 180.0 * t) + 0.5 * np.sin(2 * np.pi * 320.0 * t))
    far += 0.01 * rng.normal(size=far.shape).astype(np.float32)
    near = 0.08 * (np.sin(2 * np.pi * 220.0 * t) + 0.5 * np.sin(2 * np.pi * 440.0 * t))
    near += 0.01 * rng.normal(size=near.shape).astype(np.float32)
    far_p = tmp_dir / "demo_far.wav"
    near_p = tmp_dir / "demo_near.wav"
    write_wav(far_p, far, sr)
    write_wav(near_p, near, sr)
    return far_p, near_p


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    if args.demo:
        far_files = []
        near_files = []
        far_p, near_p = gen_demo_wavs(out_dir / "_demo_inputs", sr=args.sr, rng=rng)
        far_files.append(far_p)
        near_files.append(near_p)
    else:
        if not args.far or not args.near:
            raise SystemExit("未指定 --far 与 --near。若仅验证运行，可加 --demo。")
        far_files = list_audio_files(Path(args.far))
        near_files = list_audio_files(Path(args.near))

    if len(far_files) == 0:
        raise SystemExit("未找到远端音频文件：--far")
    if len(near_files) == 0:
        raise SystemExit("未找到近端音频文件：--near")

    meta_path = out_dir / "meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as mf:
        for i in range(int(args.num_samples)):
            far_path = far_files[int(rng.integers(0, len(far_files)))]
            near_path = near_files[int(rng.integers(0, len(near_files)))]
            meta = synth_one(
                far_path=far_path,
                near_path=near_path,
                out_dir=out_dir,
                index=i,
                sr=int(args.sr),
                segment_seconds=float(args.segment_seconds),
                rt60_range=(float(args.rt60_min), float(args.rt60_max)),
                snr_range=(float(args.snr_min), float(args.snr_max)),
                echo_to_near_db_range=(float(args.echo_near_db_min), float(args.echo_near_db_max)),
                target_rms_dbfs=float(args.target_rms_dbfs),
                save_echo=bool(args.save_echo),
                rng=rng,
            )
            mf.write(json.dumps(asdict(meta), ensure_ascii=False) + "\n")

    print(f"已生成 {args.num_samples} 条样本：{out_dir}")
    print(f"索引文件：{meta_path}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
