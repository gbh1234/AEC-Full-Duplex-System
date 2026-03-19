import os
import numpy as np
import soundfile as sf
from pathlib import Path

def generate_dummy_data(output_dir: str, num_samples: int = 10, sr: int = 16000, duration: float = 3.0):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    num_frames = int(sr * duration)
    
    for i in range(1, num_samples + 1):
        file_id = f"{i:04d}"
        
        # 1. 远端参考信号 (farend): 正弦波扫频或随机噪声
        t = np.linspace(0, duration, num_frames, endpoint=False)
        far_signal = 0.1 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.random.randn(num_frames)
        
        # 2. 纯净近端信号 (nearend): 不同的正弦波
        near_signal = 0.1 * np.sin(2 * np.pi * 880 * t)
        
        # 3. 麦克风混合信号 (nearend_mic): 近端 + 回声(远端的衰减延迟) + 噪声
        # 简单模拟回声：将远端信号延迟一小段并衰减
        delay_frames = int(0.05 * sr) # 50ms 延迟
        echo_signal = np.zeros_like(far_signal)
        echo_signal[delay_frames:] = 0.5 * far_signal[:-delay_frames]
        
        mic_signal = near_signal + echo_signal + 0.01 * np.random.randn(num_frames)
        
        # 保证不越界并转为 float32
        far_signal = np.clip(far_signal, -1.0, 1.0).astype(np.float32)
        near_signal = np.clip(near_signal, -1.0, 1.0).astype(np.float32)
        mic_signal = np.clip(mic_signal, -1.0, 1.0).astype(np.float32)
        
        # 保存文件
        far_file = out_path / f"farend_{file_id}.wav"
        near_file = out_path / f"nearend_{file_id}.wav"
        mic_file = out_path / f"nearend_mic_{file_id}.wav"
        
        sf.write(str(far_file), far_signal, sr, subtype='PCM_16')
        sf.write(str(near_file), near_signal, sr, subtype='PCM_16')
        sf.write(str(mic_file), mic_signal, sr, subtype='PCM_16')
        
    print(f"✅ 成功生成 {num_samples} 组假数据，保存在: {out_path.absolute()}")
    print("示例文件：")
    print(f"  - {far_file.name}")
    print(f"  - {near_file.name}")
    print(f"  - {mic_file.name}")

if __name__ == "__main__":
    generate_dummy_data("dummy_dataset", num_samples=10, sr=16000, duration=3.0)
