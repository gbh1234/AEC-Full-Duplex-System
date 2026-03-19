import time
import numpy as np
import soundfile as sf
import torch
import webrtcvad
from pathlib import Path

# 导入模型和流式处理类
from crn_aec import CausalCRNAEC
from realtime_dialogue import StreamSTFT, StreamISTFT


def test_offline_stream():
    # 1. 准备数据路径
    dummy_dir = Path("dummy_dataset")
    far_path = dummy_dir / "farend_0001.wav"
    mic_path = dummy_dir / "nearend_mic_0001.wav"
    
    if not far_path.exists() or not mic_path.exists():
        raise FileNotFoundError("未找到 dummy_dataset 下的音频，请先运行 generate_dummy_data.py")
        
    # 2. 读取音频文件
    far_wav, sr_far = sf.read(str(far_path), dtype='float32', always_2d=False)
    mic_wav, sr_mic = sf.read(str(mic_path), dtype='float32', always_2d=False)
    assert sr_far == 16000 and sr_mic == 16000, "采样率必须为 16kHz"
    
    # 对齐长度
    min_len = min(len(far_wav), len(mic_wav))
    far_wav = far_wav[:min_len]
    mic_wav = mic_wav[:min_len]

    # 3. 初始化模块
    chunk_size = 256  # 16ms
    n_fft = 512
    device = torch.device("cpu")
    
    # 3.1 AEC 模型
    print("加载 AEC 模型...")
    aec_model = CausalCRNAEC(n_freq=n_fft // 2 + 1).to(device)
    aec_model.eval()
    
    # 尝试加载训练出来的权重
    ckpt_path = Path("_ckpt_dummy/crn_aec_epoch_0002.pt")
    if ckpt_path.exists():
        aec_model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
        print(f"成功加载检查点: {ckpt_path}")
        
    aec_state = aec_model.init_stream_state(batch_size=1, device=device)
    
    # 3.2 流式 STFT/ISTFT
    stft_mic = StreamSTFT(n_fft=n_fft, hop_length=chunk_size)
    stft_far = StreamSTFT(n_fft=n_fft, hop_length=chunk_size)
    istft = StreamISTFT(n_fft=n_fft, hop_length=chunk_size)
    
    # 3.3 VAD (需要 10ms, 20ms 或 30ms 的数据，我们传入 20ms 的块做测试，但目前系统处理粒度是 16ms)
    # 为兼容 WebRTC VAD 严格要求，我们维护一个 320 采样点 (20ms) 的缓冲器送给 VAD
    vad = webrtcvad.Vad(3)
    vad_buffer = np.array([], dtype=np.float32)
    vad_frame_len = 320  # 20ms @ 16kHz

    print("\n" + "="*50)
    print(f"开始离线流式模拟测试 | 音频总长: {min_len/16000:.2f}s | 帧长: {chunk_size} 采样点(16ms)")
    print("="*50 + "\n")

    # 预热模型 (消除 PyTorch 第一次初始化的开销干扰)
    with torch.no_grad():
        dummy_far = torch.zeros(1, 257, 1).to(device)
        dummy_mic = torch.zeros(1, 257, 1).to(device)
        aec_model.forward_stream(dummy_far, dummy_mic, aec_state)

    total_aec_time = 0.0
    num_frames = 0
    
    # 4. 模拟数据流切块
    for i in range(0, min_len, chunk_size):
        chunk_mic = mic_wav[i : i + chunk_size]
        chunk_far = far_wav[i : i + chunk_size]
        
        # 补齐尾部
        if len(chunk_mic) < chunk_size:
            chunk_mic = np.pad(chunk_mic, (0, chunk_size - len(chunk_mic)))
            chunk_far = np.pad(chunk_far, (0, chunk_size - len(chunk_far)))
            
        frame_idx = i // chunk_size
        
        # ---------------- AEC 流式处理阶段 ----------------
        t_start = time.perf_counter()
        
        # STFT
        X_mic = stft_mic.process(chunk_mic)
        X_far = stft_far.process(chunk_far)
        
        mag_mic = X_mic.abs().to(device)
        mag_far = X_far.abs().to(device)
        
        # Model
        with torch.no_grad():
            mask, aec_state = aec_model.forward_stream(mag_far, mag_mic, aec_state)
            
        # iSTFT
        X_clean = X_mic.to(device) * mask
        clean_chunk = istft.process(X_clean.cpu())
        
        t_end = time.perf_counter()
        aec_cost_ms = (t_end - t_start) * 1000.0
        
        total_aec_time += aec_cost_ms
        num_frames += 1
        
        # ---------------- VAD 检测阶段 ----------------
        vad_buffer = np.concatenate([vad_buffer, clean_chunk])
        vad_states = []
        while len(vad_buffer) >= vad_frame_len:
            vad_chunk = vad_buffer[:vad_frame_len]
            vad_buffer = vad_buffer[vad_frame_len:]
            
            # 转 PCM16
            pcm_data = (vad_chunk * 32768.0).astype(np.int16).tobytes()
            try:
                is_speech = vad.is_speech(pcm_data, 16000)
                vad_states.append(is_speech)
            except:
                vad_states.append(False)
        
        # 打印日志 (为了不刷屏，只打印前 50 帧和末尾几帧)
        if frame_idx < 50 or (min_len - i) < chunk_size * 5:
            vad_status_str = f"VAD状态: {vad_states}" if vad_states else "VAD状态: [缓冲中]"
            print(f"[Frame {frame_idx:04d}] AEC处理耗时: {aec_cost_ms:5.2f} ms | {vad_status_str}")
        elif frame_idx == 50:
            print("... (中间帧日志省略) ...")

    avg_time = total_aec_time / num_frames
    print("\n" + "="*50)
    print(f"✅ 测试完成！")
    print(f"总处理帧数: {num_frames} 帧")
    print(f"单帧平均 AEC 耗时: {avg_time:.2f} ms (需 < 16ms 才能满足实时要求)")
    if avg_time < 16.0:
        print("🎉 恭喜！模型具备完全的流式实时处理能力。")
    else:
        print("⚠️ 警告：模型单帧处理时间超过了 16ms，实时播放会产生卡顿和延迟。")

if __name__ == "__main__":
    test_offline_stream()
