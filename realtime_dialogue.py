import queue
import threading
import time
from typing import Optional

import numpy as np
import pyaudio
import torch
import webrtcvad

from crn_aec import CausalCRNAEC, CRNStreamState
from asr_engine import SpeechRecognizer


class StreamSTFT:
    def __init__(self, n_fft: int = 512, hop_length: int = 256):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(n_fft)
        # 流式缓存
        self.in_buffer = np.zeros(n_fft - hop_length, dtype=np.float32)

    def process(self, chunk: np.ndarray) -> torch.Tensor:
        """接收 hop_length 的时域数据，返回 1 帧频域复数谱"""
        x = np.concatenate([self.in_buffer, chunk])
        self.in_buffer = x[self.hop_length :]
        
        x_t = torch.from_numpy(x).unsqueeze(0) # [1, n_fft]
        # 不加 center，直接对 n_fft 长度做 stft
        X = torch.stft(
            x_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True
        ) # [1, F, 1]
        # 转为模型需要的 [B, 1, F, T]
        return X.unsqueeze(1)

class StreamISTFT:
    def __init__(self, n_fft: int = 512, hop_length: int = 256):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(n_fft)
        # overlap-add 缓存
        self.out_buffer = np.zeros(n_fft, dtype=np.float32)

    def process(self, X: torch.Tensor) -> np.ndarray:
        """接收 1 帧频域复数谱，返回 hop_length 时域音频"""
        # X 形状为 [1, 1, F, 1] => [1, F, 1]
        X = X.squeeze(1)
        
        # PyTorch 的 istft 在不使用 center=True 且长度只有 1 帧时会报错 "window overlap add min" 
        # 为了能够流式调用，我们直接使用 torch.fft.irfft 手动做 IDFT 和窗函数 OLA
        x_frame = torch.fft.irfft(X.squeeze(2), n=self.n_fft, dim=-1) # [1, n_fft]
        x_frame = x_frame * self.window
        x = x_frame.squeeze(0).numpy()
        
        # OLA
        self.out_buffer += x
        out_chunk = self.out_buffer[:self.hop_length].copy()
        # 移位并补零
        self.out_buffer[:-self.hop_length] = self.out_buffer[self.hop_length:]
        self.out_buffer[-self.hop_length:] = 0.0
        return out_chunk

class RealtimeDialogueSystem:
    def __init__(
        self,
        aec_model_path: str,
        vosk_model_path: str,
        sample_rate: int = 16000,
        chunk_size: int = 512,
        vad_aggressiveness: int = 3,
    ):
        self.sr = sample_rate
        self.chunk_size = chunk_size  # 若设为 256，则对应 16kHz 下的 16ms 帧长

        # 初始化 PyAudio
        self.pa = pyaudio.PyAudio()

        # 加载 AEC 模型
        self.device = torch.device("cpu")
        self.aec_model = CausalCRNAEC(n_freq=257).to(self.device)
        self.aec_model.eval()
        if aec_model_path:
            self.aec_model.load_state_dict(torch.load(aec_model_path, map_location=self.device)["model"])
            print(f"[Init] 加载模型权重: {aec_model_path}")
        self.aec_state: Optional[CRNStreamState] = None

        # STFT / iSTFT 流式处理器 (假设 16k采样率，32ms窗，16ms步长)
        self.stft_mic = StreamSTFT(n_fft=512, hop_length=self.chunk_size)
        self.stft_far = StreamSTFT(n_fft=512, hop_length=self.chunk_size)
        self.istft = StreamISTFT(n_fft=512, hop_length=self.chunk_size)

        # 初始化 VAD
        self.vad = webrtcvad.Vad(vad_aggressiveness)

        # 初始化 ASR (Vosk)
        self.asr = SpeechRecognizer(vosk_model_path, self.sr)

        # 线程通信队列与状态
        self.mic_queue = queue.Queue()  # 麦克风原始数据
        self.far_queue = queue.Queue()  # 远端播放的参考数据 (用于 AEC 对齐)
        self.aec_out_queue = queue.Queue()  # AEC 处理后的干净音频 (给 VAD)
        self.playback_queue = queue.Queue()  # 待播放的 TTS 音频流

        # 全局控制与锁
        self.is_running = False
        self.is_playing = False  # 标记系统是否正在播放音频
        self.playback_lock = threading.Lock()

        # 打断事件
        self.interrupt_event = threading.Event()

        # 线程句柄
        self.capture_thread = None
        self.vad_thread = None
        self.playback_thread = None

    def _process_aec_chunk(self, mic_chunk: np.ndarray, far_chunk: np.ndarray) -> np.ndarray:
        """调用 CRN 模型进行前向流式推理"""
        if self.aec_state is None:
            self.aec_state = self.aec_model.init_stream_state(batch_size=1, device=self.device)

        # 1. 提取复数谱和幅度谱
        X_mic = self.stft_mic.process(mic_chunk) # [1, F, 1]
        X_far = self.stft_far.process(far_chunk)
        
        mag_mic = X_mic.abs().to(self.device)
        mag_far = X_far.abs().to(self.device)

        with torch.no_grad():
            # 2. 模型前向，预测 IRM
            mask, self.aec_state = self.aec_model.forward_stream(mag_far, mag_mic, self.aec_state)
            
        # 3. 掩膜作用于麦克风复数谱
        X_clean = X_mic.to(self.device) * mask
        
        # 4. iSTFT 重建为时域信号
        clean_chunk = self.istft.process(X_clean.cpu())
        return clean_chunk

    def capture_worker(self):
        """线程1：音频采集与 AEC 处理 (生产者)"""
        print("[Capture] 线程启动")
        
        # 打开麦克风流
        stream_in = self.pa.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sr,
            input=True,
            frames_per_buffer=self.chunk_size,
        )

        while self.is_running:
            try:
                # 1. 读取麦克风数据
                in_data = stream_in.read(self.chunk_size, exception_on_overflow=False)
                mic_chunk = np.frombuffer(in_data, dtype=np.float32)

                # 2. 获取对应的远端参考信号（如果正在播放）
                far_chunk = np.zeros_like(mic_chunk)
                with self.playback_lock:
                    if self.is_playing and not self.far_queue.empty():
                        try:
                            far_chunk = self.far_queue.get_nowait()
                        except queue.Empty:
                            pass

                # 3. AEC 处理
                clean_chunk = self._process_aec_chunk(mic_chunk, far_chunk)

                # 4. 送入 VAD 队列
                self.aec_out_queue.put(clean_chunk)

            except Exception as e:
                print(f"[Capture] 异常: {e}")
                break

        stream_in.stop_stream()
        stream_in.close()
        print("[Capture] 线程退出")

    def vad_worker(self):
        """线程2：VAD 与打断检测 + ASR 语音识别 (消费者)"""
        print("[VAD] 线程启动")
        consecutive_speech_frames = 0
        consecutive_silence_frames = 0
        REQUIRED_FRAMES = 3  # 连续 3 帧判定为说话
        SILENCE_FRAMES = 30  # 连续 30 帧 (若帧长10ms即300ms) 判定为静音尾部，触发识别
        
        is_user_speaking = False

        # VAD 缓冲池 (为了满足 WebRTCVAD 对帧长的 10/20/30ms 要求)
        vad_buffer = np.array([], dtype=np.float32)
        vad_frame_len = int(self.sr * 0.02)  # 20ms

        while self.is_running:
            try:
                clean_chunk = self.aec_out_queue.get(timeout=0.1)
                
                vad_buffer = np.concatenate([vad_buffer, clean_chunk])
                
                while len(vad_buffer) >= vad_frame_len:
                    vad_chunk = vad_buffer[:vad_frame_len]
                    vad_buffer = vad_buffer[vad_frame_len:]
                    
                    # 转 int16 PCM 送给 VAD 和 ASR
                    pcm_data = (vad_chunk * 32768.0).astype(np.int16).tobytes()
                    
                    # VAD 判定
                    is_speech = False
                    try:
                        is_speech = self.vad.is_speech(pcm_data, self.sr)
                    except Exception as e:
                        pass
                    
                    # 流式送入 ASR
                    if is_user_speaking:
                        asr_res = self.asr.feed_audio(pcm_data)
                        # 如果需要可以打印 partial 结果
                        # if not asr_res["is_final"] and asr_res["text"]:
                        #     print(f"\r[ASR Partial]: {asr_res['text']}", end="", flush=True)

                    if is_speech:
                        consecutive_speech_frames += 1
                        consecutive_silence_frames = 0
                    else:
                        consecutive_silence_frames += 1
                        consecutive_speech_frames = 0

                    # 打断逻辑：检测到说话 且 系统正在播放
                    with self.playback_lock:
                        currently_playing = self.is_playing

                    if consecutive_speech_frames >= REQUIRED_FRAMES:
                        if not is_user_speaking:
                            is_user_speaking = True
                            print("\n[VAD] 用户开始说话...")
                            self.asr.reset()
                            self.asr.feed_audio(pcm_data)

                        if currently_playing and not self.interrupt_event.is_set():
                            print("\n[VAD] 触发打断！")
                            self.interrupt_event.set()

                    # 句尾检测逻辑：连续静音
                    if is_user_speaking and consecutive_silence_frames >= SILENCE_FRAMES:
                        is_user_speaking = False
                        print("\n[VAD] 用户说话结束。")
                        
                        final_text = self.asr.get_final_result()
                        if final_text.strip():
                            print(f"[ASR] 最终识别结果: {final_text}")
                            # TODO: 在这里可以将识别出的文本发送给 对话管理(DM) 大模型去生成下一句回复
                        else:
                            print("[ASR] 未识别到有效内容。")

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[VAD] 异常: {e}")
                break
                
        print("[VAD] 线程退出")

    def playback_worker(self):
        """线程3：音频播放 (TTS 消费者)"""
        print("[Playback] 线程启动")
        
        stream_out = self.pa.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sr,
            output=True,
            frames_per_buffer=self.chunk_size,
        )

        while self.is_running:
            # 如果触发了打断，清空播放队列
            if self.interrupt_event.is_set():
                with self.playback_lock:
                    self.is_playing = False
                    # 清空队列
                    while not self.playback_queue.empty():
                        self.playback_queue.get_nowait()
                    while not self.far_queue.empty():
                        self.far_queue.get_nowait()
                self.interrupt_event.clear()
                print("[Playback] 播放已中止，队列已清空。")

            try:
                # 获取待播放音频块
                play_chunk = self.playback_queue.get(timeout=0.05)
                
                with self.playback_lock:
                    self.is_playing = True
                    # 同时放入远端参考队列供 AEC 使用
                    self.far_queue.put(play_chunk.copy())

                # 实际播放
                out_data = play_chunk.astype(np.float32).tobytes()
                stream_out.write(out_data)

            except queue.Empty:
                with self.playback_lock:
                    self.is_playing = False
                continue
            except Exception as e:
                print(f"[Playback] 异常: {e}")
                break

        stream_out.stop_stream()
        stream_out.close()
        print("[Playback] 线程退出")

    def start(self):
        self.is_running = True
        self.capture_thread = threading.Thread(target=self.capture_worker, daemon=True)
        self.vad_thread = threading.Thread(target=self.vad_worker, daemon=True)
        self.playback_thread = threading.Thread(target=self.playback_worker, daemon=True)

        self.capture_thread.start()
        self.vad_thread.start()
        self.playback_thread.start()
        print("系统已启动...")

    def stop(self):
        self.is_running = False
        if self.capture_thread: self.capture_thread.join()
        if self.vad_thread: self.vad_thread.join()
        if self.playback_thread: self.playback_thread.join()
        self.pa.terminate()
        print("系统已停止。")

    def enqueue_tts_audio(self, audio_data: np.ndarray):
        """外部接口：将 TTS 生成的整段音频切块并送入播放队列"""
        # 确保在打断时不再塞入旧的音频
        if self.interrupt_event.is_set():
            return
            
        for i in range(0, len(audio_data), self.chunk_size):
            chunk = audio_data[i : i + self.chunk_size]
            if len(chunk) < self.chunk_size:
                chunk = np.pad(chunk, (0, self.chunk_size - len(chunk)))
            self.playback_queue.put(chunk)


if __name__ == "__main__":
    # 简单的运行测试骨架
    # 将 chunk_size 设为 256（16ms@16kHz），适配 stft_hop 和 VAD
    system = RealtimeDialogueSystem(
        aec_model_path=r"_ckpt_real\crn_aec_epoch_0005.pt", 
        vosk_model_path=r"vosk-model-small-cn-0.22\vosk-model-small-cn-0.22",
        chunk_size=256
    )
    system.start()

    try:
        # 模拟产生一段 TTS 音频并塞入队列
        print("\n[Main] 模拟塞入 5 秒的系统 TTS 回复...")
        fake_tts = np.random.randn(16000 * 5).astype(np.float32) * 0.1
        system.enqueue_tts_audio(fake_tts)
        
        # 运行一段时间观察
        time.sleep(10)
    except KeyboardInterrupt:
        print("\n[Main] 收到退出信号...")
    finally:
        system.stop()
