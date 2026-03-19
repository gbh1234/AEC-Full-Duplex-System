import json
import numpy as np
from vosk import Model, KaldiRecognizer

class SpeechRecognizer:
    def __init__(self, model_path: str = "vosk-model-small-cn-0.22", sample_rate: int = 16000):
        """
        初始化 Vosk 语音识别引擎。
        如果模型路径不存在，会抛出异常，请确保提前下载好对应语言模型并解压。
        """
        self.sample_rate = sample_rate
        try:
            self.model = Model(model_path)
            self.recognizer = KaldiRecognizer(self.model, self.sample_rate)
            self.is_available = True
            print(f"[ASR] 成功加载 Vosk 模型: {model_path}")
        except Exception as e:
            print(f"[ASR] Vosk 模型加载失败，请检查路径是否正确: {model_path}\n{e}")
            self.is_available = False

    def reset(self):
        """重置识别器状态，通常在一段新语音开始时调用"""
        if self.is_available:
            self.recognizer = KaldiRecognizer(self.model, self.sample_rate)

    def feed_audio(self, audio_chunk) -> dict:
        """
        送入流式音频块进行识别。
        :param audio_chunk: 可以是 bytes (PCM 16-bit) 或 numpy array (float32 / int16)
        :return: dict 包含:
                 - "is_final": bool, 表示是否检测到语音结束（完整的一句）
                 - "text": str, 识别出的文本内容（如果 is_final=True 是完整句子，False 则是部分识别结果 partial）
        """
        if not self.is_available:
            return {"is_final": False, "text": ""}

        # 如果输入是 numpy 数组，统一转成 16-bit PCM bytes
        if isinstance(audio_chunk, np.ndarray):
            if audio_chunk.dtype == np.float32:
                pcm_data = (audio_chunk * 32768.0).astype(np.int16).tobytes()
            elif audio_chunk.dtype == np.int16:
                pcm_data = audio_chunk.tobytes()
            else:
                raise ValueError("不支持的 numpy 数据类型，需为 float32 或 int16")
        elif isinstance(audio_chunk, bytes):
            pcm_data = audio_chunk
        else:
            raise TypeError("audio_chunk 必须是 bytes 或 numpy array")

        # AcceptWaveform 返回 True 表示检测到静音/句子结束
        if self.recognizer.AcceptWaveform(pcm_data):
            res = json.loads(self.recognizer.Result())
            return {"is_final": True, "text": res.get("text", "")}
        else:
            res = json.loads(self.recognizer.PartialResult())
            return {"is_final": False, "text": res.get("partial", "")}

    def get_final_result(self) -> str:
        """强制获取缓冲区中剩余的最终识别结果"""
        if not self.is_available:
            return ""
        res = json.loads(self.recognizer.FinalResult())
        return res.get("text", "")
