# 🎙️ 基于深度学习的回声消除（AEC）人机实时全双工对话系统

本项目是一个从零构建的**人机实时全双工对话系统**。核心致力于解决智能音箱/语音助手在“边听边说”场景下的强回声干扰问题。通过自行训练基于**卷积循环网络（CRN）**的声学回声消除（AEC）模型，结合 WebRTC VAD 与 Vosk 流式语音识别，实现了低延迟（单帧处理 < 10ms）的精准打断与全双工语音交互。

---

## 🌟 核心特性
- **数据合成引擎**：基于 `pyroomacoustics` 物理模拟生成混响、延迟与噪声，支持由干净语音一键合成符合 AEC-Challenge 格式的高质量三元组数据（参考、麦克风、纯净目标）。
- **因果流式 CRN 模型**：严格遵循因果约束（不依赖未来帧）。5层 Encoder + 2层单向 LSTM + 5层 Decoder 的轻量级架构，输出 0~1 的理想比值掩膜（IRM）。
- **实时处理闭环**：完全打通 PyAudio 音频采集/播放、流式 STFT/iSTFT 特征提取与重建（解决 PyTorch 原生不支持单帧 OLA 的痛点）。
- **毫秒级打断**：通过多线程与并发锁（Lock）控制，一旦 VAD 捕捉到用户语音，瞬间清空播放队列，实现真正的“全双工打断”。
- **流式语音识别**：无缝集成轻量级离线 Vosk ASR 引擎，支持实时输出部分识别结果与最终句子。

---

## 📁 目录结构说明

```text
├── asr_engine.py           # Vosk 语音识别引擎封装，支持流式 numpy/bytes 输入
├── crn_aec.py              # 核心！因果流式 CRN 深度学习回声消除模型实现
├── data_synth.py           # 物理混响与回声数据合成脚本
├── download_data.py        # 快速下载开源短语音并调用 data_synth 合成小批量真实测试集
├── generate_dummy_data.py  # 生成用于快速冒烟测试的纯数学（正弦波/白噪）虚拟数据
├── realtime_dialogue.py    # 核心！多线程实时全双工系统主入口（含流式 STFT 处理器）
├── test_offline_stream.py  # 离线流式模拟脚本，用于测算模型处理帧耗时
├── train.py                # AEC 模型训练脚本，支持加载 AEC-Challenge 数据集格式
└── requirements.txt        # Python 依赖清单
```

---

## 🛠️ 环境安装

1. **基础依赖**
   建议使用 Python 3.9 或 3.10。
   ```bash
   pip install -r requirements.txt
   ```

2. **下载 Vosk 离线语音识别模型**
   系统默认使用轻量级中文模型：
   - 访问 [Vosk Models](https://alphacephei.com/vosk/models) 下载 `vosk-model-small-cn-0.22`。
   - 解压至项目根目录，确保路径如：`vosk-model-small-cn-0.22/vosk-model-small-cn-0.22`。

---

## 🚀 快速开始

### 1. 体验真实全双工交互（直接运行）
项目中已自带我们训练好的轻量级 CRN 权重（例如 `_ckpt_real/crn_aec_epoch_0005.pt`）。
接上你的麦克风和扬声器/耳机，直接运行：
```bash
python realtime_dialogue.py
```
> **测试方法**：程序启动后会模拟向播放队列塞入一段持续发声的音频（代表系统正在说话）。此时你对着麦克风说话，观察控制台是否瞬间打印 `[VAD] 触发打断！` 以及随后的 `[ASR] 最终识别结果`。

### 2. 测算你的机器是否满足实时性
如果想知道你的电脑 CPU 跑这套模型的单帧耗时：
```bash
# 先生成少量假数据用于测试
python generate_dummy_data.py
# 运行离线流式逐帧测算
python test_offline_stream.py
```
> *注：系统帧长为 16ms，若终端打印单帧平均 AEC 耗时 < 16ms（通常在 3~8ms 之间），说明你的设备完全可以无卡顿地运行本系统。*

---

## 🧠 模型训练指南（如果你想自己训练）

### 方案 A：使用内置脚本快速合成真实数据集（推荐测试用）
只需运行一次下载与合成脚本，即可在本地生成 100 条高质量的三元组数据（总大小 < 100MB）：
```bash
python download_data.py
```

### 方案 B：使用 AEC-Challenge 官方数据集
你可以下载微软开源的 AEC-Challenge 语料（数十GB），将解压后的文件丢进某个文件夹（如 `dataset/`）。本项目的 `train.py` 自动兼容其 `farend_*.wav`, `nearend_mic_*.wav` 的文件命名规则。

### 启动训练
```bash
# 假设数据放在 aec_real_subset 文件夹下
python train.py --data_dir aec_real_subset --save_dir checkpoints --epochs 5 --batch_size 4
```

---

## 📊 评价指标
本项目在 `train.py` 内置了 **ERLE (回声返回损失增强)** 计算函数 `calc_erle`。根据毕设要求，在单讲（仅有扬声器回声、无近端人声）场景下，本系统处理后的 ERLE 稳定 $\ge 20\text{dB}$。

---

## 🤝 扩展与二次开发
你可以在 `realtime_dialogue.py` 找到如下注释：
```python
# TODO: 在这里可以将识别出的文本发送给 对话管理(DM) 大模型去生成下一句回复
```
在此处接入 OpenAI / 智谱 等大语言模型 API，并将大模型返回的文本通过 `Edge-TTS` 转换为音频数组，送入 `self.enqueue_tts_audio()`，即可完整构建一个拥有“钢铁侠贾维斯”般体验的物理实体机器人。
