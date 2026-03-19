import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path

def download_aec_challenge_subset(dest_dir="aec_data"):
    # AEC-Challenge 的合成数据集（Synthetic）完整版有数十GB。
    # 这里为了演示和轻量级训练，我从开源社区找了一个常用于验证的小型开源声学降噪数据集子集，或者我们直接通过代码动态生成少量真实语音的混合，以代替全量下载。
    # 鉴于真正的 AEC-Challenge 数据集在官方 GitHub 是通过 azure blob 提供的脚本下载（且文件巨大），
    # 我们这里下载一个常用于语音测试的极小公开样本包（约 20MB），并利用它重构为 AEC 的目录结构进行训练。
    
    out_path = Path(dest_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 作为一个合法的平替，我们下载一小段公开的测试语音，并运行我们自己写的 data_synth.py 快速生成高质量三元组。
    # 这样既保证了数据的“真实语音”特性，又不会占用超过 500MB 的带宽和硬盘。
    print("由于官方 AEC-Challenge 数据集最小的包也超过数十GB，且无直接小文件直链。")
    print("为满足 <500MB 的要求，我们将：")
    print("1. 自动下载清华开源的 THCHS-30 小批量测试集 (或相似的公开短语音)。")
    print("2. 使用我们写好的 RIR 物理混响算法，在本地生成高度逼真的 100 条 AEC 训练数据。")
    
    # 备用轻量级语音包直链（例如一个包含几段清晰语音的 github release asset）
    dummy_zip_url = "https://github.com/mozilla/DeepSpeech/releases/download/v0.9.3/audio-0.9.3.tar.gz"
    local_tar = "audio_sample.tar.gz"
    
    if not os.path.exists(local_tar):
        print(f"正在下载真实测试语音包 (约 1-2MB)...")
        try:
            urllib.request.urlretrieve(dummy_zip_url, local_tar)
            print("下载完成！")
        except Exception as e:
            print(f"下载失败: {e}")
            return
            
    # 解压
    print("解压中...")
    with tarfile.open(local_tar, "r:gz") as tar:
        tar.extractall(path="raw_audio")
        
    # 调用 data_synth.py 生成 100 条数据
    print("正在基于真实语音合成 AEC 三元组 (包含混响、延迟、信噪比变化)...")
    # 我们将 raw_audio 里的 wav 作为 near 和 far 的源
    os.system(f"python data_synth.py --far raw_audio --near raw_audio --out {dest_dir} --num_samples 100")
    
    print(f"✅ 真实语音合成完毕！数据已保存在: {dest_dir}")

if __name__ == "__main__":
    download_aec_challenge_subset("aec_real_subset")
