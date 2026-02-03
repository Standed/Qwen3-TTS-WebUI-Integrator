# Qwen3-TTS Windows 一键整合包 (优化版)

<div align="center">
  <img src="optimized_version/asserts/791da651-784d-4767-8f3c-f8b7b84517cd.png" alt="Qwen3-TTS 宣传图" width="100%">
</div>

本项目是由 **西羊石AI视频** 制作的 Qwen3-TTS Windows 本地一键整合包。基于阿里 Qwen3-TTS 模型，提供了便捷的 WebUI 界面，支持声音克隆、语音设计和情绪控制。

## ✨ 主要功能

*   **⚡ 声音克隆 (Voice Clone)**: 上传 3-10 秒参考音频，即可快速克隆音色。
*   **🎨 语音设计 (Voice Design)**: 通过文字指令（如“生气”、“开心”）设计独特的语音风格。
*   **🎭 情绪控制 (Custom Voice)**: 精细控制预设或克隆角色的情绪表达。
*   **🚀 极致优化**: 内置环境自检、自动依赖安装、显卡加速检测，小白也能轻松上手。

## 📥 模型下载指南 (Model Download)

出于 GitHub 文件大小限制，本仓库**不包含**大型模型文件。请下载后按下述结构放入 `models` 文件夹。

**官方模型下载地址 (HuggingFace):**
> https://huggingface.co/collections/Qwen/qwen3-tts

请确保 `models` 目录结构如下：

```text
Qwen3-TTS/
├── models/
│   ├── Qwen3-TTS-12Hz-1.7B-Base/        # 基础模型
│   ├── Qwen3-TTS-12Hz-1.7B-VoiceDesign/ # 语音设计模型
│   └── Qwen3-TTS-12Hz-1.7B-CustomVoice/ # 情绪控制/自定义模型
```

## 🛠️ 安装与使用

1.  **下载代码**: 克隆本仓库或下载 Zip。
2.  **下载模型**: 将模型文件放入 `models` 目录。
3.  **准备环境**:
    *   本整合包原版自带 `walkingwithai` 嵌入式 Python 环境。
    *   如果您是开发者，请使用 `requirements.txt` 自行安装依赖：
        ```bash
        pip install -r requirements.txt
        ```
    *   **推荐安装**: CUDA 12.8 + PyTorch (以获得 GPU 加速)。
4.  **启动**:
    *   双击根目录下的 **`一键启动.bat`**。
    *   或者运行 `python optimized_version/app_optimized.py`。

## ⚠️ 注意事项

*   **路径**: 请确保解压路径**不含中文或空格**。
*   **显卡**: 推荐使用 NVIDIA 显卡以获得最佳速度。如检测到 **CPU**，请检查驱动。
*   **免责声明**: 本工具仅供学习和研究使用，请勿用于非法用途。

## 📞 联系作者

*   **作者**: 西羊石AI视频
*   **微信**: 741375926
