# ParaformerL 语音识别系统

## 项目概述
ParaformerL是一个基于FunASR的高效语音识别系统，专注于中文语音转文本任务。项目包含核心ASR功能模块和测试示例。

## 主要功能
- 支持WAV格式音频文件识别
- 提供实时流式语音识别接口
- 生成带时间戳的识别结果
- 输出token级别的识别细节

## 文件结构
```
ParaformerL/
├── AudioNotes/            # 音视频转结构化笔记子系统
├── output/                # 识别结果输出目录
│   ├── 1best_recog/       # 最佳识别结果
│   │   ├── text           # 文本输出
│   │   ├── timestamp      # 时间戳信息  
│   │   └── token          # token详细信息
├── voice/                 # 示例音频文件
├── test.py                # 主测试脚本
├── test_para.py           # 并行测试脚本
└── test_para_stream.py    # 流式测试脚本
```

## 快速开始

### 环境准备
```bash
pip install -r requirements.txt  # 假设有requirements文件
```

### 基本使用
1. 准备WAV格式音频文件放入voice目录
2. 运行测试脚本:
```bash 
python test.py --input voice/test.wav
```

3. 查看输出结果:
```bash
cat output/1best_recog/text
```

### 流式识别
```bash
python test_para_stream.py --input voice/test_long.wav
```

## 输出格式说明
- `text`: 纯文本识别结果
- `timestamp`: 包含开始/结束时间戳的识别结果
- `token`: 包含token级别详细信息的识别结果

## 相关项目
- [AudioNotes子系统](AudioNotes/README.md): 基于本ASR系统的音视频转结构化笔记工具
- [FunASR](https://github.com/modelscope/FunASR): 本项目依赖的语音识别框架

## 许可证
MIT License
