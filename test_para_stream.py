# -*- coding: utf-8 -*-
from funasr import AutoModel
import pyaudio
import numpy as np
import time
import os, sys,re
import operator
import torch
from transformers import BertTokenizer, BertForMaskedLM

# 封装标点符号预测模型
class PuncPre:
    def __init__(self, model_name="ct-punc"):
        # 修改调用方式，使用关键字参数
        self.model_loader = AutoModel(model=model_name)
    def predict(self, text):
        return self.model_loader.generate(text)[0]['text']

# 封装文本纠错器
class TextCorrection:

    def __init__(self, model_name="shibing624/macbert4csc-base-chinese"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)

    def get_errors(self, corrected_text, origin_text):
        sub_details = []
        for i, ori_char in enumerate(origin_text):
            if ori_char in [' ', '“', '”', '‘', '’', '琊', '\n', '…', '—', '擤']:
                # add unk word
                corrected_text = corrected_text[:i] + ori_char + corrected_text[i:]
                continue
            if i >= len(corrected_text):
                continue
            if ori_char != corrected_text[i]:
                if ori_char.lower() == corrected_text[i]:
                    # pass english upper char
                    corrected_text = corrected_text[:i] + ori_char + corrected_text[i + 1:]
                    continue
                sub_details.append((ori_char, corrected_text[i], i, i + 1))
        sub_details = sorted(sub_details, key=operator.itemgetter(2))
        return corrected_text, sub_details

    def correct_text(self, text):
        with torch.no_grad():
            outputs = self.model(
                **self.tokenizer([text], padding=True, return_tensors='pt').to(self.device)
            )
        ids = outputs.logits[0]
        _text = self.tokenizer.decode(torch.argmax(ids, dim=-1), skip_special_tokens=True).replace(' ', '')
        corrected_text = _text[:len(text)]
        corrected_text, _ = self.get_errors(corrected_text, text)
        return corrected_text

    def correct(self, text):
        return self.correct_text(text)
# 定义一个函数用于清除标点符号
def remove_punctuation(text):
    return re.sub(r'[^\w\s]', '', text)
# 封装所有参数到一个字典
params = {
    "chunk_size": [0, 10, 5],
    "encoder_chunk_look_back": 4,
    "decoder_chunk_look_back": 1,
    "TEXT_THRESHOLD": 10,
    "CHUNK": None,  # 后续根据 chunk_size 计算
    "FORMAT": pyaudio.paInt16,
    "CHANNELS": 1,
    "RATE": 16000,
    "VAD_THRESHOLD": 100,  # 降低阈值
    "BUFFER_SIZE": 3,
    "INTERVAL": 0.3
}

# 计算 CHUNK 的值
params["CHUNK"] = params["chunk_size"][1] * 960

# 加载模型
model = AutoModel(model="paraformer-zh-streaming")
# 初始化标点符号预测模型
punc_model = PuncPre()
# 初始化文本纠错器，可传入不同的模型名称
corrector = TextCorrection()

# 创建 pyaudio 对象
p = pyaudio.PyAudio()

# 打开音频输入流
stream = p.open(
    format=params["FORMAT"],
    channels=params["CHANNELS"],
    rate=params["RATE"],
    input=True,
    frames_per_buffer=params["CHUNK"]
)

print("* 开始录音")

audio_buffer = []
last_recognition_time = time.time()
cache = {}
full_text = ""

# 初始化累计新增文本长度为 0
accumulated_new_text_length = 0

try:
    while True:
        # 读取音频数据
        data = stream.read(params["CHUNK"])
        speech_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32)

        # 语音活动检测
        if np.all(np.abs(speech_chunk) < params["VAD_THRESHOLD"]):
            continue
        # 添加音频块到缓冲区
        audio_buffer.append(speech_chunk)
        # 检查是否达到识别条件
        current_time = time.time()

        if len(audio_buffer) >= params["BUFFER_SIZE"] and current_time - last_recognition_time >= params["INTERVAL"]:
            # print("合并缓冲区中的音频数据")
            combined_speech = np.concatenate(audio_buffer)
            is_final = False
            try:
                # print("开始语音识别")
                res = model.generate(
                    input=combined_speech,
                    cache=cache,
                    is_final=is_final,
                    chunk_size=params["chunk_size"],
                    encoder_chunk_look_back=params["encoder_chunk_look_back"],
                    decoder_chunk_look_back=params["decoder_chunk_look_back"]
                )
                # print(f"语音识别完成:{res}")
            except Exception as e:
                print(f"语音识别出错: {e}")
                continue

            # 提取和处理识别结果
            text_result = ''.join([r.get('text', '') for r in res if isinstance(r, dict)])
            if text_result:
                # 动态输出时刻识别结果
                prev_text_length = len(full_text) # 记录上一次处理后的文本长度
                full_text += text_result                
                new_text_length = len(full_text) - prev_text_length # 计算新增的文字量
                # 累计新增文字量
                accumulated_new_text_length += new_text_length

                # 当累计新增文字量达到一定量时，进行标点补全
                if accumulated_new_text_length >= params["TEXT_THRESHOLD"]:
                    full_text = remove_punctuation(full_text)
                    full_text = punc_model.predict(full_text)
                    # print("文本纠错内容",corrector.get_errors(corrector.correct(full_text),full_text))
                    full_text = corrector.correct(full_text)

                    # 非最后一次处理时，删除最后一个标点字符
                    if not is_final:
                        full_text = full_text[:-1]
                    output_text = f"当前识别内容: {full_text}"
                    # 手动输出并覆盖当前行
                    sys.stdout.write('\r' + output_text.ljust(120))
                    sys.stdout.flush()
                    # 重置累计新增文字量
                    accumulated_new_text_length = 0

            # 清空缓冲区并更新时间
            audio_buffer = []
            last_recognition_time = current_time

except KeyboardInterrupt:
    print("\n* 停止录音")
    # 处理剩余的音频数据
    if audio_buffer:
        combined_speech = np.concatenate(audio_buffer)
        is_final = True
        try:
            res = model.generate(
                input=combined_speech,
                cache=cache,
                is_final=is_final,
                chunk_size=params["chunk_size"],
                encoder_chunk_look_back=params["encoder_chunk_look_back"],
                decoder_chunk_look_back=params["decoder_chunk_look_back"]
            )
        except Exception as e:
            print(f"语音识别出错: {e}")
        else:
            text_result = ''.join([r.get('text', '') for r in res if isinstance(r, dict)])
            if text_result:
                full_text += text_result
                full_text = remove_punctuation(full_text)
                full_text = punc_model.predict(full_text)
                full_text = corrector.correct(full_text)
                # 最终处理：标点补全和语法纠错
                print("\r" + full_text)

finally:
    stream.stop_stream()
    stream.close()
    p.terminate()