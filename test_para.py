from funasr import AutoModel

model = AutoModel(model="paraformer-zh", # 声学模型
                  vad_model="fsmn-vad",  # 语音活动检测（Voice Activity Detection, VAD）
                  punc_model="ct-punc",  # 标点预测模型
                  # spk_model="cam++",   # 说话人分离模型   
                 )

voice_path_list = [
    "./voice/01.wav",
    "./voice/02.wav",
    "./voice/vad_example.wav",
    "./voice/test.wav",
    "./voice/test_long.wav",
]

res = model.generate(input=voice_path_list,output_dir="./output")
for r in res:
    # print(r.keys())
    print(r["key"])
    print(r["text"])
    # print(len(r["text"]))
    # print(r["timestamp"])
    # print(len(r["timestamp"]))
    print("---------------------------------------------------------------------------------------")
