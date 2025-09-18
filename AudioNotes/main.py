import os
import uuid
import asyncio
import chainlit as cl # 用于构建交互式聊天应用
from io import BytesIO # 导入字节流操作模块
from chainlit import ThreadDict # 导入线程字典模块
from chainlit.element import ElementBased   # 导入元素基类模块
from loguru import logger   # 导入日志记录模块
from app.services import data_layer  # 导入数据层模块
from app.services.asr_funasr import funasr  # 导入语音识别模块
from app.services.ollama import chat_with_ollama    # 导入Ollama聊天模块

from app.utils import utils  # 导入工具模块

# load environment variables
from dotenv import load_dotenv  # 导入环境变量加载模块

load_dotenv() # 加载环境变量

logger.remove() # 移除所有日志记录器
# 添加一个新的日志处理程序，将日志写入指定路径的文件，每 500MB 进行一次日志文件轮换
logger.add(f"{utils.storage_dir('logs')}/log.log", rotation="500 MB") 

data_layer.init()   # 初始化数据层

# 定义一个 Chainlit 的密码认证回调函数
@cl.password_auth_callback
def password_auth_callback(username: str, password: str):
    u = os.getenv("USERNAME", "admin") # 从环境变量中获取用户名，默认值为 "admin"
    p = os.getenv("PASSWORD", "admin") # 从环境变量中获取密码，默认值为 "admin"
    # 如果用户名和密码与环境变量中的值匹配，则返回一个用户对象
    if (username, password) == (u, p):
        return cl.User(
            identifier="admin", metadata={"role": "admin", "provider": "credentials"}
        )
    # 否则返回 None，表示认证失败
    else:
        return None


# 定义一个异步函数，当聊天会话开始时触发
@cl.on_chat_start
async def on_chat_start():
    # 初始化文件列表为 None
    files = None
    # 循环直到用户成功上传文件
    while files is None:
        # 创建一个询问文件的消息对象
        msg = cl.AskFileMessage(
            # 提示用户上传一个音频或视频文件
            content="请上传一个**音频/视频**文件",
            # 允许上传任何类型的文件
            accept=["*/*"],
            # 最大文件大小限制为 10240MB
            max_size_mb=10240,
        )
        # 发送询问文件的消息，并等待用户上传文件
        files = await msg.send()
    # 取上传的第一个文件
    file = files[0]

    # 创建一个消息对象，用于后续流式输出内容
    msg = cl.Message(content="")

    # 定义一个异步函数，用于转录上传的文件
    async def transcribe_file(uploaded_file):
        # 向用户流式输出文件上传成功并开始识别的消息
        await msg.stream_token(f"文件 《{uploaded_file.name}》 上传成功, 识别中...\n")
        # 获取当前的事件循环
        loop = asyncio.get_event_loop()
        # 在一个单独的执行器中调用 funasr.transcribe 函数进行转录，并等待结果
        result = await loop.run_in_executor(None, funasr.transcribe, uploaded_file.path)
        # 向用户流式输出识别结果
        await msg.stream_token(f"## 识别结果 \n{result}\n")
        # 返回识别结果
        return result

    # 定义一个异步函数，用于总结笔记
    async def summarize_notes(text):
        # 构建与 Ollama 对话的消息列表
        messages = [
            # 系统消息，告知 Ollama 其角色为笔记整理专家
            {"role": "system", "content": "你是一名笔记整理专家，根据用户提供的内容，整理出一份内容详尽的结构化的笔记"},
            # 用户消息，包含待整理的文本内容
            {"role": "user", "content": text},
        ]

        # 定义一个异步回调函数，用于在接收到 Ollama 的消息时流式输出
        async def on_message(content):
            await msg.stream_token(content)

        # 向用户流式输出开始整理笔记的消息
        await msg.stream_token("## 整理笔记\n\n")
        # 调用 chat_with_ollama 函数与 Ollama 进行对话，并传入回调函数
        await chat_with_ollama(messages, callback=on_message)

    # 调用 transcribe_file 函数进行文件转录，并等待结果
    asr_result = await transcribe_file(file)
    # 调用 summarize_notes 函数对转录结果进行笔记整理，并等待完成
    await summarize_notes(asr_result)
    # 发送消息到用户界面
    await msg.send()

# 定义一个异步函数，当接收到音频块时触发
@cl.on_audio_chunk
async def on_audio_chunk(chunk: cl.AudioChunk):
    # 如果是音频块的起始部分
    if chunk.isStart:
        # 创建一个字节流缓冲区
        buffer = BytesIO()
        # 设置缓冲区的文件名，根据音频的 MIME 类型确定扩展名
        buffer.name = f"input_audio.{chunk.mimeType.split('/')[1]}"
        # 将缓冲区存储到用户会话中
        cl.user_session.set("audio_buffer", buffer)
        # 将音频的 MIME 类型存储到用户会话中
        cl.user_session.set("audio_mime_type", chunk.mimeType)
    # 将音频块的数据写入缓冲区
    cl.user_session.get("audio_buffer").write(chunk.data)

# 定义一个异步函数，当音频输入结束时触发
@cl.on_audio_end
async def on_audio_end(elements: list[ElementBased]):
    # 从用户会话中获取音频缓冲区
    audio_buffer: BytesIO = cl.user_session.get("audio_buffer")
    # 将缓冲区的指针移动到起始位置
    audio_buffer.seek(0)
    # 生成一个唯一的文件名，用于保存音频文件
    file_path = f"{utils.upload_dir()}/{str(uuid.uuid4())}.wav"
    # 以二进制写入模式打开文件
    with open(file_path, "wb") as f:
        # 将缓冲区中的音频数据写入文件
        f.write(audio_buffer.read())

    # 调用 funasr.transcribe 函数对音频文件进行转录
    result = funasr.transcribe(file_path)
    # 创建一个消息对象，包含转录结果
    await cl.Message(
        content=result,
        type="user_message",
    ).send()

    # 调用 chat 函数进行后续的聊天处理
    await chat()

# 定义一个异步函数，用于处理聊天逻辑
async def chat():
    # 将当前聊天上下文转换为 OpenAI 格式的历史记录
    history = cl.chat_context.to_openai()
    # 记录历史记录到日志
    logger.info(history)

    # 创建一个消息对象，用于流式输出聊天内容
    msg = cl.Message(content="")
    # 构建与 Ollama 对话的初始消息列表
    messages = [
        # 系统消息，告知 Ollama 其角色为笔记整理专家
        {"role": "system", "content": "你是一名笔记整理专家，严格根据音频识别的结果和整理的笔记内容，回答用户的问题。"},
        # 用户消息，用于触发 Ollama 进行音频识别和笔记整理
        {"role": "user", "content": "请识别这段音频文件并且整理成结构化的笔记"},
    ]
    # 将历史聊天记录添加到消息列表中
    messages.extend(history)
    # 记录完整的消息列表到日志
    logger.info(messages)

    # 定义一个异步回调函数，用于在接收到 Ollama 的消息时流式输出
    async def on_message(content):
        await msg.stream_token(content)

    # 调用 chat_with_ollama 函数与 Ollama 进行对话，并传入回调函数
    await chat_with_ollama(messages, callback=on_message)
    # 发送消息到用户界面
    await msg.send()

# 定义一个异步函数，当接收到用户消息时触发
@cl.on_message
async def on_message(message: cl.Message):
    # 调用 chat 函数处理聊天逻辑
    await chat()

# 定义一个异步函数，当聊天会话恢复时触发
@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    # 此处可以添加聊天恢复时的处理逻辑，目前为空
    pass
