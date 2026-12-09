
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# 1. 创建模型客户端
client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
)

# 1. 发起流式请求
stream = client.chat.completions.create(
    model=os.environ["LLM_MODEL"],
    messages=[
        {
            "role": "system",
            "content": "你是一名 Kubernetes 技术专家。"
        },
        {
            "role": "user",
            "content": "详细介绍 Kubernetes 的整体架构。"
        }
    ],
    temperature=0.2,
    stream=True
)

# 2. 接收模型返回的数据片段
full_answer = []

for chunk in stream:
    # 部分服务可能会返回不包含 choices 的数据块
    if not chunk.choices:
        continue

    # 获取当前数据块中的文本
    content = chunk.choices[0].delta.content

    if content:
        # 立即打印，不等待完整回答
        print(content, end="", flush=True)

        # 同时保存每个片段
        full_answer.append(content)

# 3. 拼接完整回答
answer = "".join(full_answer)

print("\n\n模型生成完成")
