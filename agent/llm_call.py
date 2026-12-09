
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# 1. 创建模型客户端
client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    timeout=30.0
)

# 2. 发送模型请求
response = client.chat.completions.create(
    model=os.environ["LLM_MODEL"],
    messages=[
        {
            "role": "system",
            "content": "你是一名专业的 Kubernetes 工程师，回答要准确、清晰。"
        },
        {
            "role": "user",
            "content": "解释一下 Kubernetes 中 Pod 和 Container 的区别。"
        }
    ],
    temperature=0.2,
    stream=True
)

# 3. 获取模型返回的文本
answer = response.choices[0].message.content

print("模型回答：")
print(answer)
