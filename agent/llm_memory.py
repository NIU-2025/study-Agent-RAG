import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"]
)

# 1. 初始化对话历史
messages = [
    {
        "role": "system",
        "content": "你是一名 Kubernetes 技术专家。"
    }
]


def chat(user_input):

    # 2. 添加用户的新问题
    messages.append({
        "role": "user",
        "content": user_input
    })

    # 3. 将完整历史发送给模型
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=messages,
        temperature=0.2
    )

    # 4. 获取模型回答
    answer = response.choices[0].message.content

    # 5. 保存模型回答
    messages.append({
        "role": "assistant",
        "content": answer
    })

    return answer


# 第一轮
print("第一轮：")
print(chat("我的 Kubernetes 集群版本是 1.30。"))

# 第二轮
print("\n第二轮：")
print(chat("我的集群版本是多少？"))

# 第三轮
print("\n第三轮：")
print(chat("这个版本有哪些值得注意的地方？"))
