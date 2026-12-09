
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(
    dotenv_path=Path(__file__).resolve().parents[2] / ".env"
)

client = OpenAI(
    api_key=os.environ["RAG_API_KEY"],
    base_url=os.environ["RAG_EMBEDDING_BASE_URL"]
)

EMBEDDING_MODEL = os.environ["RAG_EMBEDDING_MODEL"]


def embed_texts(
    texts: list[str],
    batch_size: int = 32
) -> list[list[float]]:
    """
    批量将文本转换为向量。
    """

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("输入文本不能包含空字符串")

    all_vectors = []

    # 分批调用 Embedding API
    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            encoding_format="float"
        )

        # 按原始输入索引排序
        items = sorted(
            response.data,
            key=lambda item: item.index
        )

        vectors = [
            item.embedding
            for item in items
        ]

        if len(vectors) != len(batch):
            raise RuntimeError("Embedding 返回数量异常")

        all_vectors.extend(vectors)

    # 校验向量维度
    dimensions = len(all_vectors[0])

    if any(len(vector) != dimensions for vector in all_vectors):
        raise RuntimeError("Embedding 向量维度不一致")

    return all_vectors


if __name__ == "__main__":

    texts = [
        "Kubernetes 使用 containerd 作为容器运行时。",
        "Docker 是一种容器化技术。",
        "上海今天的天气非常晴朗。"
    ]

    vectors = embed_texts(texts)

    print("文本数量：", len(texts))
    print("向量数量：", len(vectors))
    print("向量维度：", len(vectors[0]))
    print("第一个向量前五个数字：", vectors[0][:5])
