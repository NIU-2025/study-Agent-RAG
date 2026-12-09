
from pathlib import Path

import chromadb

from embedding_client import embed_texts


# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 本地向量数据库目录
DB_PATH = BASE_DIR / "data" / "chroma_db"

# 创建持久化客户端
chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# 创建或获取 Collection
collection = chroma_client.get_or_create_collection(
    name="knowledge_chunks",
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)


def insert_chunks(chunks):
    """
    将 Chunk 向量化并写入 Chroma。
    """

    if not chunks:
        return

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    # 1. 文本向量化
    vectors = embed_texts(texts)

    # 2. 检查数据数量
    if not (
        len(ids) == len(texts) == len(vectors)
    ):
        raise ValueError("文本、ID、向量数量不一致")

    # 3. 写入向量数据库
    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas
    )

    print(f"成功写入 {len(ids)} 个 Chunk")


def search_chunks(
    query: str,
    doc_id: str,
    version_id: str,
    top_k: int = 3,
    similarity_threshold: float = 0.70
):
    """
    根据用户问题进行向量检索。
    """

    # 1. 用户问题向量化
    query_vector = embed_texts([query])[0]

    # 2. 向量检索
    results = collection.query(
        query_embeddings=[query_vector],

        n_results=top_k,

        # 只检索指定文档的指定版本
        where={
            "$and": [
                {"doc_id": doc_id},
                {"version_id": version_id}
            ]
        },

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    # 3. 整理检索结果
    retrieved = []

    for i in range(len(results["ids"][0])):

        distance = results["distances"][0][i]
        similarity = 1 - distance

        # 低于阈值，丢弃
        if similarity < similarity_threshold:
            continue

        retrieved.append({

            "chunk_id": results["ids"][0][i],

            "content": results["documents"][0][i],

            "metadata": results["metadatas"][0][i],

            "distance": distance,

            # 当前配置为 cosine 时：
            # distance = 1 - cosine similarity
            "similarity": similarity
        })

    return retrieved


if __name__ == "__main__":

    # 模拟已经完成解析和切分的文档
    chunks = [

        {
            "chunk_id": "doc_001_v1_chunk_001",

            "content": "Kubernetes 使用 containerd 作为容器运行时。",

            "metadata": {
                "doc_id": "doc_001",
                "version_id": "doc_001_v1",
                "department": "研发部",
                "page": 3
            }
        },

        {
            "chunk_id": "doc_001_v1_chunk_002",

            "content": "Kubelet 通过 CRI 接口与容器运行时进行交互。",

            "metadata": {
                "doc_id": "doc_001",
                "version_id": "doc_001_v1",
                "department": "研发部",
                "page": 4
            }
        },

        {
            "chunk_id": "doc_001_v1_chunk_003",

            "content": "Kubernetes 使用 Calico 作为集群网络插件。",

            "metadata": {
                "doc_id": "doc_001",
                "version_id": "doc_001_v1",
                "department": "研发部",
                "page": 5
            }
        },

        {
            "chunk_id": "doc_001_v1_chunk_004",

            "content": "排查 Kubernetes 中 containerd 问题需遵循“从 K8s 层到节点层，再到运行时底层”的路径。重点检查 CRI 连接状态、沙箱创建失败原因、镜像拉取问题及 shim 进程异常。。",

            "metadata": {
                "doc_id": "doc_001",
                "version_id": "doc_001_v1",
                "department": "研发部",
                "page": 6
            }
        }
    ]

    # 第一步：写入数据库
    insert_chunks(chunks)

    # 第二步：用户提问
    query = "Kubernetes 使用什么容器运行时？"

    # 第三步：检索
    results = search_chunks(
        query=query,
        doc_id="doc_001",
        version_id="doc_001_v1",
        top_k=3,
    )

    print("\n========== 检索结果 ==========")

    for item in results:

        print("\nChunk ID：", item["chunk_id"])
        print("文本：", item["content"])
        print("相似度参考值：", round(item["similarity"], 4))
        print("Metadata：", item["metadata"])
