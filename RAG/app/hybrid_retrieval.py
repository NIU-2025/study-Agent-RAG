
import os
import re
import jieba
import requests

from rank_bm25 import BM25Okapi

from embedding_client import embed_texts
from vector_store import collection


def tokenize(text: str) -> list[str]:
    """
    中英文混合分词，保留技术名词和版本号。
    """

    pattern = (
        r"--?[A-Za-z][A-Za-z0-9_.-]*"
        r"|[A-Za-z][A-Za-z0-9_.:/+-]*"
        r"|\d+(?:\.\d+)+"
        r"|\d+"
        r"|[\u4e00-\u9fff]+"
    )

    parts = re.findall(pattern, text)

    tokens = []

    for part in parts:

        # 中文分词
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):

            words = jieba.lcut(part)

            tokens.extend(
                word.strip().lower()
                for word in words
                if word.strip()
            )

        # 英文技术名词、版本号等直接保留
        else:
            tokens.append(part.lower())

    return tokens


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    model: str | None = None,
) -> list[dict]:
    """
    调用远程 Reranker API 对候选结果进行精排。
    使用 Cohere 兼容格式（硅基流动等平台均支持）。
    """
    if not candidates:
        return []

    model = model or os.environ["LLM_RERANK_MODEL"]

    # 优先复用 LLM 的 key / base_url，硅基流动的 embedding 和 rerank 共用同一套凭证
    api_key = os.environ.get("RAG_API_KEY")
    base_url = os.environ.get("RAG_RERANK_BASE_URL")

    documents = [item["content"] for item in candidates]

    payload = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": top_k,
        "return_documents": True,
    }

    resp = requests.post(
        base_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()

    reranked = resp.json()["results"]

    # 按 API 返回的 index 回原候选列表，并写入 relevance_score
    results = []
    for hit in reranked:
        item = candidates[hit["index"]].copy()
        item["relevance_score"] = hit["relevance_score"]
        results.append(item)

    return results

def hybrid_search(
    query: str,
    doc_id: str,
    version_id: str,
    candidate_k: int = 20,
    final_k: int = 5,
    rrf_k: int = 60
):
    """
    混合检索：
    Vector Search + BM25 + RRF
    """

    # ==================================
    # 1. 构造统一的检索范围
    # ==================================

    where = {
        "$and": [
            {"doc_id": doc_id},
            {"version_id": version_id}
        ]
    }

    # ==================================
    # 2. 向量检索
    # ==================================

    query_vector = embed_texts([query])[0]

    vector_results = collection.query(
        query_embeddings=[query_vector],
        n_results=candidate_k,
        where=where,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    vector_ids = vector_results["ids"][0]

    # ==================================
    # 3. 获取当前范围内的文档
    # ==================================

    corpus = collection.get(
        where=where,
        include=[
            "documents",
            "metadatas"
        ]
    )

    corpus_ids = corpus["ids"]
    documents = corpus["documents"]
    metadatas = corpus["metadatas"]

    if not documents:
        return []

    # ==================================
    # 4. BM25 关键词检索
    # ==================================

    tokenized_corpus = [
        tokenize(text)
        for text in documents
    ]

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(tokenized_query)

    # 只保留有实际关键词匹配的结果
    bm25_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    bm25_indices = [
        i for i in bm25_indices
        if scores[i] > 0
    ][:candidate_k]

    bm25_ids = [
        corpus_ids[i]
        for i in bm25_indices
    ]

    # ==================================
    # 5. 统一保存候选记录
    # ==================================

    records = {}

    # BM25 候选
    for i in bm25_indices:

        chunk_id = corpus_ids[i]

        records[chunk_id] = {
            "chunk_id": chunk_id,
            "content": documents[i],
            "metadata": metadatas[i],
            "bm25_score": float(scores[i]),
            "vector_distance": None
        }

    # Vector 候选
    for i, chunk_id in enumerate(vector_ids):

        records[chunk_id] = {
            "chunk_id": chunk_id,
            "content": vector_results["documents"][0][i],
            "metadata": vector_results["metadatas"][0][i],
            "bm25_score": records.get(
                chunk_id, {}
            ).get("bm25_score"),
            "vector_distance": float(
                vector_results["distances"][0][i]
            )
        }

    # ==================================
    # 6. RRF 融合排名
    # ==================================

    rrf_scores = {}

    # 向量检索排名
    for rank, chunk_id in enumerate(
        vector_ids, start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_k + rank)
        )

    # BM25 排名
    for rank, chunk_id in enumerate(
        bm25_ids, start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_k + rank)
        )

    # ==================================
    # 7. 返回最终结果
    # ==================================

    ranked_ids = sorted(
        rrf_scores,
        key=lambda cid: rrf_scores[cid],
        reverse=True
    )[:final_k]

    results = []

    for chunk_id in ranked_ids:

        item = records[chunk_id].copy()

        item["rrf_score"] = rrf_scores[chunk_id]

        results.append(item)

    # ==================================
    # 8. Reranker 精排
    # ==================================

    results = rerank(
        query=query,
        candidates=results,
        top_k=final_k,
        model=os.environ["RAG_RERANK_MODEL"],
    )

    return results


if __name__ == "__main__":

    query = "Kubernetes 如何排查 containerd 问题？"

    results = hybrid_search(
        query=query,
        doc_id="doc_001",
        version_id="doc_001_v1",
        candidate_k=20,
        final_k=5
    )

    print("\n========== Hybrid Search ==========")

    for index, item in enumerate(results, start=1):

        print(f"\n排名：{index}")
        print("Chunk ID：", item["chunk_id"])
        print("内容：", item["content"])
        print("BM25 Score：", item["bm25_score"])
        print("Vector Distance：", item["vector_distance"])
        print("RRF Score：", round(item["rrf_score"], 6))
