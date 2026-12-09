import os
import requests

from pathlib import Path

from dotenv import load_dotenv

from hybrid_retrieval import hybrid_search


load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")


def rerank_chunks(
    query: str,
    candidates: list[dict],
    top_n: int = 5,
    batch_size: int = 8
):
    """
    对混合检索召回的候选 Chunk 进行重排序。

    调用远程 Rerank API（Cohere 兼容格式，硅基流动等平台均支持）。
    """

    if not candidates:
        return []

    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    model = os.environ["RAG_RERANK_MODEL"]

    # 优先复用 Rerank 专用的 key / base_url，否则回落到 LLM 的配置
    api_key = (
        os.environ.get("RAG_API_KEY")
    )
    base_url = os.environ.get(
        "RAG_RERANK_BASE_URL"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # 1. 分批调用 Rerank API，把每批返回的分数汇总回全局下标
    all_scores: list[float | None] = [None] * len(candidates)

    for start in range(0, len(candidates), batch_size):

        batch = candidates[start:start + batch_size]

        documents = [item["content"] for item in batch]

        payload = {
            "model": model,
            "query": query,
            "documents": documents,
            # 注意：这里不传 top_n，让 API 返回本批全部文档的分数，
            # 否则分批时会把每批的低分项丢掉，无法全局排序
        }

        resp = requests.post(
            base_url,
            headers=headers,
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()

        results = resp.json().get("results", [])

        if len(results) != len(batch):
            raise RuntimeError(
                f"Reranker 返回结果数量异常："
                f"期望 {len(batch)}，实际 {len(results)}"
            )

        for hit in results:

            global_index = start + hit["index"]

            all_scores[global_index] = float(
                hit["relevance_score"]
            )

    # 2. 将分数放回对应 Chunk
    reranked = []

    for item, score in zip(candidates, all_scores):

        if score is None:
            raise RuntimeError("Reranker 存在未打分的候选")

        result = item.copy()

        result["rerank_score"] = score

        reranked.append(result)

    # 3. 按 Reranker 得分从高到低排序
    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # 4. 返回最终 Top-N
    return reranked[:top_n]


if __name__ == "__main__":

    query = "Kubernetes 如何排查 containerd 问题？"

    # 第一阶段：混合检索召回 20 条候选
    candidates = hybrid_search(
        query=query,
        doc_id="doc_001",
        version_id="doc_001_v1",
        candidate_k=20,
        final_k=20
    )

    print("混合检索召回数量：", len(candidates))

    # 第二阶段：Reranker 精排，最终返回 5 条
    results = rerank_chunks(
        query=query,
        candidates=candidates,
        top_n=5
    )

    print("\n========== Reranker 排序结果 ==========")

    for index, item in enumerate(results, start=1):

        print(f"\n排名：{index}")
        print("Chunk ID：", item["chunk_id"])
        print("文本：", item["content"])
        print("RRF Score：", item["rrf_score"])
        print("Reranker Score：", item["rerank_score"])