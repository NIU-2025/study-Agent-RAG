
import json
from pathlib import Path

from hybrid_retrieval import hybrid_search
from reranker import rerank_chunks


BASE_DIR = Path(__file__).resolve().parents[1]

TEST_FILE = (
    BASE_DIR
    / "data"
    / "retrieval_test_cases.json"
)


def recall_at_k(retrieved_ids, relevant_ids, k):
    """
    计算 Recall@K
    """

    relevant_ids = set(relevant_ids)

    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    hits = len(retrieved & relevant_ids)

    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids, relevant_ids, k):
    """
    计算 Precision@K
    """

    if k <= 0:
        return 0.0

    relevant_ids = set(relevant_ids)

    hits = sum(
        1
        for chunk_id in retrieved_ids[:k]
        if chunk_id in relevant_ids
    )

    return hits / k


def reciprocal_rank_at_k(retrieved_ids, relevant_ids, k):
    """
    计算 Reciprocal Rank
    """

    relevant_ids = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


def evaluate():

    with open(
        TEST_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        test_cases = json.load(f)

    k = 5

    metrics = {
        "hybrid": [],
        "reranker": []
    }

    for case in test_cases:

        query = case["query"]

        relevant_ids = case["relevant_chunk_ids"]

        print("\n================================")
        print("测试问题：", query)

        # 第一阶段：混合检索
        candidates = hybrid_search(
            query=query,
            doc_id=case["doc_id"],
            version_id=case["version_id"],
            candidate_k=20,
            final_k=20
        )

        hybrid_ids = [
            item["chunk_id"]
            for item in candidates
        ]

        # 第二阶段：Reranker
        reranked = rerank_chunks(
            query=query,
            candidates=candidates,
            top_n=k
        )

        reranked_ids = [
            item["chunk_id"]
            for item in reranked
        ]

        # 计算两阶段指标
        for name, ids in [
            ("hybrid", hybrid_ids),
            ("reranker", reranked_ids)
        ]:

            result = {
                "recall": recall_at_k(
                    ids, relevant_ids, k
                ),

                "precision": precision_at_k(
                    ids, relevant_ids, k
                ),

                "mrr": reciprocal_rank_at_k(
                    ids, relevant_ids, k
                )
            }

            metrics[name].append(result)

        print("混合检索 Top-5：", hybrid_ids[:k])
        print("Reranker Top-5：", reranked_ids)

    # 计算所有测试问题的平均指标
    print("\n========== 最终评估结果 ==========")

    for name, results in metrics.items():

        print(f"\n{name.upper()}")

        for metric_name in [
            "recall",
            "precision",
            "mrr"
        ]:

            average = sum(
                item[metric_name]
                for item in results
            ) / len(results)

            print(
                f"{metric_name}@{k}: "
                f"{average:.4f}"
            )


if __name__ == "__main__":
    evaluate()
