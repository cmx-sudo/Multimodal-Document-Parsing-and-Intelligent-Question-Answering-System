#!/usr/bin/env python3
"""
evaluation/metrics.py 自检脚本
不依赖外部 API，本地直接跑：python3 scripts/test_metrics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.metrics import (
    anls_score,
    anls_score_multi,
    exact_match,
    f1_score,
    relaxed_accuracy,
    retrieval_recall_at_k_pages,
    mrr_pages,
    citation_accuracy,
    parse_citations_from_answer,
    estimate_cost_rmb,
    EvaluationResult,
)


def almost(a, b, tol=1e-6):
    return abs(a - b) < tol


def assert_close(a, b, name):
    ok = almost(a, b)
    flag = "[PASS]" if ok else "[FAIL]"
    print(f"{flag} {name}: got={a:.4f} exp={b:.4f}")
    return ok


def main():
    print("=== evaluation/metrics.py 自检 ===\n")
    results = []

    # 文本质量
    results.append(assert_close(anls_score("Hello world", "Hello world"), 1.0, "anls 完全匹配"))
    results.append(assert_close(exact_match("Hello", "hello"), 1.0, "EM 大小写不敏感"))
    results.append(
        assert_close(
            f1_score("the cat sat", "the cat sat on"), 6 / 7, "F1 部分重叠"
        )
    )
    results.append(
        assert_close(anls_score_multi("abc", ["xyz", "abc", "abd"]), 1.0, "ANLS 多参考")
    )

    # ChartQA Relaxed Acc（默认容忍 5%）
    results.append(assert_close(relaxed_accuracy("260亿", "260亿美元"), 1.0, "Relaxed=同数"))
    results.append(assert_close(relaxed_accuracy("200", "260"), 0.0, "Relaxed=误差>5%"))
    results.append(assert_close(relaxed_accuracy("258", "260"), 1.0, "Relaxed=误差<5%"))

    # 检索质量
    results.append(
        assert_close(retrieval_recall_at_k_pages([3, 4, 7], [4, 5], k=5), 0.5, "Recall@5")
    )
    results.append(assert_close(mrr_pages([3, 4, 5], [4, 7]), 0.5, "MRR=1/2"))
    results.append(assert_close(mrr_pages([3, 4, 5], [6]), 0.0, "MRR=0"))

    # 引用质量
    parsed = parse_citations_from_answer(
        "答案见 [Page 3] 和 [图 2]，详见 [Table 1]"
    )
    print(f"[INFO] 解析引用: pages={parsed['pages']} figures={parsed['figures']} tables={parsed['tables']}")
    results.append(parsed["pages"] == [3])
    results.append(parsed["figures"] == [2])
    results.append(parsed["tables"] == [1])

    results.append(
        assert_close(
            citation_accuracy([3, 5], [3, 4]),
            2 * (1 / 2 * 1 / 2) / (1 / 2 + 1 / 2),
            "Citation Acc F1",
        )
    )

    # 成本估算
    results.append(
        assert_close(estimate_cost_rmb("qwen-turbo", 10000), 0.003, "成本估算 qwen-turbo")
    )
    results.append(
        assert_close(estimate_cost_rmb("qwen-vl-max", 5000), 0.1, "成本估算 qwen-vl-max")
    )

    # EvaluationResult 聚合
    r = EvaluationResult()
    r.add_sample(
        question="Q1",
        prediction="260亿",
        ground_truth="260亿美元",
        all_answers=["260亿美元"],
        is_chart=True,
        retrieved_pages=[3, 4],
        relevant_pages=[4],
        tokens_used=1000,
        model_used="qwen-vl-max",
        latency_ms=2500,
        citations=[3, 4],
    )
    r.add_sample(
        question="Q2",
        prediction="不知道",
        ground_truth="是的",
        retrieved_pages=[1],
        relevant_pages=[2],
        tokens_used=500,
        model_used="qwen-vl-max",
        latency_ms=1200,
        citations=[],
    )
    m = r.compute_metrics()
    print("\n[INFO] EvaluationResult.compute_metrics() 输出：")
    for k, v in m.items():
        print(f"   {k}: {v}")

    results.append(m["num_samples"] == 2)
    results.append(m["total_tokens"] == 1500)
    results.append(almost(m["total_cost_rmb"], 0.03))

    print("\n=== 摘要表 ===")
    print(r.summary_table())

    passed = sum(1 for x in results if x)
    total = len(results)
    print(f"\n[结果] {passed}/{total} 通过")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
