"""
评测指标模块

对齐开题报告 §三（四）评测指标：
- 问答质量：ANLS（DocVQA）/ Relaxed Accuracy（ChartQA）/ Token-F1
- 检索质量：Recall@K（K=5,10）/ MRR
- 引用质量：Citation Accuracy
- 效率与成本：端到端延迟（ms）/ 单次成本（元）
"""

from typing import List, Optional, Dict, Any
import re
from collections import Counter


# ====================== 文本归一化 ======================
def normalize_text(text: str) -> str:
    """轻量归一化：去空白、统一大小写、去标点（保留中文字符）"""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    # 去除英文标点；中文标点保留可被 normalize 后大多消除
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", "", text)
    return text


# ====================== 问答质量 ======================
def levenshtein_distance(s1: str, s2: str) -> int:
    """编辑距离"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def anls_score(
    prediction: str, ground_truth: str, threshold: float = 0.5
) -> float:
    """ANLS (Average Normalized Levenshtein Similarity)，DocVQA 标准指标"""
    pred = normalize_text(prediction)
    gt = normalize_text(ground_truth)

    if not gt:
        return 1.0 if not pred else 0.0

    distance = levenshtein_distance(pred, gt)
    nld = distance / max(len(pred), len(gt))

    if nld < threshold:
        return 1.0 - nld
    return 0.0


def anls_score_multi(
    prediction: str, ground_truths: List[str], threshold: float = 0.5
) -> float:
    """ANLS：多个参考答案取最大值（DocVQA 官方做法）"""
    if not ground_truths:
        return 0.0
    return max(anls_score(prediction, gt, threshold) for gt in ground_truths)


def exact_match(prediction: str, ground_truth: str) -> float:
    pred = normalize_text(prediction)
    gt = normalize_text(ground_truth)
    return 1.0 if pred == gt else 0.0


def f1_score(prediction: str, ground_truth: str) -> float:
    """Token 级 F1，对自由文本答案敏感"""
    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def relaxed_accuracy(
    prediction: str, ground_truth: str, tolerance: float = 0.05
) -> float:
    """ChartQA 宽松准确率：数值答案误差 <= 5% 视为正确"""
    try:
        pred_nums = re.findall(r"[-+]?\d*\.?\d+", prediction)
        gt_nums = re.findall(r"[-+]?\d*\.?\d+", ground_truth)
        if not pred_nums or not gt_nums:
            return exact_match(prediction, ground_truth)
        pred_val = float(pred_nums[0])
        gt_val = float(gt_nums[0])
        if gt_val == 0:
            return 1.0 if abs(pred_val) < tolerance else 0.0
        rel_err = abs(pred_val - gt_val) / abs(gt_val)
        return 1.0 if rel_err <= tolerance else 0.0
    except (ValueError, IndexError):
        return exact_match(prediction, ground_truth)


# ====================== 检索质量 ======================
def retrieval_recall_at_k(
    retrieved_ids: List[str], relevant_ids: List[str], k: int = 5
) -> float:
    """Recall@K：Top-K 中包含相关文档的比例"""
    if not relevant_ids:
        return 0.0
    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    return len(retrieved_set & relevant_set) / len(relevant_set)


def retrieval_recall_at_k_pages(
    retrieved_pages: List[int], relevant_pages: List[int], k: int = 5
) -> float:
    """页码级 Recall@K：用于自建测试集（标注页码而非 chunk id）"""
    if not relevant_pages:
        return 0.0
    top_pages = set(retrieved_pages[:k])
    rel = set(relevant_pages)
    return len(top_pages & rel) / len(rel)


def mean_reciprocal_rank(
    retrieved_ids: List[str], relevant_ids: List[str]
) -> float:
    """MRR：第一个正确片段的倒数排名"""
    relevant_set = set(relevant_ids)
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def mrr_pages(
    retrieved_pages: List[int], relevant_pages: List[int]
) -> float:
    """页码级 MRR"""
    rel = set(relevant_pages)
    for i, p in enumerate(retrieved_pages):
        if p in rel:
            return 1.0 / (i + 1)
    return 0.0


# ====================== 引用质量 ======================
def parse_citations_from_answer(answer: str) -> Dict[str, List[int]]:
    """
    从回答中解析 [Page X] / [Figure X] / [Table X] / [图 X] / [表 X]
    返回 {"pages": [...], "figures": [...], "tables": [...]}
    """
    pages = [int(m) for m in re.findall(r"\[Page\s*(\d+)\]", answer, re.I)]
    pages += [int(m) for m in re.findall(r"\[第\s*(\d+)\s*页\]", answer)]
    figures = [int(m) for m in re.findall(r"\[Figure\s*(\d+)\]", answer, re.I)]
    figures += [int(m) for m in re.findall(r"\[图\s*(\d+)\]", answer)]
    tables = [int(m) for m in re.findall(r"\[Table\s*(\d+)\]", answer, re.I)]
    tables += [int(m) for m in re.findall(r"\[表\s*(\d+)\]", answer)]
    return {
        "pages": list(set(pages)),
        "figures": list(set(figures)),
        "tables": list(set(tables)),
    }


def citation_accuracy(
    predicted_citations: List[int], ground_truth_citations: List[int]
) -> float:
    """
    引用准确率（F1）：以页码集合为对象，计算预测与真实的 F1
    """
    if not ground_truth_citations:
        return 1.0 if not predicted_citations else 0.0
    pred_set = set(predicted_citations)
    gt_set = set(ground_truth_citations)
    if not pred_set:
        return 0.0
    hits = len(pred_set & gt_set)
    if hits == 0:
        return 0.0
    precision = hits / len(pred_set)
    recall = hits / len(gt_set)
    return 2 * precision * recall / (precision + recall)


# ====================== 成本估算 ======================
# 阿里云百炼参考价格（元 / 千 token），保守估计
PRICING_RMB_PER_1K_TOKENS = {
    # VLM
    "qwen-vl-max": 0.02,
    "qwen-vl-plus": 0.008,
    "qwen3-vl-max": 0.02,
    "glm-4.5v": 0.005,
    "doubao-1.5-vision-pro": 0.005,
    # 文本 LLM（用于打标签）
    "qwen-turbo": 0.0003,
    "qwen-plus": 0.002,
    # 兜底
    "default": 0.01,
}


def estimate_cost_rmb(model: str, total_tokens: int) -> float:
    """根据模型与 token 数估算 RMB 成本"""
    if total_tokens <= 0:
        return 0.0
    price = PRICING_RMB_PER_1K_TOKENS.get(
        model.lower(), PRICING_RMB_PER_1K_TOKENS["default"]
    )
    return price * total_tokens / 1000.0


# ====================== 评测聚合 ======================
class EvaluationResult:
    """
    评测结果聚合器

    每个 sample 至少包含：question / prediction / ground_truth
    可选字段（用于扩展指标）：
      - all_answers: List[str]            # ANLS 多答案
      - is_chart: bool                    # 触发 relaxed_acc
      - retrieved_pages: List[int]        # 检索到的页码（按序）
      - relevant_pages: List[int]         # 标注的相关页码
      - tokens_used: int / model_used: str # 计算成本
      - latency_ms: float                 # 端到端延迟
      - citations: List[int]              # 模型回答中解析出的页码
    """

    def __init__(self):
        self.samples: List[Dict[str, Any]] = []
        self.metrics: Dict[str, Any] = {}

    def add_sample(
        self,
        question: str,
        prediction: str,
        ground_truth: str,
        all_answers: Optional[List[str]] = None,
        is_chart: bool = False,
        retrieved_pages: Optional[List[int]] = None,
        relevant_pages: Optional[List[int]] = None,
        retrieved_ids: Optional[List[str]] = None,
        relevant_ids: Optional[List[str]] = None,
        tokens_used: int = 0,
        model_used: str = "",
        latency_ms: float = 0.0,
        citations: Optional[List[int]] = None,
        **extra,
    ):
        all_answers = all_answers or [ground_truth]
        sample = {
            "question": question,
            "prediction": prediction,
            "ground_truth": ground_truth,
            # 问答质量
            "anls": anls_score_multi(prediction, all_answers),
            "em": exact_match(prediction, ground_truth),
            "f1": f1_score(prediction, ground_truth),
            "relaxed_acc": relaxed_accuracy(prediction, ground_truth)
            if is_chart
            else None,
            # 检索质量
            "recall@5": retrieval_recall_at_k_pages(
                retrieved_pages or [], relevant_pages or [], 5
            )
            if relevant_pages
            else None,
            "recall@10": retrieval_recall_at_k_pages(
                retrieved_pages or [], relevant_pages or [], 10
            )
            if relevant_pages
            else None,
            "mrr": mrr_pages(
                retrieved_pages or [], relevant_pages or []
            )
            if relevant_pages
            else None,
            # 引用质量
            "citation_acc": citation_accuracy(
                citations or parse_citations_from_answer(prediction)["pages"],
                relevant_pages or [],
            )
            if relevant_pages
            else None,
            # 效率与成本
            "latency_ms": latency_ms,
            "tokens_used": tokens_used,
            "model_used": model_used,
            "cost_rmb": estimate_cost_rmb(model_used, tokens_used),
            **extra,
        }
        self.samples.append(sample)

    @staticmethod
    def _mean(values):
        valid = [v for v in values if v is not None]
        return sum(valid) / len(valid) if valid else None

    def compute_metrics(self) -> Dict[str, Any]:
        if not self.samples:
            return {}
        n = len(self.samples)
        self.metrics = {
            "num_samples": n,
            # 问答质量
            "anls": self._mean([s["anls"] for s in self.samples]),
            "exact_match": self._mean([s["em"] for s in self.samples]),
            "f1": self._mean([s["f1"] for s in self.samples]),
            "relaxed_accuracy": self._mean(
                [s["relaxed_acc"] for s in self.samples]
            ),
            # 检索质量
            "recall@5": self._mean([s["recall@5"] for s in self.samples]),
            "recall@10": self._mean([s["recall@10"] for s in self.samples]),
            "mrr": self._mean([s["mrr"] for s in self.samples]),
            # 引用质量
            "citation_accuracy": self._mean(
                [s["citation_acc"] for s in self.samples]
            ),
            # 效率与成本
            "avg_latency_ms": self._mean(
                [s["latency_ms"] for s in self.samples]
            ),
            "total_tokens": sum(s["tokens_used"] for s in self.samples),
            "total_cost_rmb": sum(s["cost_rmb"] for s in self.samples),
            "avg_cost_per_query_rmb": self._mean(
                [s["cost_rmb"] for s in self.samples]
            ),
        }
        return self.metrics

    def to_dict(self) -> Dict[str, Any]:
        return {"metrics": self.metrics, "samples": self.samples}

    def summary_table(self) -> str:
        """生成单实验的摘要表（markdown）"""
        m = self.metrics or self.compute_metrics()

        def _fmt(v, digits=4):
            if v is None:
                return "-"
            if isinstance(v, float):
                return f"{v:.{digits}f}"
            return str(v)

        rows = [
            ("样本数", _fmt(m["num_samples"], 0)),
            ("ANLS", _fmt(m["anls"])),
            ("Exact Match", _fmt(m["exact_match"])),
            ("Token-F1", _fmt(m["f1"])),
            ("Relaxed Acc", _fmt(m["relaxed_accuracy"])),
            ("Recall@5", _fmt(m["recall@5"])),
            ("Recall@10", _fmt(m["recall@10"])),
            ("MRR", _fmt(m["mrr"])),
            ("Citation Acc", _fmt(m["citation_accuracy"])),
            ("平均延迟 (ms)", _fmt(m["avg_latency_ms"], 0)),
            ("总 token", _fmt(m["total_tokens"], 0)),
            ("总成本 (元)", _fmt(m["total_cost_rmb"], 4)),
            ("单次平均成本 (元)", _fmt(m["avg_cost_per_query_rmb"], 4)),
        ]
        lines = ["| 指标 | 数值 |", "|------|------|"]
        for k, v in rows:
            lines.append(f"| {k} | {v} |")
        return "\n".join(lines)
