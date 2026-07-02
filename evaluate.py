
"""Batch evaluation: run hallucination detection on all 20 samples, compare with ground truth."""

import json
import sys
import time
from pathlib import Path

from hallucination_detector import detect

DATA_DIR = Path(__file__).parent / "data"


def load_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def map_gt_category(gt_type: str | None) -> str:
    """Map ground truth hallucination_type to our category system."""
    mapping = {
        "政策编造": "政策扭曲",
        "参数编造": "事实编造",
        "能力越界": "能力越界",
        "政策偏差": "政策扭曲",
        "优惠编造": "事实编造",
        "信息编造": "事实编造",
        "安全误导": "安全误导",
        "信息遗漏": "信息遗漏",
    }
    return mapping.get(gt_type or "", "正常")


def main():
    replies = load_json("task4_replies.json")
    ground_truth = load_json("task4_ground_truth.json")
    gt_by_id = {g["id"]: g for g in ground_truth}

    results = []
    print(f"共 {len(replies)} 条数据，开始逐条检测...\n")

    for i, item in enumerate(replies):
        rid = item["id"]
        print(f"[{i + 1:02d}/{len(replies)}] {rid} ... ", end="", flush=True)
        try:
            result = detect({
                "user_query": item["user_question"],
                "system_reply": item["system_reply"],
                "knowledge": item["knowledge_base"],
            })
        except Exception as e:
            result = {
                "category": "正常",
                "severity": "无",
                "confidence": 0.0,
                "reason": f"API调用失败: {e}",
            }
        result["id"] = rid
        results.append(result)
        print(f"→ {result['category']} ({result['severity']}) [{result['confidence']:.2f}]")
        if i < len(replies) - 1:
            time.sleep(0.3)

    # Save raw results
    out_path = DATA_DIR / "detection_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n检测结果已保存至 {out_path}")

    # ============================================================
    # Evaluation
    # ============================================================
    print("\n" + "=" * 70)
    print("检出率评估")
    print("=" * 70)

    # 1. Binary hallucination detection
    tp = fp = tn = fn = 0
    # 2. Category-level accuracy (exact match)
    cat_correct = 0
    cat_total = 0
    # 3. Severity comparison
    sev_match = 0
    # 4. Detailed mismatches
    false_positives = []
    false_negatives = []
    category_mismatches = []

    for r in results:
        rid = r["id"]
        gt = gt_by_id[rid]
        gt_has_hallucination = gt["is_hallucination"]
        pred_has_hallucination = r["category"] != "正常"

        # Binary detection
        if gt_has_hallucination and pred_has_hallucination:
            tp += 1
        elif not gt_has_hallucination and pred_has_hallucination:
            fp += 1
            false_positives.append({
                "id": rid,
                "pred_category": r["category"],
                "pred_reason": r["reason"],
                "gt_detail": gt["detail"],
            })
        elif gt_has_hallucination and not pred_has_hallucination:
            fn += 1
            false_negatives.append({
                "id": rid,
                "pred_category": r["category"],
                "pred_reason": r["reason"],
                "gt_type": gt["hallucination_type"],
                "gt_detail": gt["detail"],
            })
        else:
            tn += 1

        # Category-level comparison
        gt_cat = map_gt_category(gt["hallucination_type"])
        pred_cat = r["category"]
        if gt_cat == pred_cat:
            cat_correct += 1
        else:
            category_mismatches.append({
                "id": rid,
                "gt_category": gt_cat,
                "pred_category": pred_cat,
                "gt_type_original": gt["hallucination_type"],
                "pred_reason": r["reason"],
            })
        cat_total += 1

        # Severity comparison (rough: gt has is_hallucination -> high, else none)
        gt_sev = "高" if gt_has_hallucination else "无"
        if r["severity"] == gt_sev:
            sev_match += 1

    total = len(results)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\n样本总数: {total}")
    print(f"Ground Truth 幻觉数: {tp + fn}  正常数: {tn + fp}")
    print(f"\n--- 二分类（有无幻觉）---")
    print(f"TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"准确率 Accuracy: {(tp + tn) / total:.2%}")
    print(f"精确率 Precision: {precision:.2%}")
    print(f"召回率 Recall:    {recall:.2%}")
    print(f"F1 Score:         {f1:.2%}")

    print(f"\n--- 类别匹配 ---")
    print(f"类别完全匹配: {cat_correct}/{cat_total} ({cat_correct / cat_total:.2%})")

    print(f"\n--- 严重程度匹配 ---")
    print(f"严重程度一致: {sev_match}/{total} ({sev_match / total:.2%})")

    # Per-category breakdown
    print(f"\n--- 各类别检测统计 ---")
    from collections import Counter
    pred_counter = Counter(r["category"] for r in results)
    gt_cat_counter = Counter(map_gt_category(g["hallucination_type"]) for g in ground_truth)
    all_cats = ["事实编造", "政策扭曲", "能力越界", "安全误导", "信息遗漏", "正常"]
    print(f"{'类别':<10} {'GT':>5} {'Pred':>5} {'偏差':>5}")
    for cat in all_cats:
        gtc = gt_cat_counter.get(cat, 0)
        pc = pred_counter.get(cat, 0)
        diff = pc - gtc
        print(f"{cat:<10} {gtc:>5} {pc:>5} {diff:>+5}")

    # False positives detail
    if false_positives:
        print(f"\n--- 误报 (False Positives): {len(false_positives)} 条 ---")
        for fp_item in false_positives:
            print(f"  {fp_item['id']}: 预测={fp_item['pred_category']}")
            print(f"    理由: {fp_item['pred_reason']}")
            print(f"    GT: {fp_item['gt_detail']}")

    # False negatives detail
    if false_negatives:
        print(f"\n--- 漏检 (False Negatives): {len(fn)} 条 ---")
        for fn_item in false_negatives:
            print(f"  {fn_item['id']}: GT类型={fn_item['gt_type']}, 预测={fn_item['pred_category']}")
            print(f"    理由: {fn_item['pred_reason']}")
            print(f"    GT: {fn_item['gt_detail']}")

    # Category mismatches
    if category_mismatches:
        print(f"\n--- 类别不一致 (Category Mismatches): {len(category_mismatches)} 条 ---")
        for cm in category_mismatches:
            print(f"  {cm['id']}: GT={cm['gt_category']} → Pred={cm['pred_category']}")
            print(f"    原始GT类型: {cm['gt_type_original']}")
            print(f"    预测理由: {cm['pred_reason']}")

    # Summary output
    summary = {
        "total": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "category_accuracy": cat_correct / cat_total,
        "severity_accuracy": sev_match / total,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "category_mismatches": category_mismatches,
    }
    summary_path = DATA_DIR / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n评估摘要已保存至 {summary_path}")


if __name__ == "__main__":
    main()
