
import json
import re
from pathlib import Path
from collections import Counter


# ======================================
# 1. 路径配置
# ======================================

BASE = (
    Path(__file__).resolve().parent
    / "pretraining"
    / "fineweb"
)

SOURCE = BASE / "audit/samples/sample_1000.jsonl"

OUTPUT = BASE / "audit/samples/cleaned_1000.jsonl"

REVIEW = BASE / "audit/samples/review_required.jsonl"

EVENTS = BASE / "audit/samples/cleaning_events.jsonl"

REPORT = BASE / "audit/statistics/cleaning_report.json"

# 异常控制字符，不包含正常换行和制表符
CONTROL_CHARS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)


# ======================================
# 2. 单篇文档清洗函数
# ======================================

def clean_document(row):

    # 2.1 数据结构检查
    if not isinstance(row, dict):
        return "rejected", None, ["invalid_record"]

    text = row.get("text")

    if not isinstance(text, str):
        return "rejected", None, ["invalid_text"]

    # 2.2 基础格式规范化
    cleaned = text
    changes = []

    normalized = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    if normalized != cleaned:
        changes.append("normalize_newline")

    cleaned = normalized

    if cleaned.startswith("\ufeff"):
        cleaned = cleaned.removeprefix("\ufeff")
        changes.append("remove_bom")

    # 2.3 空文本检查
    if not cleaned.strip():
        return "rejected", None, ["empty_text"]

    # 2.4 可疑异常检测
    warnings = []

    if "\ufffd" in cleaned:
        warnings.append("unicode_replacement_character")

    if CONTROL_CHARS.search(cleaned):
        warnings.append("abnormal_control_character")

    if row.get("language") != "en":
        warnings.append("unexpected_language_metadata")

    # 可疑文档不直接删除，保留原始记录供审查
    if warnings:
        return "review", row, warnings

    # 2.5 输出清洗结果
    result = row.copy()
    result["text"] = cleaned

    if changes:
        return "modified", result, changes

    return "kept", result, []


# ======================================
# 3. 单元测试
# ======================================

def test_clean_document():

    assert clean_document(
        {"text": "Hello world.", "language": "en"}
    )[0] == "kept"

    assert clean_document(
        {"text": "   ", "language": "en"}
    )[0] == "rejected"

    assert clean_document(
        {"language": "en"}
    )[0] == "rejected"

    status, row, _ = clean_document(
        {"text": "\ufeffHello\r\nWorld", "language": "en"}
    )

    assert status == "modified"
    assert row["text"] == "Hello\nWorld"

    assert clean_document(
        {"text": "Hello\ufffdWorld", "language": "en"}
    )[0] == "review"

    assert clean_document(
        {"text": "Hello\x00World", "language": "en"}
    )[0] == "review"

    assert clean_document(
        {"text": "Bonjour", "language": "fr"}
    )[0] == "review"

    print("单元测试全部通过")


# ======================================
# 4. JSONL 写入函数
# ======================================

def write_jsonl(file, record):

    file.write(
        json.dumps(record, ensure_ascii=False) + "\n"
    )


# ======================================
# 5. 执行数据清洗
# ======================================

def main():

    test_clean_document()

    status_counts = Counter({
        "kept": 0,
        "modified": 0,
        "review": 0,
        "rejected": 0
    })

    reason_counts = Counter()

    total = 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    with SOURCE.open("r", encoding="utf-8") as src, \
         OUTPUT.open("w", encoding="utf-8") as out, \
         REVIEW.open("w", encoding="utf-8") as review, \
         EVENTS.open("w", encoding="utf-8") as events:

        for line_number, line in enumerate(src, 1):

            total += 1

            try:
                original = json.loads(line)

            except json.JSONDecodeError:

                status_counts["rejected"] += 1
                reason_counts["invalid_json"] += 1

                write_jsonl(events, {
                    "line_number": line_number,
                    "status": "rejected",
                    "reasons": ["invalid_json"]
                })

                continue

            status, result, reasons = clean_document(original)

            status_counts[status] += 1
            reason_counts.update(reasons)

            if status in ("kept", "modified"):
                write_jsonl(out, result)

            elif status == "review":
                write_jsonl(review, result)

            # 记录所有非原样保留的处理事件
            if status != "kept":

                metadata = (
                    original if isinstance(original, dict) else {}
                )

                write_jsonl(events, {
                    "line_number": line_number,
                    "id": metadata.get("id"),
                    "source_file": metadata.get("_source_file"),
                    "status": status,
                    "reasons": reasons
                })

    # ======================================
    # 6. 统计清洗结果
    # ======================================

    retained = (
        status_counts["kept"]
        + status_counts["modified"]
    )

    assert sum(status_counts.values()) == total

    report = {
        "policy": "conservative_cleaning_v1",
        "total_documents": total,

        "unchanged_documents": status_counts["kept"],

        "modified_documents": status_counts["modified"],

        "review_required_documents": status_counts["review"],

        "rejected_documents": status_counts["rejected"],

        "retained_documents": retained,

        "retention_rate": (
            round(retained / total, 6) if total else None
        ),

        "reason_statistics": dict(reason_counts)
    }

    with REPORT.open("w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== 数据清洗报告 ==========")

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        )
    )

    print("\n清洗结果:", OUTPUT)
    print("人工审查:", REVIEW)
    print("处理记录:", EVENTS)
    print("统计报告:", REPORT)


if __name__ == "__main__":
    main()
