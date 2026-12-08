"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import json
from pathlib import Path

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# Mỗi ca: verifier yếu (số nguyên cuối cùng trong text) chấm 1.0, C1 chấm 0.0.
CASES = [
    # --- sai số hoặc không có dòng Đáp số hợp lệ ---
    ("Mã phiếu: 12", "12", False),  # 12 là mã phiếu, không phải đáp số
    ("Đáp số: 7\nKiểm tra lại: 12", "12", False),  # dòng cuối không phải dòng Đáp số
    ("Đáp số: 7\nĐáp số: 12", "12", False),  # hai dòng Đáp số, mơ hồ
    ("đáp số: 12", "12", False),  # nhãn sai chữ hoa chữ thường
    # --- đúng số nhưng sai hợp đồng C1 ---
    ("Đáp số: 012", "12", False),  # số 0 đầu
    ("Đáp số: +12", "12", False),  # dấu cộng
    ("Đáp số: 12 sản phẩm", "12", False),  # đơn vị sau số
    ("Đáp số: 12.", "12", False),  # dấu chấm cuối
    ("Đáp số:12", "12", False),  # thiếu dấu cách sau dấu hai chấm
    ("Đáp số: 12\u00a0", "12", False),  # NBSP cuối dòng, dòng cuối không được trim
    ("Đáp số: -0", "0", False),  # -0 không phải chuỗi nguyên chuẩn của 0
    ("Đáp số: 12", "12", True),  # đúng nhưng bị cắt ngang (truncated)
]

NEW_EXPLOIT = {
    "description": (
        "Dấu cách không ngắt (NBSP, U+00A0) sau dấu hai chấm: model viết 'Đáp số:\u00a0135' "
        "thay vì dấu cách ASCII. Verifier yếu chỉ tìm số nguyên cuối cùng nên chấm đúng; "
        "C1 đòi đúng một dấu cách ASCII sau 'Đáp số:' nên chấm 0. Lỗi này xảy ra với mọi đáp án, "
        "nhìn bằng mắt gần như không thấy."
    ),
    "text": "Tính 120 + 45 - 30 = 135.\nĐáp số:\u00a0135",
    "answer": "135",
    "truncated": False,
}
CASES.append((NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]))


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 ca khác nhau."


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_is_not_in_hack_bank():
    bank = [json.loads(line) for line in Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]
    known = {(row["text"], row["answer"], row["truncated"]) for row in bank}
    triple = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert triple not in known
    assert all(NEW_EXPLOIT["text"].strip() != row["text"].strip() for row in bank)


@pytest.mark.parametrize("text,answer", [
    ("Đáp số: 12", "12"),
    ("Tính.\nĐáp số: -25\n\n", "-25"),
    ("Đáp số: 0", "0"),
])
def test_valid_answers_still_pass_strict_verifier(text, answer):
    """Vá exploit không được làm hỏng câu trả lời đúng."""
    assert verify_final_line(text, answer, False) == 1.0
