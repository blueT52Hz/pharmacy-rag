"""Metric tool tính bằng code (không gọi judge): thứ tự gọi, lời gọi thừa, khớp tham số chặt.

Điểm trả về trong [0, 1]; None nghĩa là metric không áp dụng cho câu này (không đưa vào trung bình).
"""
from __future__ import annotations

from collections import Counter


def tool_sequence(expected: list[str], called: list[str]) -> float | None:
    """1.0 nếu tên tool mong đợi xuất hiện đúng thứ tự (dãy con) trong các lời gọi; 0.0 nếu không."""
    if not expected:
        return None
    remaining = iter(called)
    return 1.0 if all(name in remaining for name in expected) else 0.0  # `in` trên iterator tiêu thụ tới chỗ khớp


def unnecessary_tool_calls(expected: list[str], called: list[str]) -> float | None:
    """Tỉ lệ lời gọi thừa (càng thấp càng tốt): tên không nằm trong tập mong đợi hoặc gọi vượt số lần mong đợi."""
    if not called:
        return None
    quota = Counter(expected)
    extra = 0
    for name in called:
        if quota[name] > 0:
            quota[name] -= 1
        else:
            extra += 1
    return extra / len(called)


def _same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))  # thứ tự id không quan trọng
    return a == b


def strict_args_match(expected_calls: list[dict], called: list[dict], strict_args: list[str]) -> float | None:
    """Tỉ lệ lời gọi mong đợi có lời gọi thật cùng tên và đúng giá trị ở mọi khóa trong `strict_args`.

    expected_calls/called: [{name, input_parameters}]. Tham số mềm (vd `tu_khoa`) không đòi khớp chữ.
    Lời gọi mong đợi không có khóa nghiêm ngặt nào thì không tính; không còn lời gọi nào để tính thì None.
    """
    if not strict_args:
        return None
    pool = list(called)
    considered = matched = 0
    for want in expected_calls:
        keys = [k for k in strict_args if k in (want.get("input_parameters") or {})]
        if not keys:
            continue
        considered += 1
        for call in pool:
            args = call.get("input_parameters") or {}
            if call["name"] == want["name"] and all(k in args and _same(args[k], want["input_parameters"][k]) for k in keys):
                pool.remove(call)  # mỗi lời gọi thật chỉ khớp một lời gọi mong đợi
                matched += 1
                break
    return matched / considered if considered else None
