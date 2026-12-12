"""Bước 7: vẽ biểu đồ cho báo cáo từ các file kết quả trong results/.

Chạy từ thư mục pharmacy-rag:
    .venv\\Scripts\\python.exe -m experiments.chunking.render_report_assets
"""
import json

import matplotlib

# "Agg": chỉ xuất ra file ảnh, không mở cửa sổ.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.chunking.prepare_sample_docs import CHUNKING_DIR

RESULTS_DIR = CHUNKING_DIR / "results"
ASSETS_DIR = CHUNKING_DIR / "report-assets"

# Cách đang dùng tô xanh để nổi bật, các cách còn lại tô xám.
CURRENT_COLOR = "#2a78d6"
OTHER_COLOR = "#b4b2ab"
BACKGROUND_COLOR = "#fcfcfb"
TEXT_COLOR = "#0b0b0b"
MUTED_TEXT_COLOR = "#52514e"

# Tên trong file kết quả -> tên hiện trên biểu đồ.
LABELS = {
    "current": "Gom câu 800 ký tự, có tiêu đề (đang dùng)",
    "section-400": "Theo mục 400 ký tự",
    "section-800": "Theo mục 800 ký tự",
    "section-1200": "Theo mục 1200 ký tự",
    "semantic": "Theo ý nghĩa",
    "current+no-header": "Gom câu 800 ký tự, bỏ tiêu đề",
    "current-400": "Gom câu 400 ký tự",
    "current-600": "Gom câu 600 ký tự",
    "current-1200": "Gom câu 1200 ký tự",
    "current-overlap-0": "Gom câu 800 ký tự, lặp 0 câu",
    "current-overlap-2": "Gom câu 800 ký tự, lặp 2 câu",
}


def read_results(file_name):
    path = RESULTS_DIR / file_name
    return json.loads(path.read_text(encoding="utf-8"))


def find_result(results, variant_name):
    for result in results:
        if result["variant"] == variant_name:
            return result
    raise ValueError("Không thấy kết quả của: " + variant_name)


def draw_chart(results, title, file_name):
    """Mỗi cách một thanh ngang, thanh càng dài càng tốt."""
    # barh vẽ từ dưới lên, nên xếp tăng dần để cách tốt nhất nằm trên cùng.
    ordered = sorted(results, key=lambda result: result["hit_5000"])
    total = ordered[0]["questions"]

    names = [LABELS[result["variant"]] for result in ordered]
    scores = [result["hit_5000"] for result in ordered]
    colors = []
    for result in ordered:
        if result["variant"] == "current":
            colors.append(CURRENT_COLOR)
        else:
            colors.append(OTHER_COLOR)

    height = 1.4 + 0.45 * len(ordered)
    figure, axes = plt.subplots(figsize=(8, height), facecolor=BACKGROUND_COLOR)
    axes.set_facecolor(BACKGROUND_COLOR)
    bars = axes.barh(names, scores, color=colors, height=0.6)

    # Ghi số ở đầu mỗi thanh nên không cần trục số và đường lưới.
    labels = [f"{score}/{total}" for score in scores]
    axes.bar_label(bars, labels=labels, padding=4, color=TEXT_COLOR)
    # Trục bắt đầu từ 0 để độ dài thanh không phóng đại chênh lệch.
    axes.set_xlim(0, total)
    axes.set_xticks([])
    axes.tick_params(axis="y", length=0, labelcolor=TEXT_COLOR)
    for side in ["top", "right", "bottom"]:
        axes.spines[side].set_visible(False)
    axes.spines["left"].set_color(OTHER_COLOR)

    figure.suptitle(title, x=0.02, ha="left", color=TEXT_COLOR, fontsize=13)
    axes.set_title(
        f"Số câu tìm đúng trong 5000 ký tự đầu (tổng {total} câu)",
        loc="left",
        color=MUTED_TEXT_COLOR,
        fontsize=10,
    )

    figure.tight_layout()
    path = ASSETS_DIR / file_name
    figure.savefig(path, dpi=200)
    plt.close(figure)
    print("Đã vẽ:", path)


def main():
    ASSETS_DIR.mkdir(exist_ok=True)
    round_1 = read_results("round1-select.json")
    # Vòng 2 gốc gom câu. File round2-select.json giờ là vòng 2 gốc theo mục.
    round_2 = read_results("round2-select-base-current.json")
    holdout = read_results("round1-holdout.json")

    draw_chart(round_1, "Vòng 1: năm cách cắt", "round1.png")

    # Vòng 2 so với cách gốc, mà cách gốc đã chạy ở vòng 1.
    header_test = [find_result(round_1, "current"), find_result(round_2, "current+no-header")]
    draw_chart(header_test, "Vòng 2: dòng tiêu đề đầu đoạn", "round2.png")

    # Vòng 3 và 4 chỉ đổi một thứ của cách gom câu. Độ dài 800 và lặp 1 câu là cách gốc ở vòng 1.
    round_3 = read_results("round3-select.json")
    length_test = [
        find_result(round_3, "current-400"),
        find_result(round_3, "current-600"),
        find_result(round_1, "current"),
        find_result(round_3, "current-1200"),
    ]
    draw_chart(length_test, "Vòng 3: độ dài đoạn của cách gom câu", "round3.png")

    round_4 = read_results("round4-select.json")
    overlap_test = [
        find_result(round_4, "current-overlap-0"),
        find_result(round_1, "current"),
        find_result(round_4, "current-overlap-2"),
    ]
    draw_chart(overlap_test, "Vòng 4: số câu lặp của cách gom câu", "round4.png")

    draw_chart(holdout, "Kiểm tra cuối trên các câu cất riêng", "holdout.png")


if __name__ == "__main__":
    main()
