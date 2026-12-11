"""Bước 2: tìm tiêu đề mục trong tờ HDSD và chia tờ thành các mục.

Chạy từ thư mục pharmacy-rag để xem quy tắc nhận đúng bao nhiêu:
    .venv\\Scripts\\python.exe -m experiments.chunking.leaflet_section_splitter
"""
import random
import re
import unicodedata
from collections import Counter

from experiments.chunking.prepare_sample_docs import get_body, load_sample

# Dòng bắt đầu bằng số: "4. Liều dùng" hoặc "4) Liều dùng".
NUMBERED_LINE = re.compile(r"^\d{1,2}\s*[.)]\s*(.*)$")

# Tiêu đề CÓ SỐ được chấp nhận khi phần chữ bắt đầu bằng một trong các cụm này.
HEADING_STARTS = (
    "thành phần", "dạng bào chế", "chỉ định", "chống chỉ định", "liều", "cách dùng",
    "cảnh báo", "thận trọng", "sử dụng thuốc cho phụ nữ", "phụ nữ có thai", "ảnh hưởng",
    "tác động", "tương tác", "tương kỵ", "tác dụng", "quá liều", "đặc tính", "dược lực",
    "dược động", "tính chất", "quy cách", "bảo quản", "điều kiện bảo quản", "hạn dùng",
    "tiêu chuẩn", "tên", "cơ sở", "thông tin",
)

# Tiêu đề KHÔNG SỐ viết chữ thường phải khớp nguyên cả cụm, để không nhận nhầm câu văn.
EXACT_HEADINGS = {
    "chỉ định", "chống chỉ định", "liều dùng", "cách dùng", "liều dùng và cách dùng",
    "cách dùng và liều dùng", "liều dùng, cách dùng", "cách dùng, liều dùng",
    "liều lượng và cách dùng", "thận trọng", "cảnh báo và thận trọng", "tương tác",
    "tương tác thuốc", "tương tác của thuốc", "tương tác, tương kỵ của thuốc",
    "tác dụng không mong muốn", "tác dụng phụ", "quá liều", "quá liều và cách xử trí",
    "bảo quản", "hạn dùng", "thành phần", "dạng bào chế", "quy cách đóng gói",
    "dược lực học", "dược động học",
}

MAX_TITLE_LENGTH = 80
# Tờ có từ chừng này tiêu đề cùng một kiểu (đánh số, hoặc in hoa) thì chỉ chia theo kiểu đó.
MIN_HEADINGS_OF_ONE_STYLE = 3


def clean_line(line):
    """Chuẩn hoá dấu tiếng Việt và bỏ ký tự rác ở hai đầu dòng."""
    line = unicodedata.normalize("NFC", line)
    return line.strip(" |'*\t")


def get_title_part(text):
    """Phần trước dấu hai chấm: "Chỉ định: giảm đau" lấy "Chỉ định"."""
    return text.split(":")[0].strip()


def normalize_title(title):
    """Đưa về một dạng để so sánh: chữ thường, gạch nối thành dấu phẩy."""
    title = title.lower()
    title = title.replace("–", ",")  # gạch ngang dài hay gặp trong PDF
    title = title.replace("-", ",")
    title = title.replace(" ,", ",")
    title = title.replace(",", ", ")
    words = title.split()
    return " ".join(words)


def is_numbered_heading(line):
    match = NUMBERED_LINE.match(line)
    if match is None:
        return False

    title = get_title_part(match.group(1))
    if len(title) > MAX_TITLE_LENGTH:
        return False
    return normalize_title(title).startswith(HEADING_STARTS)


def is_uppercase_heading(line):
    """Tiêu đề không đánh số viết in hoa, ví dụ "CHỐNG CHỈ ĐỊNH"."""
    title = get_title_part(line)
    if len(title) > MAX_TITLE_LENGTH or not title.isupper():
        return False
    return normalize_title(title).startswith(HEADING_STARTS)


def is_plain_heading(line):
    """Tiêu đề không đánh số: viết in hoa, hoặc khớp nguyên một tên mục."""
    if is_uppercase_heading(line):
        return True
    return normalize_title(get_title_part(line)) in EXACT_HEADINGS


def count_headings(lines, is_heading):
    count = 0
    for line in lines:
        if is_heading(clean_line(line)):
            count += 1
    return count


def choose_heading_rule(lines):
    """Tờ đã có kiểu tiêu đề rõ ràng thì các dòng kiểu khác chỉ là mục con, không cần chia."""
    if count_headings(lines, is_numbered_heading) >= MIN_HEADINGS_OF_ONE_STYLE:
        return is_numbered_heading
    if count_headings(lines, is_uppercase_heading) >= MIN_HEADINGS_OF_ONE_STYLE:
        return is_uppercase_heading
    return is_plain_heading


def has_only_heading(lines):
    """True khi mục mới có dòng tiêu đề (và dòng trống), chưa có nội dung."""
    filled_lines = []
    for line in lines:
        if line.strip():
            filled_lines.append(line)

    if len(filled_lines) != 1:
        return False

    # "Dạng bào chế: viên nén" đã có nội dung ngay sau dấu hai chấm.
    heading_line = filled_lines[0]
    _, _, text_after_colon = heading_line.partition(":")
    return text_after_colon.strip() == ""


def split_sections(body):
    """Trả về danh sách (tên mục, nội dung). Nội dung gồm cả dòng tiêu đề.

    Phần đứng trước tiêu đề đầu tiên có tên mục là chuỗi rỗng.
    """
    lines = body.split("\n")
    is_heading = choose_heading_rule(lines)

    sections = []
    current_title = ""
    current_lines = []
    for line in lines:
        cleaned = clean_line(line)
        if is_heading(cleaned):
            # Mục đang gom chỉ có mỗi tiêu đề thì giữ lại, để nó đi chung với mục mới.
            only_heading = current_title != "" and has_only_heading(current_lines)
            if not only_heading:
                add_section(sections, current_title, current_lines)
                current_lines = []
            current_title = get_title_part(cleaned)
        current_lines.append(line)

    add_section(sections, current_title, current_lines)
    return sections


def add_section(sections, title, lines):
    text = "\n".join(lines).strip()
    if text:
        sections.append((title, text))


def main():
    documents = load_sample()

    good_count = 0
    title_counter = Counter()
    for document in documents:
        sections = split_sections(get_body(document))
        titles = [title for title, text in sections if title]
        if len(titles) >= 3:
            good_count += 1
        for title in titles:
            title_counter[normalize_title(title)] += 1

    print(f"Tờ nhận được từ 3 mục trở lên: {good_count}/{len(documents)}")

    print("\n20 tiêu đề hay gặp nhất:")
    for title, count in title_counter.most_common(20):
        print(f"  {count:4d}  {title}")

    print("\nTiêu đề của 3 tờ ngẫu nhiên (đối chiếu bằng mắt):")
    for document in random.Random(1).sample(documents, 3):
        print("\n" + document["text"].split("\n")[0])
        for title, text in split_sections(get_body(document)):
            print(f"  - {title or '(phần mở đầu)'}  [{len(text)} ký tự]")


if __name__ == "__main__":
    main()
