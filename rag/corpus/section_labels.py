"""Nhãn mục và nhãn mức độ; cùng khoá và cùng chữ với backend (corpus-section-catalog.ts)."""

SECTION_LABELS: dict[str, str] = {
    "tong_quan": "Tổng quan",
    "chi_dinh": "Chỉ định",
    "lieu_dung": "Liều dùng, cách dùng",
    "chong_chi_dinh": "Chống chỉ định",
    "canh_bao": "Cảnh báo, thận trọng",
    "tac_dung": "Tác dụng",
    "tac_dung_phu": "Tác dụng không mong muốn",
    "tuong_tac": "Tương tác (theo tờ HDSD)",
    "thai_ky_cho_con_bu": "Phụ nữ có thai, cho con bú",
    "qua_lieu": "Quá liều",
    "bao_quan": "Bảo quản",
    "han_dung": "Hạn dùng",
    "hdsd_goc": "HDSD gốc",
    "tuong_tac_thuoc": "Tương tác thuốc",
    "tuong_tac_chua_ro": "Tương tác thuốc chưa rõ mức độ",
    "tuong_tac_benh": "Tương tác với bệnh",
    "tuong_tac_thuc_an": "Tương tác với thức ăn",
}

LEVEL_LABELS: dict[str, str] = {
    "Major": "Nghiêm trọng (Major)",
    "Moderate": "Trung bình (Moderate)",
    "Minor": "Nhẹ (Minor)",
    "Unknown": "Chưa rõ mức độ",
}


def section_label(section: str) -> str:
    return SECTION_LABELS.get(section, section)
