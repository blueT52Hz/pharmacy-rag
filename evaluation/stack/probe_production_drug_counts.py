"""Đếm thuốc trên production theo nhiều tiêu chí "có nội dung tờ HDSD" (chỉ SELECT, chỉ đọc).

Dùng để chọn tiêu chí cho tập thuốc fixture trước khi export. In bảng: nhóm, khóa, số lượng.
"""

from __future__ import annotations

import subprocess

from evaluation.stack.export_fixture_from_production import (
    _READ_ONLY_PREAMBLE,
    _check_env,
    _psql_command,
)

_NOT_BLANK = "coalesce(btrim({c}), '') <> ''"
_ACTIVE = 'd.status = \'ACTIVE\' AND d."isDeleted" = false'
_CLINICAL = ["indications", "dosage", "contraindications", "warnings", "effects", '"sideEffects"']
_HDSD_EXTRA = ["interactions", '"pregnancyLactation"', "overdose", '"shelfLife"', '"dosageFormText"']


def _any_filled(columns: list[str]) -> str:
    return " OR ".join(_NOT_BLANK.format(c=f"d.{c}") for c in columns)


PROBE_SQL = f"""
SELECT 'drugs theo source/status/isDeleted' AS grp, source::text || '/' || status::text || '/' || "isDeleted"::text AS k, count(*) AS n
FROM drugs GROUP BY 2
UNION ALL SELECT 'active: có indications', '', count(*) FROM drugs d WHERE {_ACTIVE} AND {_NOT_BLANK.format(c='d.indications')}
UNION ALL SELECT 'active: có dosage', '', count(*) FROM drugs d WHERE {_ACTIVE} AND {_NOT_BLANK.format(c='d.dosage')}
UNION ALL SELECT 'active: có indications VÀ dosage', '', count(*) FROM drugs d
  WHERE {_ACTIVE} AND {_NOT_BLANK.format(c='d.indications')} AND {_NOT_BLANK.format(c='d.dosage')}
UNION ALL SELECT 'active: có ít nhất 1 cột lâm sàng', '', count(*) FROM drugs d WHERE {_ACTIVE} AND ({_any_filled(_CLINICAL)})
UNION ALL SELECT 'active: có ít nhất 1 cột HDSD bổ sung', '', count(*) FROM drugs d WHERE {_ACTIVE} AND ({_any_filled(_HDSD_EXTRA)})
UNION ALL SELECT 'active: có ảnh HDSD', '', count(*) FROM drugs d WHERE {_ACTIVE} AND cardinality(d."leafletImageUrls") > 0
UNION ALL SELECT 'active: đã có sản phẩm', '', count(DISTINCT d.id) FROM drugs d JOIN products p ON p."drugId" = d.id
  WHERE {_ACTIVE} AND p."isDeleted" = false
UNION ALL SELECT 'leaflet_versions: tổng', '', count(*) FROM drug_leaflet_versions
UNION ALL SELECT 'leaflet_versions: drugId khác null', '', count(*) FROM drug_leaflet_versions WHERE "drugId" IS NOT NULL
UNION ALL SELECT 'leaflet_versions: finalFields khác null', '', count(*) FROM drug_leaflet_versions WHERE "finalFields" IS NOT NULL
UNION ALL SELECT 'leaflet_drafts theo status', status::text, count(*) FROM drug_leaflet_drafts GROUP BY 2
UNION ALL SELECT 'ddinter: mapping dòng', '', count(*) FROM national_drug_ddinter_mapping
UNION ALL SELECT 'ddinter: tương tác', '', count(*) FROM ddinter_interactions_final
ORDER BY 1, 2
"""


def probe_production(env: dict[str, str]) -> None:
    _check_env(env)
    copy_sql = (
        _READ_ONLY_PREAMBLE
        + f"COPY ({PROBE_SQL.strip()}) TO STDOUT WITH (FORMAT csv, HEADER true);\n"
    )
    result = subprocess.run(
        _psql_command(env), input=copy_sql.encode("utf-8"), capture_output=True, check=False
    )
    if result.returncode != 0:
        raise SystemExit(f"Lỗi truy vấn production: {result.stderr.decode('utf-8', 'replace')}")
    print(result.stdout.decode("utf-8", "replace"))
