"""Các câu SELECT export fixture-v1 từ DB production (chỉ đọc).

Tập thuốc fixture = thuốc DQG ACTIVE, chưa xóa, có số đăng ký nằm trong danh sách `regs`
(các thuốc có tờ HDSD trong file CSV, xem prepare_leaflet_fields_from_csv.py). Tờ HDSD KHÔNG lấy từ
production (production gần như không có): bảng drug_leaflet_drafts/versions được sinh từ CSV
(build_leaflet_rows_for_exported_drugs.py).

Quy tắc dữ liệu:
- Không lấy dữ liệu cá nhân: cột trỏ user (createdBy, updatedBy) đặt NULL.
- Không lấy đường dẫn ảnh/kho (leafletImageUrls, sourceSnapshot).
- Mỗi câu ORDER BY khóa chính để file export ổn định giữa các lần chạy.
"""

from __future__ import annotations

import re

_REG_PATTERN = re.compile(r"^[A-Za-z0-9\-]+$")

# Bảng sinh từ CSV, nạp sau `drugs` và trước các bảng còn lại không phụ thuộc chúng.
GENERATED_TABLES = ["drug_leaflet_drafts", "drug_leaflet_versions"]

_DRUG_COLUMNS = """
  d.id, d."isDeleted", d."createdAt", NULL::uuid AS "createdBy", d."updatedAt", NULL::uuid AS "updatedBy",
  d.code, d.name, d."drugGroup", d."specialControlType", d."isPrescription", d."registrationNumber",
  d."registeredAt", d."registrationExpiresAt", d.strength, d.ingredients, d."manufacturerName",
  d."countryOfOrigin", d."packagingSpec", d.route, d.indications, d.contraindications, d.storage,
  d.effects, d."sideEffects", d.warnings, d.dosage, d.status, d."syncedAt", d.source, d.interactions,
  d."pregnancyLactation", d.overdose, d."shelfLife", d."dosageFormText",
  ARRAY[]::text[] AS "leafletImageUrls", NULL::jsonb AS "sourceSnapshot", NULL::text AS "sourceHash",
  d."oldRegistrationNumber"
"""

MIGRATION_HEAD_SQL = (
    "SELECT migration_name FROM _prisma_migrations "
    "WHERE finished_at IS NOT NULL ORDER BY finished_at DESC LIMIT 1"
)


def fixture_cte(regs: list[str]) -> str:
    """CTE chung: danh sách số đăng ký -> tập thuốc -> mapping DDInter -> tập DDInter ID."""
    bad = [r for r in regs if not _REG_PATTERN.match(r)]
    if bad or not regs:
        raise SystemExit(f"Danh sách số đăng ký rỗng hoặc có ký tự lạ: {bad[:5]}")
    values = ",".join(f"('{r}')" for r in sorted(regs))
    return f"""
WITH fixture_regs(reg) AS (VALUES {values}),
fixture_drugs AS (
  SELECT d.id, btrim(d."registrationNumber") AS reg
  FROM drugs d JOIN fixture_regs r ON r.reg = btrim(d."registrationNumber")
  WHERE d.status = 'ACTIVE' AND d."isDeleted" = false
),
fixture_mapping AS (
  SELECT m.* FROM national_drug_ddinter_mapping m
  WHERE btrim(m.registration_number) IN (SELECT reg FROM fixture_regs)
),
fixture_ddinter AS (
  SELECT DISTINCT ddinter_id AS id FROM fixture_mapping WHERE ddinter_id IS NOT NULL
)
"""


def drug_set_count_sql(regs: list[str]) -> str:
    return fixture_cte(regs) + "SELECT count(*) FROM fixture_drugs"


def export_tables(regs: list[str]) -> list[tuple[str, str]]:
    """(tên bảng, câu SELECT đầy đủ). Thứ tự = thứ tự nạp an toàn theo khóa ngoại (không gồm GENERATED_TABLES)."""
    cte = fixture_cte(regs)
    return [
        (
            "national_units",
            cte
            + """SELECT u.code, u.name, u."isActive", u."syncedAt" FROM national_units u
        WHERE u.code IN (
          SELECT p."nationalUnitCode" FROM drug_packagings p JOIN fixture_drugs f ON f.id = p."drugId"
        ) ORDER BY u.code""",
        ),
        ("drugs", cte + f"SELECT {_DRUG_COLUMNS} FROM drugs d JOIN fixture_drugs f ON f.id = d.id ORDER BY d.id"),
        (
            "drug_packagings",
            cte
            + """SELECT p."drugId", p.position, p."nationalUnitCode", p.gtin
        FROM drug_packagings p JOIN fixture_drugs f ON f.id = p."drugId"
        ORDER BY p."drugId", p.position""",
        ),
        ("national_drug_ddinter_mapping", cte + "SELECT * FROM fixture_mapping ORDER BY registration_number, ingredient_order"),
        (
            "ddinter_drugs",
            cte
            + 'SELECT x."DDInterID", x."Drug" FROM ddinter_drugs x '
            + 'WHERE x."DDInterID" IN (SELECT id FROM fixture_ddinter) ORDER BY x."DDInterID"',
        ),
        (
            "ddinter_interactions_final",
            cte
            + 'SELECT i.* FROM ddinter_interactions_final i '
            + 'WHERE i."DDInterID_A" IN (SELECT id FROM fixture_ddinter) '
            + 'AND i."DDInterID_B" IN (SELECT id FROM fixture_ddinter) ORDER BY i."InteractionID"',
        ),
        (
            "drug_disease_interactions",
            cte
            + "SELECT x.* FROM drug_disease_interactions x "
            + "WHERE x.drug_id IN (SELECT id FROM fixture_ddinter) ORDER BY x.id",
        ),
        (
            "drug_food_interactions",
            cte
            + "SELECT x.* FROM drug_food_interactions x "
            + "WHERE x.drug_id IN (SELECT id FROM fixture_ddinter) ORDER BY x.id",
        ),
    ]


# Thứ tự nạp đầy đủ (production + sinh từ CSV), dùng cho loader và đếm dòng.
LOAD_ORDER = [
    "national_units",
    "drugs",
    "drug_packagings",
    *GENERATED_TABLES,
    "national_drug_ddinter_mapping",
    "ddinter_drugs",
    "ddinter_interactions_final",
    "drug_disease_interactions",
    "drug_food_interactions",
]
