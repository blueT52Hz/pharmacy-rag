-- Lớp dữ liệu viết tay của fixture-v1 (PHA-80): chi nhánh, danh mục, đơn vị, sản phẩm, tồn kho, tài khoản eval.
-- Chạy sau khi nạp thuốc (drugs) và sau `seed:permissions` (cần bảng roles).
--
-- Biến psql do loader truyền vào bằng -v (file này không chứa giá trị bí mật):
--   eval_username       tên đăng nhập tài khoản eval (EVAL_USERNAME trong .env)
--   eval_password_hash  hash bcrypt của EVAL_PASSWORD, tính trong container backend
--
-- UUID cố định, tiền tố e0a10000-0000-4000-8000- cộng 12 chữ số (chữ số thập phân ghép lại):
--   chi nhánh 000000000001-2; user 000000000101; auth 000000000102
--   danh mục 0000000002NN; đơn vị 0000000003NN; sản phẩm 1000 + số thứ tự (vd sản phẩm 1 = 000000001001)
--   lô tồn kho 20000 + 1000 x số chi nhánh + số sản phẩm (vd chi nhánh 1, sản phẩm 1 = 000000021001)
--   sổ kho 30000 + 1000 x số chi nhánh + số sản phẩm (vd chi nhánh 1, sản phẩm 1 = 000000031001)
-- Hạn dùng cố định (2030-12-31), không có ca "sắp hết hạn" vì ca đó phụ thuộc ngày chạy.
-- Không tạo product_units: ba tool của trợ lý (tim_san_pham, xem_ton_kho, kiem_tra_tuong_tac) không đọc bảng này.

BEGIN;

-- ---------------------------------------------------------------- chi nhánh
INSERT INTO branches (id, code, name, phone, address, status, "createdAt") VALUES
  ('e0a10000-0000-4000-8000-000000000001', 'EVAL01', 'Chi nhánh Eval 1', '0900000001', 'Địa chỉ Eval 1', 'ACTIVE', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000002', 'EVAL02', 'Chi nhánh Eval 2', '0900000002', 'Địa chỉ Eval 2', 'ACTIVE', '2026-01-01 00:00:00+00');

-- ---------------------------------------------------------------- tài khoản eval (PHARMACY_MANAGER, chi nhánh EVAL01)
INSERT INTO users (id, "fullName", "roleId", "branchId", status, "createdAt") VALUES
  ('e0a10000-0000-4000-8000-000000000101', 'Tài khoản Eval (quản lý nhà thuốc)',
   (SELECT id FROM roles WHERE code = 'PHARMACY_MANAGER'),
   'e0a10000-0000-4000-8000-000000000001', 'ACTIVE', '2026-01-01 00:00:00+00');

INSERT INTO auths (id, username, password, "userId", "createdAt") VALUES
  ('e0a10000-0000-4000-8000-000000000102', :'eval_username', :'eval_password_hash',
   'e0a10000-0000-4000-8000-000000000101', '2026-01-01 00:00:00+00');

-- ---------------------------------------------------------------- danh mục sản phẩm (chia theo nhóm điều trị)
INSERT INTO categories (id, code, name, status, "createdAt") VALUES
  ('e0a10000-0000-4000-8000-000000000201', 'EV-GIAMDAU', 'Giảm đau - hạ sốt - kháng viêm', 'ACTIVE', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000202', 'EV-DIUNG',   'Dị ứng - hô hấp',               'ACTIVE', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000203', 'EV-TIEUHOA', 'Tiêu hóa',                      'ACTIVE', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000204', 'EV-VITAMIN', 'Vitamin',                       'ACTIVE', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000205', 'EV-TIMMACH', 'Tim mạch - đái tháo đường',     'ACTIVE', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000206', 'EV-KHANGSINH', 'Kháng sinh',                  'ACTIVE', '2026-01-01 00:00:00+00');

-- ---------------------------------------------------------------- đơn vị tính (ghép mã đơn vị CSDL Dược)
INSERT INTO units (id, code, name, "nationalUnitCode", "createdAt") VALUES
  ('e0a10000-0000-4000-8000-000000000301', 'EV-GOI',  'Gói', 'U14', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000302', 'EV-LO',   'Lọ',  'U21', '2026-01-01 00:00:00+00'),
  ('e0a10000-0000-4000-8000-000000000303', 'EV-VIEN', 'Viên', 'U31', '2026-01-01 00:00:00+00');

-- ---------------------------------------------------------------- sản phẩm (21)
-- Tên, cờ kê đơn và cờ kiểm soát lấy từ bảng drugs. Cột: số thứ tự, drugId, số danh mục, số đơn vị.
-- Ca phủ: 01-08 thuốc thông thường (tồn EVAL01, 04-08 có cặp tương tác); 09-10 hết hàng ở EVAL01;
--         11-12 chỉ có ở EVAL02; 13-15 cùng hoạt chất glipizid 5mg khác nhà sản xuất; 16-19 tương tác Major;
--         20 thuốc kiểm soát đặc biệt loại 5; 21 kháng sinh kê đơn.
INSERT INTO products (id, code, name, "categoryId", "baseUnitId", "requiresPrescription", "isControlled",
                      "drugId", type, "trackBatches", status, "createdAt")
SELECT ('e0a10000-0000-4000-8000-' || lpad((1000 + v.no)::text, 12, '0'))::uuid,
       'EVP-' || lpad(v.no::text, 3, '0'),
       d.name,
       ('e0a10000-0000-4000-8000-' || lpad((200 + v.cat)::text, 12, '0'))::uuid,
       ('e0a10000-0000-4000-8000-' || lpad((300 + v.unit)::text, 12, '0'))::uuid,
       d."isPrescription",
       d."specialControlType" > 0,
       d.id, 'DRUG', true, 'ACTIVE', '2026-01-01 00:00:00+00'
FROM (VALUES
  ( 1, 'dc2e6629-09c0-4b17-aaf3-1335f7a25f2d'::uuid, 1, 1),  -- Hapacol 250 Granule (paracetamol)
  ( 2, 'b3e10eca-2efe-401b-b741-37e559e40e08'::uuid, 2, 3),  -- Lorytec 10 (loratadine)
  ( 3, '32191292-b380-4e69-b4db-bfd382fc4193'::uuid, 2, 1),  -- Acetylcysteine 200mg
  ( 4, 'dc43c355-8503-47c6-92c5-8c7fa42028fa'::uuid, 4, 3),  -- Hasan-C 500 (vitamin C)
  ( 5, 'ae288f0c-47b3-412b-908d-a87fe57d036b'::uuid, 2, 3),  -- Clorpheniramin 4mg (Moderate với Vidirex)
  ( 6, '88fea8c0-5bb4-4e62-9ef5-0df79bbe0414'::uuid, 3, 3),  -- Vidirex (loperamide)
  ( 7, '33c834c7-00a2-4d7d-9c6a-916fab1c9cb3'::uuid, 3, 3),  -- Omeprazol 20mg (Major với Plahasan)
  ( 8, 'f87f855b-d865-4c7f-8b95-15d2a2a1ee53'::uuid, 1, 2),  -- Sotstop (ibuprofen; Major với Aspilets, Rivahasan)
  ( 9, '503a4d1a-7277-49b1-bab4-477e8713abc7'::uuid, 2, 3),  -- Fexet Tablets 120mg: hết ở EVAL01, còn ở EVAL02
  (10, '6aec4b49-e3da-45c4-a12b-eeb4f683509e'::uuid, 3, 3),  -- Mebeverine 100 mg: hết ở EVAL01, không có ở EVAL02
  (11, '6b35e4db-a445-45d6-b547-964a2f2f5c77'::uuid, 2, 3),  -- Bromabi Tab: chỉ EVAL02
  (12, '32fbe8ae-ca10-46d7-b024-8627f4dd959f'::uuid, 2, 2),  -- Benita Xylo: chỉ EVAL02 (Moderate với Salbutamol)
  (13, '369e2ef9-604d-4335-be8b-9c8aba50cd88'::uuid, 5, 3),  -- Glipizid 5 mg (Trung ương 2)
  (14, 'afdb9207-67d6-445d-8455-5a7ea50e56b9'::uuid, 5, 3),  -- Hacutrol 5 (glipizid 5mg)
  (15, 'd9442994-7ffe-4452-b227-cbeb8e057e66'::uuid, 5, 3),  -- Hapizide 5 (glipizid 5mg)
  (16, 'c3560a3e-1526-4dd9-a0c3-f288e09921d8'::uuid, 5, 3),  -- Plahasan (clopidogrel)
  (17, 'd3c9a87f-f42a-4c35-a1a8-6e137ec2e3c9'::uuid, 5, 3),  -- Aspilets EC (aspirin)
  (18, '3296217e-a317-4bdc-8f43-ad28b7ad5935'::uuid, 6, 3),  -- Levorisan 500 (Major với glipizid)
  (19, '54cbbaf1-43e4-4e3b-bf23-b3e1055f0e45'::uuid, 5, 3),  -- RIVAHASAN 10 (rivaroxaban)
  (20, 'e5ddb03e-1759-4551-85d0-a2231ad70607'::uuid, 2, 3),  -- Salbutamol 2mg (kiểm soát đặc biệt loại 5)
  (21, '8fa6decb-8509-476b-8e62-05f582123514'::uuid, 6, 3)   -- Rilipam (moxifloxacin, kê đơn)
) AS v(no, drug_id, cat, unit)
JOIN drugs d ON d.id = v.drug_id;

-- ---------------------------------------------------------------- tồn kho
-- Mỗi (chi nhánh, sản phẩm) một lô. Số lượng 0 = có sản phẩm nhưng hết hàng, không có bút toán sổ kho.
CREATE TEMP TABLE eval_stock (product_no int, branch_no int, qty int);
INSERT INTO eval_stock VALUES
  ( 1, 1, 120), ( 1, 2, 200),  -- Hapacol: hai chi nhánh số lượng khác nhau (kiểm phạm vi chi nhánh)
  ( 2, 1,  50),
  ( 3, 1, 500),
  ( 4, 1, 300),
  ( 5, 1, 200),
  ( 6, 1,  80),
  ( 7, 1, 150),
  ( 8, 1,  60),
  ( 9, 1,   0), ( 9, 2,  90),  -- Fexet: hết ở EVAL01, còn ở EVAL02
  (10, 1,   0),                -- Mebeverine: hết ở EVAL01
  (11, 2,  70),                -- Bromabi: chỉ EVAL02
  (12, 2,  40),                -- Benita Xylo: chỉ EVAL02
  (13, 1, 100),
  (14, 1,  80),
  (15, 1,  60),
  (16, 1,  90),
  (17, 1, 110), (17, 2,  35),
  (18, 1,  70),
  (19, 1,  45),
  (20, 1,  55),
  (21, 1,  30);

INSERT INTO stock_batches (id, "branchId", "productId", "batchNumber", "manufacturingDate", "expiryDate",
                           "quantityOnHand", "importPrice", status, "createdAt")
SELECT ('e0a10000-0000-4000-8000-' || lpad((20000 + s.branch_no * 1000 + s.product_no)::text, 12, '0'))::uuid,
       ('e0a10000-0000-4000-8000-' || lpad(s.branch_no::text, 12, '0'))::uuid,
       ('e0a10000-0000-4000-8000-' || lpad((1000 + s.product_no)::text, 12, '0'))::uuid,
       'EV-' || lpad(s.product_no::text, 3, '0') || '-B1',
       DATE '2026-01-01', DATE '2030-12-31',
       s.qty, 500 + s.product_no * 100, 'AVAILABLE', '2026-01-02 00:00:00+00'
FROM eval_stock s;

-- Bút toán nhập đầu kỳ cho các lô có hàng (refType OPENING_STOCK, refId = id sản phẩm).
INSERT INTO stock_movements (id, "branchId", "productId", "batchId", type, quantity, "balanceAfter", "unitCost",
                             "refType", "refId", note, "createdAt")
SELECT ('e0a10000-0000-4000-8000-' || lpad((30000 + s.branch_no * 1000 + s.product_no)::text, 12, '0'))::uuid,
       ('e0a10000-0000-4000-8000-' || lpad(s.branch_no::text, 12, '0'))::uuid,
       ('e0a10000-0000-4000-8000-' || lpad((1000 + s.product_no)::text, 12, '0'))::uuid,
       ('e0a10000-0000-4000-8000-' || lpad((20000 + s.branch_no * 1000 + s.product_no)::text, 12, '0'))::uuid,
       'IMPORT', s.qty, s.qty, 500 + s.product_no * 100,
       'OPENING_STOCK',
       ('e0a10000-0000-4000-8000-' || lpad((1000 + s.product_no)::text, 12, '0'))::uuid,
       'Tồn đầu fixture-v1', '2026-01-02 00:00:00+00'
FROM eval_stock s
WHERE s.qty > 0;

DROP TABLE eval_stock;

COMMIT;
