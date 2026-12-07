# -*- coding: utf-8 -*-
import datetime as dt
import re
import pandas as pd
import streamlit as st
from modules.utils_master import (
    parse_num, validate_id_and_rules, render_data_source_ui, free_memory,
    render_semantic_mapping, extract_mapped_records, render_export_excel_button
)

try:
    from modules.warehouse_master import clean_address, geocode_address
except Exception:
    clean_address = lambda addr: str(addr or "").strip()
    geocode_address = lambda addr: {"ok": False, "lat": None, "lng": None, "status": "— Chưa quét"}

# Bộ trường khi CÓ liên kết Product Master (Công ty sản xuất / SKU)
ORDER_FIELDS_WITH_PROD = {
    "ORDER_ID":      ["mã vận đơn", "mã đơn", "order id", "order code", "mã đơn hàng", "id_order", "order_id"],
    "ORDER_DATE":    ["thời gian tạo đơn", "ngày tạo đơn", "ngày đặt", "order date", "order_date"],
    "DELIVERY_DATE": ["ngày giao", "delivery date", "delivery_date", "ngày cần giao", "ship date"],
    "INBOUND_TIME":  ["thời gian nhập kho", "giờ nhập kho", "nhập kho", "inbound time"],
    "SHIFT":         ["ca", "shift", "kíp", "buổi", "ca giao", "ca làm việc"],
    "DELIVERY_NOTE": ["ghi chú giao hàng", "ghi chú", "note", "delivery note"],
    "CUSTOMER_ID":   ["sđt người nhận", "sđt", "số điện thoại", "mã khách", "customer id", "customer_id", "mã kh"],
    "CUSTOMER_NAME": ["tên người nhận", "người nhận", "tên khách", "customer name", "customer_name", "tên kh"],
    "TYPE":          ["loại đơn", "order type", "type", "loại khách", "channel", "kênh bán", "b2b/b2c"],
    "LOCATION":      ["địa chỉ", "location", "address", "địa chỉ giao", "điểm giao"],
    "PRODUCT_ID":    ["mã sản phẩm", "product id", "sku", "mã sp", "product_id", "loại hàng"],
    "QUANTITY":      ["số lượng", "qty", "quantity", "units", "sl"]
}

# Bộ trường khi KHÔNG dùng Product Master (Bưu cục / 3PL / Chuyển phát nhanh)
ORDER_FIELDS_DIRECT = {
    "ORDER_ID":        ["mã vận đơn", "mã đơn", "order id", "order code", "mã đơn hàng", "id_order", "order_id"],
    "ORDER_DATE":      ["thời gian tạo đơn", "ngày tạo đơn", "ngày đặt", "order date", "order_date"],
    "DELIVERY_DATE":   ["ngày giao", "delivery date", "delivery_date", "ngày cần giao", "ship date"],
    "INBOUND_TIME":    ["thời gian nhập kho", "giờ nhập kho", "nhập kho", "inbound time"],
    "SHIFT":           ["ca", "shift", "kíp", "buổi", "ca giao", "ca làm việc"],
    "DELIVERY_NOTE":   ["ghi chú giao hàng", "ghi chú", "note", "delivery note"],
    "SERVICE_TYPE":    ["dịch vụ", "gói dịch vụ", "service", "loại dịch vụ"],
    "CUSTOMER_ID":     ["sđt người nhận", "sđt", "số điện thoại", "mã khách", "customer id", "customer_id", "mã kh"],
    "CUSTOMER_NAME":   ["tên người nhận", "người nhận", "tên khách", "customer name", "customer_name", "tên kh"],
    "TYPE":            ["loại đơn", "order type", "type", "loại khách", "channel", "kênh bán", "b2b/b2c"],
    "LOCATION":        ["địa chỉ", "location", "address", "địa chỉ giao", "điểm giao"],
    "PRODUCT_ID":      ["loại hàng", "mã sản phẩm", "tên hàng", "product id", "sku", "mã sp", "hàng hóa"],
    "QUANTITY":        ["số lượng", "số kiện", "qty", "quantity", "units", "sl", "kiện"],
    "TOTAL_WEIGHT_KG": ["khối lượng (kg)", "khối lượng", "tổng trọng lượng", "trọng lượng", "weight", "total_weight_kg", "weight_kg", "kg"],
    "TOTAL_VOLUME_M3": ["tổng thể tích", "thể tích", "volume", "total_volume_m3", "volume_m3", "m3", "cbm"]
}

SHIFT_OPTIONS = ["Ca Sáng", "Ca Chiều", "Ca Đêm"]

# Bảng ước tính khối lượng mặc định theo loại hàng khi bưu cục nhập thiếu cân nặng
CATEGORY_DEFAULT_KG = {
    "mỹ phẩm": 0.3,
    "thời trang": 0.5,
    "sách": 0.8,
    "vpp": 0.8,
    "thực phẩm": 0.8,
    "mẹ & bé": 1.0,
    "gia dụng": 1.5,
    "điện tử": 1.2,
}

def _parse_date(dstr) -> str:
    today_str = dt.date.today().strftime("%Y-%m-%d")
    if pd.isna(dstr) or not str(dstr).strip():
        return today_str
    parsed = pd.to_datetime(str(dstr).strip(), dayfirst=True, errors="coerce")
    return parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else today_str

def _parse_inbound_hhmm(val) -> str:
    if pd.isna(val) or not str(val).strip():
        return ""
    parsed = pd.to_datetime(str(val).strip(), dayfirst=True, errors="coerce")
    if pd.notna(parsed):
        return parsed.strftime("%H:%M")
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        if len(parts) >= 2 and parts[0][-2:].isdigit() and parts[1][:2].isdigit():
            return f"{parts[0][-2:]}:{parts[1][:2]}"
    return ""

def _infer_shift(shift_raw: str, note_raw: str, inbound_hhmm: str) -> str:
    s = str(shift_raw or "").lower()
    note = str(note_raw or "").lower()

    if "chiều" in s or "pm" in s:
        return "Ca Chiều"
    if "đêm" in s or "tối" in s:
        return "Ca Đêm"
    if "sáng" in s or "am" in s:
        return "Ca Sáng"

    if any(k in note for k in ["sau 18h", "sau 17h", "buổi tối", "tối", "đêm"]):
        return "Ca Đêm"
    if any(k in note for k in ["buổi chiều", "chiều"]):
        return "Ca Chiều"
    if any(k in note for k in ["buổi sáng", "sáng", "hành chính"]):
        return "Ca Sáng"

    if inbound_hhmm and ":" in inbound_hhmm:
        try:
            hh = int(inbound_hhmm.split(":")[0])
            if hh >= 17:
                return "Ca Đêm"
            if hh >= 12:
                return "Ca Chiều"
        except Exception:
            pass
    return "Ca Sáng"

def _deep_clean_address(addr: str) -> str:
    """Làm sạch sâu lần 2 cho địa chỉ khó geocode: bỏ mô tả trong ngoặc, bỏ ngõ/ngách, chuẩn hóa hành chính."""
    s = str(addr or "").strip()
    if not s:
        return ""
    # 1. Xóa phần ghi chú trong ngoặc đơn (vd: "(đối diện chợ)", "(gần cổng làng)")
    s = re.sub(r"\([^)]*\)", " ", s)
    # 2. Xóa các cụm số nhà, ngõ, ngách, hẻm sâu ở đầu địa chỉ để giữ lại tên Đường / Phố / Phường / Quận
    s = re.sub(
        r"^(số\s*\d+[a-zA-Z0-9/-]*\s*,?\s*)?(ngách\s*\d+[a-zA-Z0-9/-]*\s*,?\s*)?(ngõ\s*\d+[a-zA-Z0-9/-]*\s*,?\s*)?(hẻm\s*\d+[a-zA-Z0-9/-]*\s*,?\s*)?",
        "",
        s,
        flags=re.IGNORECASE
    )
    # 3. Chuẩn hóa từ viết tắt hành chính
    s = re.sub(r"\bP\.\s*", "Phường ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bQ\.\s*", "Quận ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTP\.\s*", "Thành phố ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTX\.\s*", "Thị xã ", s, flags=re.IGNORECASE)
    # 4. Gom khoảng trắng thừa
    s = re.sub(r"\s+", " ", s).strip(" ,.-")
    return s

def _estimate_missing_weight(prod_category: str) -> float:
    """Ước tính trọng lượng tối thiểu theo loại hàng nếu file bưu cục để trống cột cân nặng."""
    cat_low = str(prod_category or "").lower()
    for kw, default_kg in CATEGORY_DEFAULT_KG.items():
        if kw in cat_low:
            return default_kg
    return 0.5  # Mặc định 0.5 kg cho kiện bưu chính thông thường

def _is_row_clean(row: pd.Series, do_geocode: bool) -> tuple[bool, str]:
    """Kiểm tra 1 dòng đơn hàng đã hoàn toàn sạch (cả nghiệp vụ lẫn tọa độ) hay chưa."""
    reasons = []
    check_str = str(row.get("KIỂM_TRA", ""))
    if check_str and not check_str.startswith("✅"):
        reasons.append(check_str)

    if do_geocode:
        lat = pd.to_numeric(row.get("LAT"), errors="coerce")
        lng = pd.to_numeric(row.get("LNG"), errors="coerce")
        if pd.isna(lat) or pd.isna(lng) or not (8.0 <= lat <= 24.5 and 102.0 <= lng <= 110.0):
            geo_st = str(row.get("TRẠNG_THÁI_GEOCODE") or "Lỗi tọa độ")
            reasons.append(f"Tọa độ lỗi ({geo_st})")

    return (len(reasons) == 0), " | ".join(reasons)

def _process_record(rec: dict, product_lookup: dict, use_product_master: bool, density_kg_per_m3: float) -> dict:
    inbound_hhmm = _parse_inbound_hhmm(rec.get("INBOUND_TIME"))
    note_str = str(rec.get("DELIVERY_NOTE") or "").strip()
    shift = _infer_shift(rec.get("SHIFT"), note_str, inbound_hhmm)

    cust_name = str(rec.get("CUSTOMER_NAME") or "").strip() or "Khách lẻ"
    type_raw = str(rec.get("TYPE") or "").upper()
    cust_type = "B2B" if ("B2B" in type_raw or "CÔNG TY" in cust_name.upper()) else "B2C"

    prod_id = str(rec.get("PRODUCT_ID") or "").strip()
    qty = max(1, int(parse_num(rec.get("QUANTITY")) or 1))
    service_str = str(rec.get("SERVICE_TYPE") or "Tiêu chuẩn").strip()

    if use_product_master:
        prod_info = product_lookup.get(prod_id, {"volume_m3": 0.0, "weight_kg": 0.0})
        total_vol = round(prod_info["volume_m3"] * qty, 4)
        total_wt = round(prod_info["weight_kg"] * qty, 3)
    else:
        if not prod_id:
            prod_id = "HÀNG_BƯU_CỤC"
        total_wt = round(parse_num(rec.get("TOTAL_WEIGHT_KG")), 3)
        raw_vol = parse_num(rec.get("TOTAL_VOLUME_M3"))
        if raw_vol > 0:
            total_vol = round(raw_vol, 4)
        elif total_wt > 0 and density_kg_per_m3 > 0:
            total_vol = round(total_wt / density_kg_per_m3, 4)
        else:
            total_vol = 0.0

    return {
        "ORDER_ID":        str(rec.get("ORDER_ID") or "").strip(),
        "ORDER_DATE":      _parse_date(rec.get("ORDER_DATE")),
        "DELIVERY_DATE":   _parse_date(rec.get("DELIVERY_DATE")),
        "INBOUND_TIME":    inbound_hhmm,
        "SHIFT":           shift,
        "SERVICE_TYPE":    service_str,
        "DELIVERY_NOTE":   note_str,
        "CUSTOMER_ID":     str(rec.get("CUSTOMER_ID") or "").strip(),
        "CUSTOMER_NAME":   cust_name,
        "TYPE":            cust_type,
        "LOCATION":        str(rec.get("LOCATION") or "").strip(),
        "PRODUCT_ID":      prod_id,
        "QUANTITY":        qty,
        "TOTAL_VOLUME_M3": total_vol,
        "TOTAL_WEIGHT_KG": total_wt
    }

def _get_validator(use_product_master: bool):
    def _validate_rules(row) -> list[str]:
        errs = []
        if not str(row.get("LOCATION", "")).strip():
            errs.append("Thiếu địa chỉ LOCATION")

        if use_product_master:
            if not str(row.get("PRODUCT_ID", "")).strip():
                errs.append("Thiếu PRODUCT_ID")
            if row.get("TOTAL_VOLUME_M3", 0) <= 0:
                errs.append("VOLUME=0 (Check lại PRODUCT_ID ở Bước 3)")
            if row.get("TOTAL_WEIGHT_KG", 0) <= 0:
                errs.append("WEIGHT=0 (Check lại PRODUCT_ID ở Bước 3)")
        else:
            if row.get("TOTAL_WEIGHT_KG", 0) <= 0:
                errs.append("Trống khối lượng (kg)")
            if row.get("TOTAL_VOLUME_M3", 0) <= 0:
                errs.append("Trống thể tích (m³)")
        return errs
    return _validate_rules

def render_orders_input_section():
    st.subheader("🧾 4. Nhập Dữ Liệu Đơn Hàng (Orders Master Data)")

    use_product_master = st.session_state.get("use_product_master", True)
    product_lookup = {}
    density_kg_per_m3 = 250.0

    if use_product_master:
        if "prod_final_df" in st.session_state:
            prod_df = st.session_state["prod_final_df"]
            for raw_pid, vol, wt in zip(prod_df["ID_PRODUCT"], prod_df["VOLUME_M3"], prod_df["WEIGHT_KG"]):
                pid = str(raw_pid).strip()
                if pid:
                    product_lookup[pid] = {"volume_m3": parse_num(vol), "weight_kg": parse_num(wt)}

        if not product_lookup:
            st.warning("⚠️ *Đang bật chế độ liên kết Sản phẩm: Khuyên dùng hoàn tất Bước 3 trước để hệ thống tự nhân Thể tích & Trọng lượng.*")
    else:
        c_info, c_dens = st.columns([2.2, 1])
        c_info.info(
            "📦 **Chế độ Bưu cục / 3PL (Quét trực tiếp file đơn hàng):** Tự nhận diện `Mã vận đơn`, `Thời gian nhập kho`, `Ghi chú giao hàng`, `Khối lượng (kg)`, `SĐT người nhận`..."
        )
        density_kg_per_m3 = c_dens.number_input(
            "⚖️ Tỷ trọng quy đổi nếu thiếu cột Thể tích (kg/m³):",
            min_value=50.0, max_value=1000.0, value=250.0, step=25.0,
            key="ord_density_conv"
        )

    today = dt.date.today().strftime("%Y-%m-%d")

    if use_product_master:
        seed_df = pd.DataFrame({
            "ORDER_ID":      ["ORD_001", "ORD_002", "ORD_003"],
            "ORDER_DATE":    [today] * 3,
            "DELIVERY_DATE": [today] * 3,
            "INBOUND_TIME":  ["07:15", "07:20", "08:05"],
            "SHIFT":         ["Ca Sáng", "Ca Chiều", "Ca Sáng"],
            "CUSTOMER_ID":   ["0912345678", "0987654321", "0901122334"],
            "CUSTOMER_NAME": ["Công ty A", "Nguyễn Văn B", "Trần Văn C"],
            "TYPE":          ["B2B", "B2C", "B2C"],
            "LOCATION":      ["Số 1 Tràng Tiền, Hà Nội", "123 Cầu Giấy, Hà Nội", "Thành phố Bắc Ninh, Bắc Ninh"],
            "PRODUCT_ID":    ["SKU_01", "SKU_02", "SKU_03"],
            "QUANTITY":      [10, 5, 12]
        })
        col_cfg = {
            "SHIFT":    st.column_config.SelectboxColumn("Ca giao hàng", options=SHIFT_OPTIONS, required=True),
            "TYPE":     st.column_config.SelectboxColumn("Loại khách hàng", options=["B2B", "B2C"], required=True),
            "QUANTITY": st.column_config.NumberColumn("Số lượng (Units)", min_value=1, step=1)
        }
        field_schema = ORDER_FIELDS_WITH_PROD
        widget_suffix = "ord_with_prod"
    else:
        seed_df = pd.DataFrame({
            "ORDER_ID":        ["SN7901496591", "SN3831853966", "SN9749850215"],
            "ORDER_DATE":      [today] * 3,
            "DELIVERY_DATE":   [today] * 3,
            "INBOUND_TIME":    ["07:23", "07:23", "07:23"],
            "SHIFT":           ["Ca Sáng", "Ca Sáng", "Ca Sáng"],
            "SERVICE_TYPE":    ["Tiêu chuẩn", "Tiêu chuẩn", "Nhanh"],
            "DELIVERY_NOTE":   ["Giao giờ hành chính", "", "Giao buổi sáng"],
            "CUSTOMER_ID":     ["0597230924", "0937648459", "084337299132"],
            "CUSTOMER_NAME":   ["Phạm Bích Nhung", "Mai Diệu Nga", "Vũ Văn Đức"],
            "TYPE":            ["B2C", "B2C", "B2C"],
            "LOCATION":        [
                "Số 58 ngõ 194 Phố Kim Mã Phường Kim Mã Quận Ba Đình Hà Nội",
                "Số 52 ngõ 137 Phố Giáp Nhị Phường Thịnh Liệt Quận Hoàng Mai Hà Nội",
                "1 Đường Ngụy Như Kon Tum Phường Nhân Chính Thanh Xuân Hà Nội"
            ],
            "PRODUCT_ID":      ["Thời trang", "Mỹ phẩm", "Sách - VPP"],
            "QUANTITY":        [1, 1, 1],
            "TOTAL_WEIGHT_KG": [1.1, 0.1, 1.8],
            "TOTAL_VOLUME_M3": [0.0044, 0.0004, 0.0072]
        })
        col_cfg = {
            "SHIFT":           st.column_config.SelectboxColumn("Ca giao hàng", options=SHIFT_OPTIONS, required=True),
            "TYPE":            st.column_config.SelectboxColumn("Loại khách hàng", options=["B2B", "B2C"], required=True),
            "QUANTITY":        st.column_config.NumberColumn("Số kiện / SL", min_value=1, step=1),
            "TOTAL_WEIGHT_KG": st.column_config.NumberColumn("Khối lượng (kg)*", min_value=0.0, step=0.1, required=True),
            "TOTAL_VOLUME_M3": st.column_config.NumberColumn("Thể tích (m³)", min_value=0.0, step=0.001)
        }
        field_schema = ORDER_FIELDS_DIRECT
        widget_suffix = "ord_direct"

    do_geocode = st.checkbox("🌍 Tự động quét ArcGIS Geocoding cho địa chỉ điểm giao", value=True, key="ord_do_geo")
    raw_df = render_data_source_ui("Đơn hàng", seed_df, widget_suffix, col_cfg)

    # ========================================================================
    # BƯỚC A: CHUẨN HÓA LẦN 1 & TỰ ĐỘNG LỌC GOM POOL ĐƠN LỖI
    # ========================================================================
    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("### 🔍 Quét & Ánh Xạ Cột Đơn Hàng Chuẩn Hóa")
        chosen_map = render_semantic_mapping(raw_df, field_schema, widget_suffix)

        st.divider()
        if st.button("🚀 Chuẩn Hóa Đơn Hàng, Quét Tọa Độ & Lọc Lỗi", type="primary", key="btn_process_ord"):
            records = extract_mapped_records(raw_df, chosen_map)
            processed_rows = []
            progress = st.progress(0.0)
            status_txt = st.empty()

            for idx, rec in enumerate(records):
                p_rec = _process_record(rec, product_lookup, use_product_master, density_kg_per_m3)
                cleaned_loc = clean_address(p_rec["LOCATION"])
                lat, lng, geo_status = None, None, "— Chưa quét"

                if do_geocode and cleaned_loc:
                    status_txt.text(f"🌍 Đang geocode lần 1 [{idx+1}/{len(records)}]: {cleaned_loc}...")
                    res = geocode_address(cleaned_loc)
                    lat, lng, geo_status = res["lat"], res["lng"], res["status"]

                p_rec.update({
                    "LOCATION_RAW": p_rec["LOCATION"],
                    "LOCATION": cleaned_loc,
                    "LAT": lat,
                    "LNG": lng,
                    "TRẠNG_THÁI_GEOCODE": geo_status
                })
                processed_rows.append(p_rec)
                progress.progress((idx + 1) / len(records))

            status_txt.empty()
            progress.empty()

            validated_df = validate_id_and_rules(
                pd.DataFrame(processed_rows), "ORDER_ID", _get_validator(use_product_master)
            )

            # Tách dữ liệu thành 2 Pool: Pool Sạch (đưa đi định tuyến) & Pool Lỗi (để làm sạch lần 2)
            clean_mask, err_reasons = [], []
            for _, r in validated_df.iterrows():
                ok, reason = _is_row_clean(r, do_geocode)
                clean_mask.append(ok)
                err_reasons.append(reason)

            validated_df["LÝ_DO_LỖI"] = err_reasons
            clean_mask_ser = pd.Series(clean_mask, index=validated_df.index)

            st.session_state["ord_final_df"] = validated_df[clean_mask_ser].drop(columns=["LÝ_DO_LỖI"]).reset_index(drop=True)
            st.session_state["ord_error_pool_df"] = validated_df[~clean_mask_ser].reset_index(drop=True)
            st.session_state["ord_total_uploaded"] = len(validated_df)
            st.session_state["ord_second_pass_done"] = False

            del records, processed_rows, validated_df
            free_memory()

    # ========================================================================
    # BƯỚC B: POOL ĐƠN LỖI, LÀM SẠCH LẦN 2 & DANH SÁCH SĐT GỌI XÁC NHẬN
    # ========================================================================
    error_pool_df = st.session_state.get("ord_error_pool_df")
    total_uploaded = st.session_state.get("ord_total_uploaded", 0)

    if error_pool_df is not None and not error_pool_df.empty:
        st.divider()
        st.markdown("### 🚨 Pool Đơn Hàng Lỗi & Làm Sạch Lần Hai (Second-Pass Cleaning)")

        err_rate_init = (len(error_pool_df) / max(1, total_uploaded)) * 100
        st.warning(
            f"⚠️ Phát hiện **{len(error_pool_df)} / {total_uploaded} đơn hàng ({err_rate_init:.1f}%)** bị lỗi dữ liệu hoặc không tìm thấy tọa độ ở lần quét 1. "
            f"Các đơn này đã được gom riêng vào Pool lỗi dưới đây để không làm gián đoạn quá trình phân tuyến."
        )

        # Nút kích hoạt làm sạch lần 2 (Deep Clean)
        col_btn1, col_btn2 = st.columns([1.5, 2])
        auto_fill_wt = col_btn2.checkbox(
            "⚖️ Tự ước tính khối lượng tối thiểu theo Loại hàng nếu bị trống (vd: Mỹ phẩm 0.3kg, Thời trang 0.5kg...)",
            value=True,
            key="ord_auto_fill_wt"
        )

        if col_btn1.button("🧹 Chạy Làm Sạch Lần Hai (Deep Clean Pool Lỗi)", type="primary", use_container_width=True, key="btn_second_pass_clean"):
            recovered_rows = []
            still_error_rows = []
            prog2 = st.progress(0.0)
            stat2 = st.empty()

            for idx, r in error_pool_df.iterrows():
                rec_dict = r.to_dict()

                # 1. Phục hồi khối lượng & thể tích nếu bị trống (chế độ Bưu cục / 3PL)
                if not use_product_master and auto_fill_wt:
                    if parse_num(rec_dict.get("TOTAL_WEIGHT_KG")) <= 0:
                        est_wt = _estimate_missing_weight(rec_dict.get("PRODUCT_ID"))
                        rec_dict["TOTAL_WEIGHT_KG"] = est_wt
                    if parse_num(rec_dict.get("TOTAL_VOLUME_M3")) <= 0 and parse_num(rec_dict.get("TOTAL_WEIGHT_KG")) > 0:
                        rec_dict["TOTAL_VOLUME_M3"] = round(parse_num(rec_dict["TOTAL_WEIGHT_KG"]) / density_kg_per_m3, 4)

                # 2. Làm sạch địa chỉ chuyên sâu lần 2 (bỏ ngõ/ngách, ngoặc đơn, chuẩn hóa Phường/Quận) & Geocode lại
                raw_addr = rec_dict.get("LOCATION_RAW") or rec_dict.get("LOCATION") or ""
                deep_addr = _deep_clean_address(raw_addr)
                if deep_addr:
                    rec_dict["LOCATION"] = deep_addr

                if do_geocode and deep_addr:
                    lat_now = pd.to_numeric(rec_dict.get("LAT"), errors="coerce")
                    lng_now = pd.to_numeric(rec_dict.get("LNG"), errors="coerce")
                    if pd.isna(lat_now) or pd.isna(lng_now):
                        stat2.text(f"🧹 Đang làm sạch sâu & quét lại tọa độ [{idx+1}/{len(error_pool_df)}]: {deep_addr}...")
                        res2 = geocode_address(deep_addr)
                        rec_dict["LAT"] = res2["lat"]
                        rec_dict["LNG"] = res2["lng"]
                        rec_dict["TRẠNG_THÁI_GEOCODE"] = f"Lần 2: {res2['status']}"

                # 3. Kiểm tra lại quy tắc sau khi làm sạch lần 2
                check_df = validate_id_and_rules(pd.DataFrame([rec_dict]), "ORDER_ID", _get_validator(use_product_master))
                row_checked = check_df.iloc[0]
                ok2, reason2 = _is_row_clean(row_checked, do_geocode)

                if ok2:
                    clean_item = row_checked.drop(labels=["LÝ_DO_LỖI"], errors="ignore").to_dict()
                    recovered_rows.append(clean_item)
                else:
                    bad_item = row_checked.to_dict()
                    bad_item["LÝ_DO_LỖI"] = reason2
                    still_error_rows.append(bad_item)

                prog2.progress((idx + 1) / len(error_pool_df))

            stat2.empty()
            prog2.empty()

            # Sáp nhập các đơn đã cứu thành công vào bảng chính ord_final_df
            if recovered_rows:
                rec_df = pd.DataFrame(recovered_rows)
                base_clean_df = st.session_state.get("ord_final_df", pd.DataFrame())
                merged_clean = pd.concat([base_clean_df, rec_df], ignore_index=True)
                st.session_state["ord_final_df"] = validate_id_and_rules(
                    merged_clean, "ORDER_ID", _get_validator(use_product_master)
                )

            st.session_state["ord_error_pool_df"] = pd.DataFrame(still_error_rows) if still_error_rows else pd.DataFrame()
            st.session_state["ord_recovered_count"] = len(recovered_rows)
            st.session_state["ord_second_pass_done"] = True
            free_memory()
            st.rerun()

        # Hiển thị tổng hợp & danh sách gọi điện xác nhận
        second_done = st.session_state.get("ord_second_pass_done", False)
        recovered_cnt = st.session_state.get("ord_recovered_count", 0)
        unrecoverable_cnt = len(error_pool_df)
        unrecoverable_pct = (unrecoverable_cnt / max(1, total_uploaded)) * 100

        if second_done:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng Đơn Tải Lên", f"{total_uploaded:,} đơn")
            m2.metric("Đã Cứu Thành Công (Lần 2)", f"+{recovered_cnt:,} đơn")
            m3.metric("Lỗi Không Thể Làm Sạch", f"{unrecoverable_cnt:,} đơn", delta=f"-{unrecoverable_pct:.1f}%", delta_color="inverse")
            m4.metric("Tỷ Lệ Lỗi Tồn Đọng", f"{unrecoverable_pct:.2f}%")

            st.error(
                f"📞 **ĐỀ XUẤT GỌI LẠI XÁC NHẬN ({unrecoverable_pct:.2f}% tổng đơn — {unrecoverable_cnt} đơn không thể tự làm sạch):** "
                f"Vui lòng chuyển danh sách số điện thoại dưới đây cho bộ phận CSKH / Bưu cục gọi xác nhận lại địa chỉ & thông tin kiện hàng với khách!"
            )

        # Bảng liệt kê chi tiết các đơn trong Pool Lỗi kèm SĐT để gọi lại
        call_cols = [
            "ORDER_ID", "CUSTOMER_ID", "CUSTOMER_NAME", "LOCATION_RAW",
            "PRODUCT_ID", "TOTAL_WEIGHT_KG", "LÝ_DO_LỖI"
        ]
        avail_call_cols = [c for c in call_cols if c in error_pool_df.columns]
        call_list_df = error_pool_df[avail_call_cols].rename(columns={
            "ORDER_ID":        "Mã Vận Đơn",
            "CUSTOMER_ID":     "📞 SĐT Người Nhận",
            "CUSTOMER_NAME":   "Tên Khách Hàng",
            "LOCATION_RAW":    "Địa Chỉ Gốc Bị Lỗi",
            "PRODUCT_ID":      "Loại Hàng / SP",
            "TOTAL_WEIGHT_KG": "Khối Lượng (kg)",
            "LÝ_DO_LỖI":       "❌ Nguyên Nhân Lỗi"
        })

        st.dataframe(call_list_df, use_container_width=True, hide_index=True)

        # Hiển thị nhanh chuỗi SĐT để copy-paste 1 lần cho tổng đài
        phones = [str(p).strip() for p in error_pool_df.get("CUSTOMER_ID", []) if str(p).strip()]
        if phones:
            st.code(", ".join(dict.fromkeys(phones)), language="text")

        render_export_excel_button(
            call_list_df,
            "DON_LOI_CAN_GOI_XAC_NHAN.xlsx",
            "CALL_CONFIRM_LIST",
            key="dl_err_call_list"
        )

    elif st.session_state.get("ord_second_pass_done"):
        st.success("🎉 **Tuyệt vời! 100% đơn hàng trong Pool lỗi đã được làm sạch thành công ở lần 2 (0.00% lỗi tồn đọng) và đã gộp vào danh sách chuẩn!**")

    # ========================================================================
    # BƯỚC C: DANH SÁCH ĐƠN HÀNG SẠCH SẴN SÀNG PHÂN TUYẾN
    # ========================================================================
    if "ord_final_df" in st.session_state and not st.session_state["ord_final_df"].empty:
        st.divider()
        st.markdown(f"### 📋 Danh Sách Đơn Hàng Sạch Sẵn Sàng Phân Tuyến ({len(st.session_state['ord_final_df']):,} đơn)")
        col_order = [
            "ORDER_ID", "ORDER_DATE", "INBOUND_TIME", "SHIFT", "SERVICE_TYPE", "DELIVERY_NOTE",
            "CUSTOMER_ID", "CUSTOMER_NAME", "TYPE", "LOCATION", "PRODUCT_ID", "QUANTITY",
            "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "LAT", "LNG", "TRẠNG_THÁI_GEOCODE", "KIỂM_TRA"
        ]
        avail_cols = [c for c in col_order if c in st.session_state["ord_final_df"].columns]
        edited_df = st.data_editor(
            st.session_state["ord_final_df"],
            num_rows="dynamic",
            column_order=avail_cols,
            key="ord_final_editor"
        )
        render_export_excel_button(
            edited_df, "DIM_ORDERS.xlsx", "DIM_ORDERS",
            drop_cols=["KIỂM_TRA", "TRẠNG_THÁI_GEOCODE", "LOCATION_RAW"], key="dl_dim_orders"
        )
