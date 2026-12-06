# -*- coding: utf-8 -*-
import datetime as dt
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

# Bộ trường khi CÓ liên kết Product Master
ORDER_FIELDS_WITH_PROD = {
    "ORDER_ID":      ["mã đơn", "order id", "order code", "mã đơn hàng", "id_order", "order_id"],
    "ORDER_DATE":    ["ngày đặt", "order date", "order_date", "ngày tạo đơn"],
    "DELIVERY_DATE": ["ngày giao", "delivery date", "delivery_date", "ngày cần giao", "ship date"],
    "SHIFT":         ["ca", "shift", "kíp", "buổi", "ca giao", "ca làm việc"],
    "CUSTOMER_ID":   ["mã khách", "customer id", "customer_id", "mã kh"],
    "CUSTOMER_NAME": ["tên khách", "customer name", "customer_name", "tên kh"],
    "TYPE":          ["loại đơn", "order type", "type", "loại khách", "channel", "b2b/b2c"],
    "LOCATION":      ["địa chỉ", "location", "address", "địa chỉ giao", "điểm giao"],
    "PRODUCT_ID":    ["mã sản phẩm", "product id", "sku", "mã sp", "product_id"],
    "QUANTITY":      ["số lượng", "qty", "quantity", "units", "sl"]
}

# Bộ trường khi KHÔNG dùng Product Master (Quét trực tiếp thông tin hàng hóa từ đơn)
ORDER_FIELDS_DIRECT = {
    "ORDER_ID":        ["mã đơn", "order id", "order code", "mã đơn hàng", "id_order", "order_id"],
    "ORDER_DATE":      ["ngày đặt", "order date", "order_date", "ngày tạo đơn"],
    "DELIVERY_DATE":   ["ngày giao", "delivery date", "delivery_date", "ngày cần giao", "ship date"],
    "SHIFT":           ["ca", "shift", "kíp", "buổi", "ca giao", "ca làm việc"],
    "CUSTOMER_ID":     ["mã khách", "customer id", "customer_id", "mã kh"],
    "CUSTOMER_NAME":   ["tên khách", "customer name", "customer_name", "tên kh"],
    "TYPE":            ["loại đơn", "order type", "type", "loại khách", "channel", "b2b/b2c"],
    "LOCATION":        ["địa chỉ", "location", "address", "địa chỉ giao", "điểm giao"],
    "PRODUCT_ID":      ["mã sản phẩm", "tên hàng", "loại hàng", "product id", "sku", "mã sp", "hàng hóa", "mô tả hàng"],
    "QUANTITY":        ["số lượng", "số kiện", "qty", "quantity", "units", "sl", "kiện"],
    "TOTAL_VOLUME_M3": ["tổng thể tích", "thể tích", "volume", "total_volume_m3", "volume_m3", "m3", "cbm"],
    "TOTAL_WEIGHT_KG": ["tổng trọng lượng", "trọng lượng", "khối lượng", "weight", "total_weight_kg", "weight_kg", "kg"]
}

SHIFT_OPTIONS = ["Ca Sáng", "Ca Chiều", "Ca Đêm"]

def _parse_date(dstr) -> str:
    today_str = dt.date.today().strftime("%Y-%m-%d")
    if pd.isna(dstr) or not str(dstr).strip():
        return today_str
    parsed = pd.to_datetime(str(dstr).strip(), dayfirst=True, errors="coerce")
    return parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else today_str

def _process_record(rec: dict, product_lookup: dict, use_product_master: bool) -> dict:
    shift_raw = str(rec.get("SHIFT") or "").lower()
    shift = "Ca Chiều" if ("chiều" in shift_raw or "pm" in shift_raw) else ("Ca Đêm" if ("đêm" in shift_raw or "tối" in shift_raw) else "Ca Sáng")

    cust_name = str(rec.get("CUSTOMER_NAME") or "").strip() or "Khách lẻ"
    type_raw = str(rec.get("TYPE") or "").upper()
    cust_type = "B2B" if ("B2B" in type_raw or "CÔNG TY" in cust_name.upper()) else "B2C"

    prod_id = str(rec.get("PRODUCT_ID") or "").strip()
    qty = max(1, int(parse_num(rec.get("QUANTITY")) or 1))

    if use_product_master:
        prod_info = product_lookup.get(prod_id, {"volume_m3": 0.0, "weight_kg": 0.0})
        total_vol = round(prod_info["volume_m3"] * qty, 4)
        total_wt = round(prod_info["weight_kg"] * qty, 3)
    else:
        if not prod_id:
            prod_id = "HÀNG_TỔNG_HỢP"
        total_vol = round(parse_num(rec.get("TOTAL_VOLUME_M3")), 4)
        total_wt = round(parse_num(rec.get("TOTAL_WEIGHT_KG")), 3)

    return {
        "ORDER_ID":        str(rec.get("ORDER_ID") or "").strip(),
        "ORDER_DATE":      _parse_date(rec.get("ORDER_DATE")),
        "DELIVERY_DATE":   _parse_date(rec.get("DELIVERY_DATE")),
        "SHIFT":           shift,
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
            if row.get("TOTAL_VOLUME_M3", 0) <= 0:
                errs.append("TOTAL_VOLUME_M3 phải > 0")
            if row.get("TOTAL_WEIGHT_KG", 0) <= 0:
                errs.append("TOTAL_WEIGHT_KG phải > 0")
        return errs
    return _validate_rules

def render_orders_input_section():
    st.subheader("🧾 4. Nhập Dữ Liệu Đơn Hàng (Orders Master Data)")

    use_product_master = st.session_state.get("use_product_master", True)
    product_lookup = {}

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
        st.info("📦 **Chế độ quét trực tiếp đơn hàng:** Không liên kết Bước 3 — Hệ thống sẽ nhận trực tiếp `TOTAL_VOLUME_M3` (m³) và `TOTAL_WEIGHT_KG` (kg) từ bảng đơn hàng.")

    today = dt.date.today().strftime("%Y-%m-%d")

    if use_product_master:
        seed_df = pd.DataFrame({
            "ORDER_ID":      ["ORD_001", "ORD_002", "ORD_003"],
            "ORDER_DATE":    [today] * 3,
            "DELIVERY_DATE": [today] * 3,
            "SHIFT":         ["Ca Sáng", "Ca Chiều", "Ca Sáng"],
            "CUSTOMER_ID":   ["CUST_01", "CUST_02", "CUST_03"],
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
            "ORDER_ID":        ["ORD_001", "ORD_002", "ORD_003"],
            "ORDER_DATE":      [today] * 3,
            "DELIVERY_DATE":   [today] * 3,
            "SHIFT":           ["Ca Sáng", "Ca Chiều", "Ca Sáng"],
            "CUSTOMER_ID":     ["CUST_01", "CUST_02", "CUST_03"],
            "CUSTOMER_NAME":   ["Công ty A", "Nguyễn Văn B", "Trần Văn C"],
            "TYPE":            ["B2B", "B2C", "B2C"],
            "LOCATION":        ["Số 1 Tràng Tiền, Hà Nội", "123 Cầu Giấy, Hà Nội", "Thành phố Bắc Ninh, Bắc Ninh"],
            "PRODUCT_ID":      ["Kiện hàng điện tử", "Hàng tiêu dùng", "Vật tư đóng gói"],
            "QUANTITY":        [10, 5, 12],
            "TOTAL_VOLUME_M3": [1.50, 0.85, 2.40],
            "TOTAL_WEIGHT_KG": [320.0, 150.0, 600.0]
        })
        col_cfg = {
            "SHIFT":           st.column_config.SelectboxColumn("Ca giao hàng", options=SHIFT_OPTIONS, required=True),
            "TYPE":            st.column_config.SelectboxColumn("Loại khách hàng", options=["B2B", "B2C"], required=True),
            "QUANTITY":        st.column_config.NumberColumn("Số kiện / SL", min_value=1, step=1),
            "TOTAL_VOLUME_M3": st.column_config.NumberColumn("Tổng thể tích (m³)*", min_value=0.0, step=0.01, required=True),
            "TOTAL_WEIGHT_KG": st.column_config.NumberColumn("Tổng trọng lượng (kg)*", min_value=0.0, step=0.5, required=True)
        }
        field_schema = ORDER_FIELDS_DIRECT
        widget_suffix = "ord_direct"

    do_geocode = st.checkbox("🌍 Tự động quét ArcGIS Geocoding cho địa chỉ điểm giao", value=True, key="ord_do_geo")
    raw_df = render_data_source_ui("Đơn hàng", seed_df, widget_suffix, col_cfg)

    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("### 🔍 Quét & Ánh Xạ Cột Đơn Hàng Chuẩn Hóa")
        chosen_map = render_semantic_mapping(raw_df, field_schema, widget_suffix)

        st.divider()
        if st.button("🚀 Chuẩn Hóa Đơn Hàng & Quét Tọa Độ", type="primary", key="btn_process_ord"):
            records = extract_mapped_records(raw_df, chosen_map)
            processed_rows = []
            progress = st.progress(0.0)
            status_txt = st.empty()

            for idx, rec in enumerate(records):
                p_rec = _process_record(rec, product_lookup, use_product_master)
                cleaned_loc = clean_address(p_rec["LOCATION"])
                lat, lng, geo_status = None, None, "— Chưa quét"

                if do_geocode and cleaned_loc:
                    status_txt.text(f"🌍 Đang geocode đơn hàng [{idx+1}/{len(records)}]: {cleaned_loc}...")
                    res = geocode_address(cleaned_loc)
                    lat, lng, geo_status = res["lat"], res["lng"], res["status"]

                p_rec.update({"LOCATION": cleaned_loc, "LAT": lat, "LNG": lng, "TRẠNG_THÁI_GEOCODE": geo_status})
                processed_rows.append(p_rec)
                progress.progress((idx + 1) / len(records))

            status_txt.empty()
            progress.empty()
            st.session_state["ord_final_df"] = validate_id_and_rules(
                pd.DataFrame(processed_rows), "ORDER_ID", _get_validator(use_product_master)
            )
            del records, processed_rows
            free_memory()

    if "ord_final_df" in st.session_state:
        st.markdown("### 📋 Danh Sách Đơn Hàng Đã Chuẩn Hóa")
        col_order = [
            "ORDER_ID", "ORDER_DATE", "DELIVERY_DATE", "SHIFT", "CUSTOMER_ID", "CUSTOMER_NAME",
            "TYPE", "LOCATION", "PRODUCT_ID", "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG",
            "LAT", "LNG", "TRẠNG_THÁI_GEOCODE", "KIỂM_TRA"
        ]
        edited_df = st.data_editor(st.session_state["ord_final_df"], num_rows="dynamic", column_order=col_order, key="ord_final_editor")
        render_export_excel_button(
            edited_df, "DIM_ORDERS.xlsx", "DIM_ORDERS",
            drop_cols=["KIỂM_TRA", "TRẠNG_THÁI_GEOCODE"], key="dl_dim_orders"
        )
