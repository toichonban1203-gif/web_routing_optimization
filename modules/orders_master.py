# -*- coding: utf-8 -*-
import re
import pandas as pd
import streamlit as st
from modules.utils_master import (
    parse_num, clean_address, clean_text_series, geocode_address, VIETNAM_BOUNDS,
    validate_id_and_rules, render_data_source_ui, free_memory,
    render_semantic_mapping, extract_mapped_records, render_export_excel_button
)
from modules2.orders_solving import detect_urgent

SHIFT_OPTIONS = ["Ca Sáng", "Ca Chiều"]
STATUS_OPTIONS = ["Thường", "Hỏa tốc"]

ORDER_FIELDS_WITH_PROD = {
    "ORDER_ID":      ["mã đơn", "order id", "vận đơn", "tracking", "mã vận đơn", "id đơn", "order_id"],
    "INBOUND_TIME":  ["thời gian nhập kho", "giờ nhập kho", "inbound time", "inbound_time", "nhập kho", "giờ vào kho"],
    "SHIFT":         ["ca giao", "ca vận chuyển", "shift", "ca", "delivery shift"],
    "STATUS":        ["tình trạng", "tình trạng đơn", "status", "mức độ ưu tiên", "loại dịch vụ", "priority"],
    "DELIVERY_NOTE": ["ghi chú", "ghi chú giao", "note", "delivery note", "delivery_note", "yêu cầu giao"],
    "CUSTOMER_ID":   ["sđt", "số điện thoại", "phone", "customer id", "mã khách", "customer_id"],
    "CUSTOMER_NAME": ["tên khách", "người nhận", "customer name", "customer", "khách hàng", "customer_name"],
    "LOCATION":      ["địa chỉ", "địa chỉ giao", "address", "location", "nơi nhận"],
    "ID_PRODUCT":    ["mã sản phẩm", "product id", "sku", "mã sp", "id_product", "product_id"],
    "QUANTITY":      ["số lượng", "quantity", "qty", "sl", "số kiện"],
    "SHIPPING_FEE":  ["phí ship", "cước vận chuyển", "shipping fee", "shipping_fee", "phí vận chuyển", "cước"],
    "COD_AMOUNT":    ["cod", "tiền thu hộ", "cod amount", "cod_amount", "thu hộ"]
}

ORDER_FIELDS_DIRECT = {
    "ORDER_ID":        ORDER_FIELDS_WITH_PROD["ORDER_ID"],
    "INBOUND_TIME":    ORDER_FIELDS_WITH_PROD["INBOUND_TIME"],
    "SHIFT":           ORDER_FIELDS_WITH_PROD["SHIFT"],
    "STATUS":          ORDER_FIELDS_WITH_PROD["STATUS"],
    "DELIVERY_NOTE":   ORDER_FIELDS_WITH_PROD["DELIVERY_NOTE"],
    "CUSTOMER_ID":     ORDER_FIELDS_WITH_PROD["CUSTOMER_ID"],
    "CUSTOMER_NAME":   ORDER_FIELDS_WITH_PROD["CUSTOMER_NAME"],
    "LOCATION":        ORDER_FIELDS_WITH_PROD["LOCATION"],
    "ID_PRODUCT":      ["loại hàng", "tên hàng", "sản phẩm", "product", "item", "id_product", "product_id"],
    "QUANTITY":        ORDER_FIELDS_WITH_PROD["QUANTITY"],
    "TOTAL_WEIGHT_KG": ["khối lượng", "trọng lượng", "weight", "kg", "total_weight_kg", "tổng khối lượng"],
    "TOTAL_VOLUME_M3": ["thể tích", "volume", "m3", "cbm", "total_volume_m3", "tổng thể tích"],
    "SHIPPING_FEE":    ORDER_FIELDS_WITH_PROD["SHIPPING_FEE"],
    "COD_AMOUNT":      ORDER_FIELDS_WITH_PROD["COD_AMOUNT"]
}

CATEGORY_DEFAULT_WEIGHT = {
    "mỹ phẩm": 0.3, "thời trang": 0.5, "phụ kiện": 0.3,
    "sách": 0.6, "vpp": 0.5, "điện tử": 1.2, "gia dụng": 2.0, "thực phẩm": 1.0
}

def _normalize_inbound_time(val) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    m = re.search(r"(\d{1,2}):(\d{2})", s)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}"
    return s

def _normalize_shift_raw(shift_val, note_val) -> str:
    s_low = str(shift_val or "").strip().lower()
    n_low = str(note_val or "").strip().lower()
    if any(k in s_low for k in ["chiều", "pm", "tối", "đêm"]) or any(k in n_low for k in ["buổi chiều", "chiều", "sau 18h", "sau 17h", "sau 12h", "tối"]):
        return "Ca Chiều"
    if any(k in s_low for k in ["sáng", "am"]) or any(k in n_low for k in ["buổi sáng", "sáng", "hành chính"]):
        return "Ca Sáng"
    return ""

def _estimate_missing_weight(product_label: str) -> float:
    p_low = str(product_label or "").strip().lower()
    for kw, w_val in CATEGORY_DEFAULT_WEIGHT.items():
        if kw in p_low:
            return w_val
    return 0.5

def _deep_clean_address(raw_addr: str) -> str:
    if not raw_addr or pd.isna(raw_addr):
        return ""
    s = str(raw_addr).strip()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"\b(gần|đối diện|cạnh|sau lưng|kế bên|hẻm|ngách|kiệt|tổ dân phố|khu phố|thôn|xóm)\b[^,]*", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(P\.|F\.)\s*", "Phường ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(Q\.)\s*", "Quận ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(TP\.|Tp\.)\s*", "Thành phố ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(TX\.)\s*", "Thị xã ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(TT\.)\s*", "Thị trấn ", s, flags=re.IGNORECASE)
    s = re.sub(r"[,;/\-]+", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,")
    return clean_address(s)

def _build_product_lookup() -> dict:
    if "prod_final_df" not in st.session_state or st.session_state["prod_final_df"].empty:
        return {}
    df_p = st.session_state["prod_final_df"]
    keys = clean_text_series(df_p["ID_PRODUCT"]).str.upper()
    vols = df_p["VOLUME_M3"].apply(parse_num)
    wts = df_p["WEIGHT_KG"].apply(parse_num)
    return {k: (v, w) for k, v, w in zip(keys, vols, wts) if k}

def _process_record(rec: dict, product_lookup: dict, use_product_master: bool, density_kg_per_m3: float) -> dict:
    qty = max(1, int(parse_num(rec.get("QUANTITY")) or 1))
    prod_id = str(rec.get("ID_PRODUCT") or "Hàng tiêu chuẩn").strip()
    inb_time = _normalize_inbound_time(rec.get("INBOUND_TIME"))
    deliv_note = str(rec.get("DELIVERY_NOTE") or "").strip()
    shift_val = _normalize_shift_raw(rec.get("SHIFT"), deliv_note)
    is_urgent = detect_urgent(f"{rec.get('STATUS') or ''} | {deliv_note}")

    if use_product_master:
        unit_vol, unit_wt = product_lookup.get(prod_id.upper(), (0.0, 0.0))
        tot_vol = round(unit_vol * qty, 4)
        tot_wt = round(unit_wt * qty, 2)
    else:
        tot_wt = round(parse_num(rec.get("TOTAL_WEIGHT_KG")), 2)
        tot_vol = round(parse_num(rec.get("TOTAL_VOLUME_M3")), 4)
        if tot_vol <= 0 and tot_wt > 0:
            tot_vol = round(tot_wt / density_kg_per_m3, 4)

    return {
        "ORDER_ID":        str(rec.get("ORDER_ID") or "").strip(),
        "INBOUND_TIME":    inb_time,
        "SHIFT":           shift_val,
        "STATUS":          "Hỏa tốc" if is_urgent else "Thường",
        "DELIVERY_NOTE":   deliv_note,
        "CUSTOMER_ID":     str(rec.get("CUSTOMER_ID") or "").strip(),
        "CUSTOMER_NAME":   str(rec.get("CUSTOMER_NAME") or "Khách lẻ").strip(),
        "LOCATION":        str(rec.get("LOCATION") or "").strip(),
        "ID_PRODUCT":      prod_id,
        "QUANTITY":        qty,
        "TOTAL_VOLUME_M3": tot_vol,
        "TOTAL_WEIGHT_KG": tot_wt,
        "SHIPPING_FEE":    round(parse_num(rec.get("SHIPPING_FEE")), 0),
        "COD_AMOUNT":      round(parse_num(rec.get("COD_AMOUNT")), 0),
    }

def _get_validator(use_product_master: bool, do_geocode: bool):
    def _validate(row) -> list[str]:
        errs = []
        if not str(row.get("LOCATION", "")).strip():
            errs.append("Thiếu địa chỉ giao hàng")
        if row.get("TOTAL_WEIGHT_KG", 0) <= 0:
            errs.append("Không khớp Mã SP từ Bảng 3" if use_product_master else "Khối lượng phải > 0")
        if do_geocode:
            lat = pd.to_numeric(row.get("LAT"), errors="coerce")
            lng = pd.to_numeric(row.get("LNG"), errors="coerce")
            if pd.isna(lat) or pd.isna(lng) or not (VIETNAM_BOUNDS[0] <= lat <= VIETNAM_BOUNDS[1] and VIETNAM_BOUNDS[2] <= lng <= VIETNAM_BOUNDS[3]):
                errs.append(f"Lỗi tọa độ ({row.get('TRẠNG_THÁI_GEOCODE', 'Chưa có tọa độ')})")
        return errs
    return _validate

def render_orders_input_section():
    st.subheader("🧾 4. Nhập Dữ Liệu Đơn Hàng (Orders Master Data)")

    product_lookup = _build_product_lookup()
    has_products = bool(product_lookup)
    default_use_prod = 1 if (st.session_state.get("use_product_master", False) and has_products) else 0

    c_mode1, c_mode2 = st.columns([2, 1])
    input_mode = c_mode1.radio(
        "📦 Nguồn thông tin khối lượng & thể tích đơn hàng:",
        options=[
            "Nhập trực tiếp Khối lượng / Thể tích trên đơn (Không cần Bảng 3)",
            "Tra cứu tự động từ Danh mục Sản phẩm (Bảng 3)"
        ],
        index=default_use_prod,
        horizontal=True,
        key="ord_input_mode"
    )
    density_kg_per_m3 = c_mode2.number_input(
        "⚖️ Hệ số quy đổi (kg/m³) nếu thiếu thể tích:",
        min_value=50.0, max_value=1000.0, value=250.0, step=10.0,
        key="ord_density"
    )

    use_product_master = "Tra cứu tự động" in input_mode
    if use_product_master and not has_products:
        st.warning("⚠️ Bảng 3 (Danh mục Sản phẩm) đang trống! Hãy khai báo Bảng 3 trước hoặc chuyển sang chế độ **Nhập trực tiếp Khối lượng / Thể tích trên đơn**.")
        return

    if use_product_master:
        st.info(f"🔗 Đang liên kết với **{len(product_lookup)} mã sản phẩm** từ Bước 3.")
        sample_pids = list(product_lookup.keys())[:3]
        while len(sample_pids) < 3:
            sample_pids.append(sample_pids[0] if sample_pids else "SKU_01")

        seed_df = pd.DataFrame({
            "ORDER_ID":      ["ORD_001", "ORD_002", "ORD_003"],
            "INBOUND_TIME":  ["07:15", "07:25", "08:05"],
            "SHIFT":         ["Ca Sáng", "", "Ca Chiều"],
            "STATUS":        ["Thường", "Hỏa tốc", "Thường"],
            "DELIVERY_NOTE": ["Giao giờ hành chính", "", "Giao sau 18h"],
            "CUSTOMER_ID":   ["0912345678", "0987654321", "0905112233"],
            "CUSTOMER_NAME": ["Nguyễn Văn An", "Trần Thị Bình", "Lê Hoàng Nam"],
            "LOCATION":      [
                "Số 1 Đại Cồ Việt, Hai Bà Trưng, Hà Nội",
                "54 Liễu Giai, Ba Đình, Hà Nội",
                "191 Bà Triệu, Hai Bà Trưng, Hà Nội"
            ],
            "ID_PRODUCT":    sample_pids,
            "QUANTITY":      [5, 2, 10],
            "SHIPPING_FEE":  [25000, 18000, 35000],
            "COD_AMOUNT":    [450000, 0, 1200000]
        })
        col_cfg = {
            "SHIFT":        st.column_config.SelectboxColumn("Ca giao (trống = tự chia)", options=["", *SHIFT_OPTIONS]),
            "STATUS":       st.column_config.SelectboxColumn("Tình trạng", options=STATUS_OPTIONS),
            "ID_PRODUCT":   st.column_config.SelectboxColumn("Mã sản phẩm*", options=list(product_lookup.keys()), required=True),
            "QUANTITY":     st.column_config.NumberColumn("Số lượng*", min_value=1, step=1, required=True),
            "SHIPPING_FEE": st.column_config.NumberColumn("Phí vận chuyển (VNĐ)", min_value=0, step=1000),
            "COD_AMOUNT":   st.column_config.NumberColumn("Tiền thu hộ COD (VNĐ)", min_value=0, step=1000)
        }
        field_schema = ORDER_FIELDS_WITH_PROD
        widget_suffix = "ord_with_prod"
    else:
        seed_df = pd.DataFrame({
            "ORDER_ID":        ["SN7901496591", "SN3831853966", "SN9749850215"],
            "INBOUND_TIME":    ["07:23", "07:23", "07:25"],
            "SHIFT":           ["Ca Sáng", "", "Ca Chiều"],
            "STATUS":          ["Thường", "Hỏa tốc", "Thường"],
            "DELIVERY_NOTE":   ["Giao giờ hành chính", "", "Giao sau 18h"],
            "CUSTOMER_ID":     ["0597230924", "0937648459", "084337299132"],
            "CUSTOMER_NAME":   ["Phạm Bích Nhung", "Mai Diệu Nga", "Vũ Văn Đức"],
            "LOCATION":        [
                "Số 58 ngõ 194 Phố Kim Mã Phường Kim Mã Quận Ba Đình Hà Nội",
                "Số 52 ngõ 137 Phố Giáp Nhị Phường Thịnh Liệt Quận Hoàng Mai Hà Nội",
                "1 Đường Ngụy Như Kon Tum Phường Nhân Chính Thanh Xuân Hà Nội"
            ],
            "ID_PRODUCT":      ["Thời trang", "Mỹ phẩm", "Sách - VPP"],
            "QUANTITY":        [1, 1, 1],
            "TOTAL_WEIGHT_KG": [1.1, 0.1, 1.8],
            "TOTAL_VOLUME_M3": [0.0044, 0.0004, 0.0072],
            "SHIPPING_FEE":    [20000, 15000, 22500],
            "COD_AMOUNT":      [387000, 0, 283000]
        })
        col_cfg = {
            "SHIFT":           st.column_config.SelectboxColumn("Ca giao (trống = tự chia)", options=["", *SHIFT_OPTIONS]),
            "STATUS":          st.column_config.SelectboxColumn("Tình trạng", options=STATUS_OPTIONS),
            "QUANTITY":        st.column_config.NumberColumn("Số kiện / SL", min_value=1, step=1),
            "TOTAL_WEIGHT_KG": st.column_config.NumberColumn("Khối lượng (kg)*", min_value=0.0, step=0.1, required=True),
            "TOTAL_VOLUME_M3": st.column_config.NumberColumn("Thể tích (m³)", min_value=0.0, step=0.001),
            "SHIPPING_FEE":    st.column_config.NumberColumn("Phí vận chuyển (VNĐ)", min_value=0, step=1000),
            "COD_AMOUNT":      st.column_config.NumberColumn("Tiền thu hộ COD (VNĐ)", min_value=0, step=1000)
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
                    "LOCATION_RAW":       p_rec["LOCATION"],
                    "LOCATION":           cleaned_loc,
                    "LAT":                lat,
                    "LNG":                lng,
                    "TRẠNG_THÁI_GEOCODE": geo_status
                })
                processed_rows.append(p_rec)
                progress.progress((idx + 1) / len(records))

            status_txt.empty()
            progress.empty()

            validated_df = validate_id_and_rules(
                pd.DataFrame(processed_rows), "ORDER_ID", _get_validator(use_product_master, do_geocode)
            )
            clean_mask = validated_df["KIỂM_TRA"].str.startswith("✅")

            st.session_state["ord_final_df"] = validated_df[clean_mask].reset_index(drop=True)
            err_df = validated_df[~clean_mask].copy()
            if not err_df.empty:
                err_df["LÝ_DO_LỖI"] = err_df["KIỂM_TRA"].str.replace("❌ ", "", regex=False)
            st.session_state["ord_error_pool_df"] = err_df.reset_index(drop=True)
            st.session_state["ord_total_uploaded"] = len(validated_df)
            st.session_state["ord_second_pass_done"] = False

            del records, processed_rows, validated_df
            free_memory()

    error_pool_df = st.session_state.get("ord_error_pool_df")
    total_uploaded = st.session_state.get("ord_total_uploaded", 0)

    if error_pool_df is not None and not error_pool_df.empty:
        st.divider()
        st.markdown("### 🚨 Pool Đơn Hàng Lỗi & Làm Sạch Lần Hai (Second-Pass Cleaning)")

        err_rate_init = (len(error_pool_df) / max(1, total_uploaded)) * 100
        st.warning(
            f"⚠️ Phát hiện **{len(error_pool_df)} / {total_uploaded} đơn hàng ({err_rate_init:.1f}%)** bị lỗi dữ liệu hoặc tọa độ ở lần quét 1."
        )

        col_btn1, col_btn2 = st.columns([1.5, 2])
        auto_fill_wt = col_btn2.checkbox(
            "⚖️ Tự ước tính khối lượng tối thiểu theo Loại hàng nếu bị trống (vd: Mỹ phẩm 0.3kg, Thời trang 0.5kg...)",
            value=True,
            key="ord_auto_fill_wt"
        )

        if col_btn1.button("🧹 Chạy Làm Sạch Lần Hai (Deep Clean Pool Lỗi)", type="primary", use_container_width=True, key="btn_second_pass_clean"):
            fixed_candidates = []
            prog2 = st.progress(0.0)
            stat2 = st.empty()

            for idx, r in error_pool_df.iterrows():
                rec_dict = r.drop(labels=["LÝ_DO_LỖI", "KIỂM_TRA"], errors="ignore").to_dict()

                if not use_product_master and auto_fill_wt:
                    if parse_num(rec_dict.get("TOTAL_WEIGHT_KG")) <= 0:
                        rec_dict["TOTAL_WEIGHT_KG"] = _estimate_missing_weight(rec_dict.get("ID_PRODUCT"))
                    if parse_num(rec_dict.get("TOTAL_VOLUME_M3")) <= 0 and parse_num(rec_dict.get("TOTAL_WEIGHT_KG")) > 0:
                        rec_dict["TOTAL_VOLUME_M3"] = round(parse_num(rec_dict["TOTAL_WEIGHT_KG"]) / density_kg_per_m3, 4)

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

                fixed_candidates.append(rec_dict)
                prog2.progress((idx + 1) / len(error_pool_df))

            stat2.empty()
            prog2.empty()

            rechecked_df = validate_id_and_rules(
                pd.DataFrame(fixed_candidates), "ORDER_ID", _get_validator(use_product_master, do_geocode)
            )
            ok2_mask = rechecked_df["KIỂM_TRA"].str.startswith("✅")
            recovered_df = rechecked_df[ok2_mask].copy()
            still_err_df = rechecked_df[~ok2_mask].copy()

            if not recovered_df.empty:
                base_clean_df = st.session_state.get("ord_final_df", pd.DataFrame())
                merged_clean = pd.concat([base_clean_df, recovered_df], ignore_index=True)
                st.session_state["ord_final_df"] = validate_id_and_rules(
                    merged_clean, "ORDER_ID", _get_validator(use_product_master, do_geocode)
                )

            if not still_err_df.empty:
                still_err_df["LÝ_DO_LỖI"] = still_err_df["KIỂM_TRA"].str.replace("❌ ", "", regex=False)
            st.session_state["ord_error_pool_df"] = still_err_df.reset_index(drop=True)
            st.session_state["ord_recovered_count"] = len(recovered_df)
            st.session_state["ord_second_pass_done"] = True
            free_memory()
            st.rerun()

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
                f"Vui lòng chuyển danh sách số điện thoại dưới đây cho bộ phận CSKH / Bưu cục gọi xác nhận lại với khách!"
            )

        call_cols = [
            "ORDER_ID", "STATUS", "CUSTOMER_ID", "CUSTOMER_NAME", "LOCATION_RAW",
            "ID_PRODUCT", "TOTAL_WEIGHT_KG", "SHIPPING_FEE", "COD_AMOUNT", "LÝ_DO_LỖI"
        ]
        avail_call_cols = [c for c in call_cols if c in error_pool_df.columns]
        call_list_df = error_pool_df[avail_call_cols].rename(columns={
            "ORDER_ID":        "Mã Vận Đơn",
            "STATUS":          "Tình Trạng",
            "CUSTOMER_ID":     "📞 SĐT Người Nhận",
            "CUSTOMER_NAME":   "Tên Khách Hàng",
            "LOCATION_RAW":    "Địa Chỉ Gốc Bị Lỗi",
            "ID_PRODUCT":      "Loại Hàng / SP",
            "TOTAL_WEIGHT_KG": "Khối Lượng (kg)",
            "SHIPPING_FEE":    "Phí Ship (VNĐ)",
            "COD_AMOUNT":      "Tiền COD (VNĐ)",
            "LÝ_DO_LỖI":       "❌ Nguyên Nhân Lỗi"
        })

        st.dataframe(call_list_df, use_container_width=True, hide_index=True)

        phones = [str(p).strip() for p in error_pool_df.get("CUSTOMER_ID", []) if str(p).strip()]
        if phones:
            st.code(", ".join(dict.fromkeys(phones)), language="text")

        render_export_excel_button(
            call_list_df, "DON_LOI_CAN_GOI_XAC_NHAN.xlsx", "CALL_CONFIRM_LIST", key="dl_err_call_list"
        )

    elif st.session_state.get("ord_second_pass_done"):
        st.success("🎉 **Tuyệt vời! 100% đơn hàng trong Pool lỗi đã được làm sạch thành công ở lần 2 (0.00% lỗi tồn đọng) và đã gộp vào danh sách chuẩn!**")

    if "ord_final_df" in st.session_state and not st.session_state["ord_final_df"].empty:
        st.divider()
        st.markdown(f"### 📋 Danh Sách Đơn Hàng Sạch Sẵn Sàng Phân Tuyến ({len(st.session_state['ord_final_df']):,} đơn)")
        col_order = [
            "ORDER_ID", "INBOUND_TIME", "SHIFT", "STATUS", "DELIVERY_NOTE",
            "CUSTOMER_ID", "CUSTOMER_NAME", "LOCATION", "ID_PRODUCT", "QUANTITY",
            "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "SHIPPING_FEE", "COD_AMOUNT",
            "LAT", "LNG", "TRẠNG_THÁI_GEOCODE", "KIỂM_TRA"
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
