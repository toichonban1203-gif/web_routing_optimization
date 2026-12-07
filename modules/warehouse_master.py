# -*- coding: utf-8 -*-
import pandas as pd
import streamlit as st
from modules.utils_master import (
    clean_address, geocode_address, validate_id_and_rules,
    render_data_source_ui, free_memory, render_semantic_mapping,
    extract_mapped_records, render_export_excel_button
)

WAREHOUSE_FIELDS = {
    "ID_WAREHOUSE": ["mã kho", "warehouse id", "warehouse code", "warehouse", "kho", "id kho", "id_warehouse"],
    "NAME":         ["tên kho", "warehouse name", "name", "tên chi nhánh", "depot name", "wh name"],
    "LOCATION":     ["địa chỉ", "địa điểm", "address", "location", "vị trí", "địa chỉ kho"]
}

def _validate_rules(row) -> list[str]:
    errs = []
    if not str(row.get("LOCATION", "")).strip():
        errs.append("Thiếu địa chỉ LOCATION")
    if pd.isna(row.get("LAT")) or pd.isna(row.get("LNG")):
        errs.append("Chưa lấy được tọa độ")
    return errs

def render_warehouse_input_section():
    st.subheader("🏭 2. Nhập Dữ Liệu Kho & Tọa Độ (Warehouse Master Data)")

    seed_df = pd.DataFrame({
        "ID_WAREHOUSE": ["WH_HN_01", "WH_HN_02"],
        "NAME":         ["Kho Tổng Hà Nội", "Kho Cầu Giấy"],
        "LOCATION":     ["Số 1 Tràng Tiền, Hoàn Kiếm, Hà Nội", "123 Cầu Giấy, Hà Nội"]
    })

    do_geocode = st.checkbox("🌍 Tự động quét ArcGIS Geocoding để tìm tọa độ (LAT, LNG)", value=True, key="wh_do_geo")
    raw_df = render_data_source_ui("Kho", seed_df, "wh")

    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("### 🔍 Quét & Ánh Xạ Cột Kho Chuẩn Hóa")
        chosen_map = render_semantic_mapping(raw_df, WAREHOUSE_FIELDS, "wh")

        st.divider()
        if st.button("🚀 Chuẩn Hóa Dữ Liệu Kho & Quét Tọa Độ", type="primary", key="btn_process_wh"):
            records = extract_mapped_records(raw_df, chosen_map)
            processed_rows = []
            progress = st.progress(0.0)
            status_txt = st.empty()

            for idx, rec in enumerate(records):
                cleaned_loc = clean_address(rec.get("LOCATION"))
                lat, lng, geo_status = None, None, "— Chưa quét"
                if do_geocode and cleaned_loc:
                    status_txt.text(f"🌍 Đang geocode kho [{idx+1}/{len(records)}]: {cleaned_loc}...")
                    res = geocode_address(cleaned_loc)
                    lat, lng, geo_status = res["lat"], res["lng"], res["status"]

                processed_rows.append({
                    "ID_WAREHOUSE":       str(rec.get("ID_WAREHOUSE") or "").strip(),
                    "NAME":               str(rec.get("NAME") or "").strip() or "Kho hàng",
                    "LOCATION":           cleaned_loc,
                    "LAT":                lat,
                    "LNG":                lng,
                    "TRẠNG_THÁI_GEOCODE": geo_status
                })
                progress.progress((idx + 1) / len(records))

            status_txt.empty()
            progress.empty()
            st.session_state["wh_final_df"] = validate_id_and_rules(pd.DataFrame(processed_rows), "ID_WAREHOUSE", _validate_rules)
            del records, processed_rows
            free_memory()

    if "wh_final_df" in st.session_state:
        st.markdown("### 📋 Danh Sách Kho Đã Quét Tọa Độ")
        edited_df = st.data_editor(
            st.session_state["wh_final_df"],
            num_rows="dynamic",
            column_order=["ID_WAREHOUSE", "NAME", "LOCATION", "LAT", "LNG", "TRẠNG_THÁI_GEOCODE", "KIỂM_TRA"],
            key="wh_final_editor"
        )
        map_df = edited_df[["LAT", "LNG"]].dropna().rename(columns={"LAT": "lat", "LNG": "lon"})
        if not map_df.empty:
            st.markdown("##### 🗺️ Bản đồ vị trí các kho:")
            st.map(map_df)
        del map_df

        render_export_excel_button(
            edited_df, "WAREHOUSE_WITH_COORDINATES.xlsx", "DIM_WAREHOUSE",
            drop_cols=["KIỂM_TRA", "TRẠNG_THÁI_GEOCODE"], key="dl_warehouse_coords"
        )
