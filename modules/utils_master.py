# -*- coding: utf-8 -*-
import gc
import io
import os
import re
import time
import pandas as pd
import streamlit as st
from geopy.geocoders import ArcGIS
from rapidfuzz import fuzz

IGNORE_COL = "-- Bỏ qua / Không sử dụng --"
VIETNAM_BOUNDS = (8.0, 24.5, 102.0, 110.0)

_NON_NUM_RE = re.compile(r"[^\d.-]")
_CTRL_CHARS_RE = re.compile(r"[\r\n\t\u00A0\u2000-\u200B\u202F\u3000]")
_SEPARATOR_RE = re.compile(r"\s*[|;→–—]\s*|\s+-\s+")
_INVALID_CHARS_RE = re.compile(r"[^0-9A-Za-zÀ-ỹĐđ\s,./'-]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_VN_COUNTRY_RE = re.compile(r"\b(Việt Nam|Vietnam)\b", re.I)

ADDRESS_ABBR = [
    (re.compile(r"\bTP\.?\b", re.IGNORECASE), "Thành phố"),
    (re.compile(r"\bQ\.?\b", re.IGNORECASE), "Quận"),
    (re.compile(r"\bH\.?\b", re.IGNORECASE), "Huyện"),
    (re.compile(r"\bTX\.?\b", re.IGNORECASE), "Thị xã"),
    (re.compile(r"\bTT\.?\b", re.IGNORECASE), "Thị trấn"),
    (re.compile(r"\bP\.?\b", re.IGNORECASE), "Phường"),
    (re.compile(r"\bX\.?\b", re.IGNORECASE), "Xã"),
    (re.compile(r"\bĐg\.?\b", re.IGNORECASE), "Đường"),
]

# ============================================================================
# 🧹 TIỆN ÍCH QUẢN LÝ RAM DÙNG CHUNG
# ============================================================================
def free_memory() -> None:
    gc.collect()

def get_rss_mb() -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except Exception:
        return None

def clear_session_and_caches() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.cache_data.clear()
    st.cache_resource.clear()
    free_memory()

# ============================================================================
# 🔢 PARSE, CLEAN & VALIDATE
# ============================================================================
def parse_num(val) -> float:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return 0.0
    try:
        cleaned = _NON_NUM_RE.sub("", str(val))
        return float(cleaned) if cleaned else 0.0
    except Exception:
        return 0.0

def clean_text_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()

def to_float_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype("float64").fillna(0.0)
    return s.map(parse_num).astype("float64")

def validate_id_and_rules(df: pd.DataFrame, id_col: str, extra_rules_fn=None) -> pd.DataFrame:
    ids = df[id_col].astype(str)
    dup_flags = ids.duplicated(keep=False).to_numpy()
    id_vals = ids.str.strip().to_numpy()
    del ids

    cols = list(df.columns)
    row_iter = df.itertuples(index=False, name=None) if extra_rules_fn else None

    msgs = []
    for pos in range(len(df)):
        errs = []
        if not id_vals[pos]:
            errs.append(f"Thiếu {id_col}")
        elif dup_flags[pos]:
            errs.append(f"Trùng {id_col}")

        if extra_rules_fn:
            extra_errs = extra_rules_fn(dict(zip(cols, next(row_iter))))
            if extra_errs:
                errs.extend(extra_errs)

        msgs.append("❌ " + "; ".join(errs) if errs else "✅ Hợp lệ")

    return df.assign(**{"KIỂM_TRA": msgs})

# ============================================================================
# 🌍 CHUẨN HÓA ĐỊA CHỈ & GEOCODING DÙNG CHUNG
# ============================================================================
def clean_address(address: str) -> str:
    if address is None or pd.isna(address) or not str(address).strip():
        return ""
    text = _CTRL_CHARS_RE.sub(" ", str(address))
    text = _SEPARATOR_RE.sub(", ", text)
    text = _INVALID_CHARS_RE.sub(" ", text)
    for pattern, repl in ADDRESS_ABBR:
        text = pattern.sub(repl, text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip(" ,.")
    if text and not _VN_COUNTRY_RE.search(text):
        text += ", Việt Nam"
    return text

@st.cache_resource(show_spinner=False)
def get_geocoder():
    try:
        return ArcGIS(user_agent="smart-logistics-geocoder/1.0", timeout=10)
    except Exception:
        return None

def geocode_address(address: str, retries: int = 2) -> dict:
    cleaned = clean_address(address)
    if not cleaned:
        return {"ok": False, "lat": None, "lng": None, "status": "❌ Địa chỉ trống"}
    geocoder = get_geocoder()
    if not geocoder:
        return {"ok": False, "lat": None, "lng": None, "status": "❌ Không kết nối được ArcGIS"}

    for attempt in range(retries):
        try:
            loc = geocoder.geocode(cleaned, timeout=10)
            if not loc:
                return {"ok": False, "lat": None, "lng": None, "status": "⚠️ Không tìm thấy vị trí"}
            lat, lng = float(loc.latitude), float(loc.longitude)
            in_vn = (VIETNAM_BOUNDS[0] <= lat <= VIETNAM_BOUNDS[1]) and (VIETNAM_BOUNDS[2] <= lng <= VIETNAM_BOUNDS[3])
            if not in_vn:
                return {"ok": False, "lat": lat, "lng": lng, "status": "⚠️ Tọa độ nằm ngoài VN"}
            return {"ok": True, "lat": lat, "lng": lng, "status": "✅ Geocode thành công"}
        except Exception:
            if attempt < retries - 1:
                time.sleep(1)
    return {"ok": False, "lat": None, "lng": None, "status": "❌ Lỗi kết nối Geocoding"}

# ============================================================================
# 📥 NGUỒN DỮ LIỆU & ÁNH XẠ CỘT
# ============================================================================
def render_data_source_ui(entity_label: str, seed_df: pd.DataFrame, key_prefix: str, col_config: dict = None) -> pd.DataFrame | None:
    mode = st.radio(
        f"Phương thức nhập dữ liệu {entity_label}:",
        ["✍️ Nhập trực tiếp (Data Editor)", "📂 Upload file Excel/CSV/JSON"],
        horizontal=True,
        key=f"{key_prefix}_input_mode"
    )

    if mode == "✍️ Nhập trực tiếp (Data Editor)":
        st.markdown(f"##### 📝 Chỉnh sửa bảng {entity_label.lower()} trực tiếp:")
        return st.data_editor(
            seed_df,
            num_rows="dynamic",
            column_config=col_config or {},
            key=f"{key_prefix}_editor"
        )

    st.markdown(f"##### 📂 Upload file {entity_label.lower()} từ máy tính:")
    uploaded_file = st.file_uploader(
        f"Chọn file {entity_label.lower()} (xlsx, xls, csv, json)",
        type=["xlsx", "xls", "csv", "json"],
        key=f"{key_prefix}_upload"
    )
    if uploaded_file is None:
        return None

    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith(".json"):
            df = pd.read_json(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.caption(f"📄 Tìm thấy `{len(df)}` dòng dữ liệu từ file.")
        return df
    except Exception as e:
        st.error(f"❌ Lỗi đọc file: {e}")
        return None

def render_semantic_mapping(raw_df: pd.DataFrame, field_aliases: dict, key_prefix: str, num_cols: int = 3) -> dict:
    input_cols = [IGNORE_COL] + [str(c) for c in raw_df.columns]
    chosen_mapping = {}
    cols_ui = st.columns(num_cols)

    for i, (target_field, aliases) in enumerate(field_aliases.items()):
        best_match, best_score = IGNORE_COL, 0
        for col in raw_df.columns:
            score = max(fuzz.token_set_ratio(str(col).lower(), a.lower()) for a in aliases + [target_field])
            if score > best_score and score > 40:
                best_score, best_match = score, str(col)

        with cols_ui[i % num_cols]:
            chosen_mapping[target_field] = st.selectbox(
                f"Cột chuẩn `{target_field}` gán từ:",
                options=input_cols,
                index=input_cols.index(best_match) if best_match in input_cols else 0,
                key=f"map_{key_prefix}_{target_field}"
            )
    return chosen_mapping

def extract_mapped_records(raw_df: pd.DataFrame, chosen_mapping: dict) -> list[dict]:
    existing = set(raw_df.columns)
    col_values = {
        target: raw_df[mapped].tolist()
        for target, mapped in chosen_mapping.items()
        if mapped != IGNORE_COL and mapped in existing
    }
    n_rows = len(raw_df)
    records = [
        {target: (col_values[target][i] if target in col_values else None) for target in chosen_mapping}
        for i in range(n_rows)
    ]
    del col_values
    return records

# ============================================================================
# 📤 XUẤT EXCEL TRÊN RAM
# ============================================================================
@st.cache_data(max_entries=4, ttl=600, show_spinner=False)
def build_excel_bytes(sheets: dict, drop_cols: tuple = (), export_cols: tuple = ()) -> bytes:
    with io.BytesIO() as buffer:
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for sheet_name, df in sheets.items():
                out = df.drop(columns=list(drop_cols), errors="ignore") if drop_cols else df
                if export_cols:
                    out = out.reindex(columns=list(export_cols))
                out.to_excel(writer, sheet_name=sheet_name, index=False)
                del out
        return buffer.getvalue()

def render_export_excel_button(df: pd.DataFrame, filename: str, sheet_name: str, drop_cols: list = None, export_cols: list = None, key: str = ""):
    data = build_excel_bytes(
        {sheet_name: df},
        drop_cols=tuple(drop_cols or ()),
        export_cols=tuple(export_cols or ()),
    )
    st.download_button(
        label=f"⬇️ Tải file chốt {filename}",
        data=data,
        file_name=filename,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=key
    )
    st.success(f"✅ Dữ liệu đã sẵn sàng xuất ra file `{filename}`!")
