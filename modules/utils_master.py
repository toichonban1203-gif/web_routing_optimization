# -*- coding: utf-8 -*-
import gc
import io
import os
import re
import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

IGNORE_COL = "-- Bỏ qua / Không sử dụng --"

_NON_NUM_RE = re.compile(r"[^\d.-]")

# ============================================================================
# 🧹 TIỆN ÍCH QUẢN LÝ RAM DÙNG CHUNG
# ============================================================================
def free_memory() -> None:
    """Ép Python thu gom rác (object không còn tham chiếu) để trả RAM sớm."""
    gc.collect()

def get_rss_mb() -> float | None:
    """RAM thực tế (MB) của tiến trình hiện tại. Trả None nếu hệ điều hành không hỗ trợ."""
    try:  # Linux (Streamlit Cloud, Docker...)
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    try:  # Windows / macOS nếu máy có sẵn psutil
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except Exception:
        return None

def clear_session_and_caches() -> None:
    """Xóa toàn bộ session_state + cache dữ liệu + cache tài nguyên rồi thu gom rác."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.cache_data.clear()
    st.cache_resource.clear()
    free_memory()

# ============================================================================
# 🔢 PARSE & VALIDATE
# ============================================================================
def parse_num(val) -> float:
    """Chuyển đổi chuỗi/số bất kỳ sang float an toàn (không tạo pd.Series tạm cho mỗi ô)."""
    if val is None or pd.isna(val) or str(val).strip() == "":
        return 0.0
    try:
        cleaned = _NON_NUM_RE.sub("", str(val))
        return float(cleaned) if cleaned else 0.0
    except Exception:
        return 0.0

def validate_id_and_rules(df: pd.DataFrame, id_col: str, extra_rules_fn=None) -> pd.DataFrame:
    """Kiểm tra trùng/thiếu ID chuẩn chung và chạy thêm các rule riêng của từng module.
    Duyệt bằng itertuples (dạng stream) thay vì iterrows để không tạo hàng loạt pd.Series."""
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
            errs.extend(extra_rules_fn(dict(zip(cols, next(row_iter)))))

        msgs.append("❌ " + "; ".join(errs) if errs else "✅ Hợp lệ")

    return df.assign(**{"KIỂM_TRA": msgs})

def to_float_series(s: pd.Series) -> pd.Series:
    """Ép cột về float: cột đã là số thì xử lý vector hóa, cột chuỗi mới dùng parse_num."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype("float64").fillna(0.0)
    return s.map(parse_num).astype("float64")

# ============================================================================
# 📥 NGUỒN DỮ LIỆU & ÁNH XẠ CỘT
# ============================================================================
def render_data_source_ui(entity_label: str, seed_df: pd.DataFrame, key_prefix: str, col_config: dict = None) -> pd.DataFrame | None:
    """Giao diện chọn nguồn dữ liệu (Nhập tay hoặc Upload file) dùng chung."""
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
    """Tự động ghép cột bằng RapidFuzz và render UI Selectbox."""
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
    """Trích xuất từng dòng dữ liệu theo mapping đã chọn.
    Chỉ lấy đúng các cột được ánh xạ (không duyệt iterrows toàn bảng)."""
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
# 📤 XUẤT EXCEL TRÊN RAM (CÓ CACHE GIỚI HẠN, KHÔNG GHI LẠI MỖI LẦN RERUN)
# ============================================================================
@st.cache_data(max_entries=4, ttl=600, show_spinner=False)
def build_excel_bytes(sheets: dict, drop_cols: tuple = (), export_cols: tuple = ()) -> bytes:
    """Ghi nhiều sheet ra bytes. Có cache (tối đa 4 bản, sống 10 phút) nên chỉ ghi lại khi dữ liệu đổi,
    thay vì chạy openpyxl sau MỖI lần Streamlit rerun."""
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
    """Xuất DataFrame ra file Excel trực tiếp trên RAM (BytesIO) và tạo nút tải."""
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
