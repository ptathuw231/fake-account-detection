"""Local cybersecurity dashboard using only the locked RF_B inference pipeline."""
from __future__ import annotations

import hashlib
from io import BytesIO
import math
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# Streamlit/AppTest prepends app/ to sys.path. Put the project package first,
# even when the same root already appears later in the search path.
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
from src.inference import FEATURE_COLS, load_predictor, read_feature_csv, validate_features
from app.official_results import load_official_summary, summary_signature

FEATURE_LABELS = {
    "statuses_count": "Tổng số bài đăng", "followers_count": "Số người theo dõi",
    "friends_count": "Số tài khoản đang theo dõi", "favourites_count": "Số lượt thích đã thực hiện",
    "listed_count": "Số danh sách chứa tài khoản", "follower_friend_ratio": "Tỷ lệ người theo dõi / (đang theo dõi + 1)",
    "has_description": "Có mô tả hồ sơ (0 hoặc 1)", "description_len": "Độ dài mô tả hồ sơ",
    "has_url": "Có liên kết trong hồ sơ (0 hoặc 1)", "screen_name_len": "Độ dài tên tài khoản",
    "digits_in_name": "Số chữ số trong tên tài khoản", "default_profile_image": "Dùng ảnh mặc định (0 hoặc 1)",
    "avg_tweet_len": "Độ dài tweet trung bình", "std_tweet_len": "Độ lệch chuẩn độ dài tweet",
    "retweet_ratio": "Tỷ lệ tweet là retweet", "url_ratio": "Tỷ lệ tweet có liên kết",
    "hashtag_ratio": "Tỷ lệ tweet có hashtag", "mention_ratio": "Tỷ lệ tweet nhắc tài khoản",
    "duplicate_ratio": "Tỷ lệ tweet trùng nội dung", "std_tweet_len_missing": "Cờ thiếu độ lệch chuẩn",
}
OUTPUT_LABELS = {
    "row_index": "Dòng", "id": "ID tài khoản", "prediction": "Nhãn (0=thật, 1=giả)",
    "result_vi": "Kết quả", "probability_real": "Điểm lớp thật", "probability_fake": "Điểm lớp giả",
    "model_run_id": "Phiên mô hình",
}
PAGES = ("Tổng quan", "Dự đoán tài khoản", "Phân tích kết quả", "Thông tin mô hình")
PAGE_ICONS = ("dashboard", "person_search", "analytics", "account_tree")
UNCALIBRATED_NOTE = "Điểm lớp giả là đầu ra gốc của Random Forest, chưa phải xác suất được hiệu chỉnh."


@st.cache_data(show_spinner=False, max_entries=4)
def official_summary(project_root, signature):
    # Signature invalidates this cache if any locked evidence changes.
    return load_official_summary(Path(project_root))


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_predictor(project_root):
    return load_predictor(root=Path(project_root))


def percent(value):
    return f"{float(value):.2%}".replace(".", ",")


def count(value):
    return f"{int(value):,}".replace(",", ".")


def clear_results():
    # An invalid new submission invalidates every view, including other modes.
    for key in ("demo_latest_result", "demo_csv_result", "demo_manual_result",
                "demo_result_label", "demo_result_search"):
        st.session_state.pop(key, None)


def input_error(error):
    st.error("Vui lòng kiểm tra dữ liệu đầu vào", title="Chưa thể phân tích", icon=":material/error:")
    st.caption(str(error))


def parse_manual(raw):
    if not any(value.strip() for value in raw.values()):
        raise ValueError("Bạn chưa nhập đặc trưng nào. Hãy nhập dữ liệu thực tế của tài khoản.")
    values = {}
    for name, text in raw.items():
        if not text.strip():
            values[name] = float("nan")
            continue
        try:
            value = float(text.strip())
        except ValueError as exc:
            raise ValueError(f"{name}: cần một giá trị số, dùng dấu chấm cho phần thập phân.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{name}: không nhận NaN hoặc vô cực; hãy để trống nếu thiếu giá trị.")
        values[name] = value
    values["std_tweet_len_missing"] = float(not raw["std_tweet_len"].strip())
    return validate_features(pd.DataFrame([values], columns=list(FEATURE_COLS)))


def check_result(result, rows):
    required = {"row_index", "prediction", "result_vi", "probability_real", "probability_fake", "model_run_id"}
    if (not isinstance(result, pd.DataFrame) or not required.issubset(result.columns)
            or len(result) != rows or result.row_index.tolist() != list(range(1, rows + 1))
            or not result.prediction.isin([0, 1]).all()):
        raise RuntimeError("Mô hình trả về kết quả thiếu cột, sai số dòng hoặc nhãn không hợp lệ.")
    for name in ("probability_real", "probability_fake"):
        if not result[name].map(math.isfinite).all() or not result[name].between(0, 1).all():
            raise RuntimeError("Mô hình trả về điểm dự đoán không hợp lệ.")
    if result[["model_run_id", "result_vi"]].isna().any().any():
        raise RuntimeError("Kết quả thiếu nhãn hoặc định danh mô hình.")
    return result


def predict_validated(frame, mode, digest, source):
    try:
        missing = int(frame[list(FEATURE_COLS)].isna().sum().sum())
        if missing:
            st.caption(f"{missing} ô thiếu sẽ được điền bằng median đã học từ Train.")
        with st.spinner("Đang phân tích bằng PipelineModel RF_B đã lưu…"):
            predictor = cached_predictor(str(ROOT))
            st.session_state["demo_model_loaded"] = True
            result = check_result(predictor.predict(frame), len(frame))
        stored = {"frame": result, "mode": mode, "input_digest": digest, "source_label": source}
        st.session_state[f"demo_{mode}_result"] = stored
        st.session_state["demo_latest_result"] = stored
        st.success(f"Đã phân tích {count(len(result))} tài khoản", icon=":material/check_circle:")
    except (ValueError, TypeError, OverflowError) as exc:
        clear_results()
        input_error(exc)
    except Exception as exc:
        clear_results()
        st.error("Không thể hoàn tất dự đoán. Chưa có kết quả mới được tạo.", icon=":material/error:")
        with st.expander("Chi tiết lỗi mô hình hoặc môi trường"):
            st.exception(exc)


def metric_card(label, value, key, help_text):
    with st.container(key="dashboard_kpi_" + key, border=False):
        st.metric(label, value, help=help_text)


def confusion_chart(summary, key):
    matrix = summary["confusion"]
    rows = [{"Nhãn thật": actual, "Dự đoán": predicted, "Tài khoản": matrix[i][j]}
            for i, actual in enumerate(("Thật (0)", "Giả (1)"))
            for j, predicted in enumerate(("Thật (0)", "Giả (1)"))]
    chart = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("Dự đoán:N", sort=["Thật (0)", "Giả (1)"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Nhãn thật:N", sort=["Thật (0)", "Giả (1)"]),
        tooltip=["Nhãn thật:N", "Dự đoán:N", "Tài khoản:Q"])
    rect = chart.mark_rect(cornerRadius=8).encode(color=alt.Color("Tài khoản:Q", scale=alt.Scale(scheme="tealblues"), legend=None))
    text = chart.mark_text(fontSize=22, fontWeight=700).encode(
        text=alt.Text("Tài khoản:Q", format=","), color=alt.condition(alt.datum["Tài khoản"] > 900, alt.value("#FFFFFF"), alt.value("#092438")))
    st.altair_chart((rect + text).properties(height=240), width="stretch", key=key,
                   alt="Confusion matrix RF_B: TN 210, FP 7, FN 9, TP 1814 trên Test đã khóa")


def comparison_chart(summary, metric, key):
    names = {"cv_f1_fake": "CV F1_fake", "accuracy": "Test Accuracy", "f1_fake": "Test F1_fake", "auc": "Test ROC-AUC"}
    chart = alt.Chart(summary["comparison"]).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X(f"{metric}:Q", title=names[metric], scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        y=alt.Y("experiment:N", title=None, sort=summary["comparison"].experiment.tolist()),
        color=alt.Color("feature_set:N", title="Bộ đặc trưng", scale=alt.Scale(domain=["A", "B"], range=["#67E8F9", "#A78BFA"])),
        tooltip=[alt.Tooltip("experiment:N", title="Thí nghiệm"), alt.Tooltip(f"{metric}:Q", title=names[metric], format=".4%")])
    st.altair_chart(chart.properties(height=240), width="stretch", key=key,
                   alt=f"So sánh {names[metric]} của sáu thí nghiệm M4 chính thức")


def render_overview(summary):
    with st.container(key="dashboard_hero", border=False):
        st.badge("CYBERSECURITY ANALYTICS · M4", icon=":material/shield:", color="blue")
        st.title("HỆ THỐNG PHÁT HIỆN TÀI KHOẢN GIẢ")
        st.markdown("Phân tích dấu hiệu từ hồ sơ và hành vi mạng xã hội bằng **Big Data & Machine Learning**. "
                    "Demo suy luận cục bộ với Random Forest đã được chọn bằng CrossValidator.")
        st.caption("Fake Account Detection in Social Networks · Đồ án Big Data · TV2")
    cols = st.columns(4, gap="medium")
    cards = [("Tài khoản M4", count(summary["counts"]["accounts"]), "accounts", "Cùng tập ID chính thức giữa CSV, bộ A và bộ B."),
             ("Đặc trưng bộ B", str(summary["counts"]["features_B"]), "features", "12 đặc trưng hồ sơ và 8 đặc trưng hành vi."),
             ("Test Accuracy", percent(summary["metrics"]["accuracy"]), "accuracy", "Tỷ lệ dự đoán đúng trên Test đã khóa."),
             ("Test F1_fake", percent(summary["metrics"]["f1_fake"]), "f1", "F1 của lớp tài khoản giả, label=1.")]
    for col, card in zip(cols, cards):
        with col:
            metric_card(*card)
    left, right = st.columns([1.5, 1], gap="medium")
    with left, st.container(key="panel_model_intro", border=False):
        st.subheader("Random Forest · RF_B", icon=":material/account_tree:")
        st.markdown(f"**{summary['params']['numTrees']} cây quyết định** · maxDepth **{summary['params']['maxDepth']}** · 20 đặc trưng")
        st.caption("Mô hình chính được chọn bằng F1_fake của CV 3-fold trên Train, trước khi đánh giá Test.")
        a, b, c = st.columns(3)
        a.metric("Precision_fake", percent(summary["metrics"]["precision_fake"]))
        b.metric("Recall_fake", percent(summary["metrics"]["recall_fake"]))
        c.metric("ROC-AUC", percent(summary["metrics"]["auc"]))
        st.button("Phân tích tài khoản", icon=":material/person_search:", type="primary", width="stretch",
                  key="dashboard_start", on_click=lambda: st.session_state.update(demo_page="Dự đoán tài khoản"))
    with right, st.container(key="panel_protocol", border=False):
        st.subheader("Dữ liệu và quy trình", icon=":material/verified:")
        st.markdown(f"**{count(summary['counts']['train'])} Train** / **{count(summary['counts']['test'])} Test**")
        st.caption("Phân tầng theo group · seed 42 · dùng nguyên danh sách ID đã khóa.")
        st.markdown("Median Imputer → VectorAssembler → Random Forest")
        st.caption("Đầu vào: đặc trưng đã xử lý. Chưa hỗ trợ thu thập dữ liệu trực tiếp từ URL tài khoản.")
    left, right = st.columns([1.4, 1], gap="medium")
    with left, st.container(key="panel_overview_comparison", border=False):
        st.subheader("Sáu thí nghiệm · CV trên Train")
        comparison_chart(summary, "cv_f1_fake", "overview_comparison")
    with right, st.container(key="panel_overview_confusion", border=False):
        st.subheader("Confusion matrix · RF_B")
        confusion_chart(summary, "overview_confusion")
    st.caption(f"Nguồn đã xác minh SHA-256: {summary['source_paths']['results_csv']} · run {summary['run_id']}")


def render_csv_tab():
    with st.container(key="panel_csv_input", border=False):
        st.subheader("Tải đặc trưng, nhận phân tích", icon=":material/upload_file:")
        st.caption("CSV UTF-8 · đủ 20 đặc trưng · tối đa 10.000 tài khoản/lần. Có thể kèm id, group, label để định danh.")
        st.download_button("Tải CSV mẫu — chỉ có header", (",".join(FEATURE_COLS) + "\n").encode("utf-8-sig"),
                           "header_20_dac_trung.csv", "text/csv", key="demo_download_headers", icon=":material/download:")
        with st.form("demo_csv_form"):
            uploaded = st.file_uploader("CSV đặc trưng bộ B đã xử lý", type=["csv"], key="demo_csv_upload")
            submitted = st.form_submit_button("Phân tích tài khoản", key="demo_predict_csv", type="primary",
                                             icon=":material/search:", width="stretch")
        payload = uploaded.getvalue() if uploaded is not None else None
        digest = hashlib.sha256(payload).hexdigest() if payload is not None else None
        previous = st.session_state.get("demo_csv_result")
        if payload is not None and previous is not None and previous["input_digest"] != digest:
            clear_results()
        if submitted:
            clear_results()
            if payload is None:
                input_error(ValueError("Hãy chọn file CSV trước khi phân tích."))
            else:
                try:
                    frame = validate_features(read_feature_csv(BytesIO(payload)))
                except (ValueError, TypeError, OverflowError, UnicodeError) as exc:
                    input_error(exc)
                else:
                    predict_validated(frame, "csv", digest, f"CSV: {uploaded.name}")
        with st.expander("Xem 20 đặc trưng và quy tắc dữ liệu", icon=":material/data_object:"):
            st.dataframe(pd.DataFrame({"Đặc trưng": FEATURE_COLS, "Ý nghĩa": [FEATURE_LABELS[c] for c in FEATURE_COLS]}),
                         hide_index=True, alt="Danh sách 20 đặc trưng bộ B và ý nghĩa")
            st.caption("Không bỏ cột. Ô thiếu sẽ được Imputer đã lưu xử lý; cờ std_tweet_len_missing phải khớp ô std_tweet_len.")


def render_manual_tab():
    with st.container(key="panel_manual_input", border=False):
        st.subheader("Hồ sơ phân tích một tài khoản", icon=":material/manage_accounts:")
        st.caption("Nhập đặc trưng thực tế theo hợp đồng. Dùng dấu chấm thập phân; để trống nếu thiếu giá trị.")
        raw = {}
        groups = [("Thông tin hồ sơ tài khoản", ["has_description", "description_len", "has_url", "screen_name_len", "digits_in_name", "default_profile_image"]),
                  ("Thông tin người theo dõi", ["followers_count", "friends_count", "follower_friend_ratio", "listed_count"]),
                  ("Đặc trưng hành vi tweet", ["statuses_count", "favourites_count", *FEATURE_COLS[12:-1]])]
        with st.form("demo_manual_form"):
            for title, columns in groups:
                st.markdown("**" + title + "**")
                grid = st.columns(3, gap="medium")
                for i, name in enumerate(columns):
                    with grid[i % 3]:
                        raw[name] = st.text_input(FEATURE_LABELS[name], key="feature_" + name,
                                                 persist_state="session", help=f"{name} · {FEATURE_LABELS[name]}")
            st.caption("std_tweet_len_missing được tự tính: 1 nếu độ lệch chuẩn để trống, 0 nếu có giá trị.")
            submitted = st.form_submit_button("Phân tích tài khoản", key="demo_predict_manual", type="primary",
                                             width="stretch", icon=":material/search:")
        if submitted:
            clear_results()
            try:
                frame = parse_manual(raw)
            except (ValueError, TypeError, OverflowError) as exc:
                input_error(exc)
            else:
                digest = hashlib.sha256(repr(tuple(raw.items())).encode()).hexdigest()
                predict_validated(frame, "manual", digest, "Đặc trưng nhập thủ công")


def result_card(frame):
    if len(frame) != 1:
        return
    row = frame.iloc[0]
    fake = int(row.prediction) == 1
    with st.container(key="result_fake" if fake else "result_real", border=False):
        st.caption("KẾT QUẢ PHÂN TÍCH TÀI KHOẢN")
        st.header("TÀI KHOẢN GIẢ" if fake else "TÀI KHOẢN THẬT",
                  icon=":material/gpp_maybe:" if fake else ":material/verified_user:")
        a, b = st.columns(2)
        a.metric("Điểm dự đoán lớp giả", percent(row.probability_fake))
        b.metric("Điểm dự đoán lớp thật", percent(row.probability_real))
        st.caption(UNCALIBRATED_NOTE)


def render_prediction():
    st.title("Dự đoán tài khoản", icon=":material/person_search:")
    st.caption("Đặc trưng được xử lý hoàn toàn trên máy này bằng PipelineModel RF_B đã lưu.")
    csv_tab, manual_tab = st.tabs(["Upload CSV", "Nhập thủ công"])
    with csv_tab:
        render_csv_tab()
    with manual_tab:
        render_manual_tab()
    latest = st.session_state.get("demo_latest_result")
    if latest is not None:
        result_card(latest["frame"])
        st.caption(f"Lần phân tích gần nhất · {latest['source_label']} · {count(len(latest['frame']))} tài khoản. Xem bộ lọc và tải CSV tại Phân tích kết quả.")


def render_analysis():
    st.title("Phân tích kết quả", icon=":material/analytics:")
    latest = st.session_state.get("demo_latest_result")
    if latest is None:
        with st.container(key="result_empty", border=False):
            st.subheader("Chưa có kết quả dự đoán")
            st.info("Mở Dự đoán tài khoản và gửi đặc trưng hợp lệ để bắt đầu.", icon=":material/person_search:")
        return
    frame = latest["frame"]
    st.caption(f"{latest['source_label']} · mô hình RF_B · run {frame.iloc[0].model_run_id}")
    result_card(frame)
    cols = st.columns(3)
    for col, label, value, key in zip(cols, ("Tổng tài khoản", "Dự đoán thật", "Dự đoán giả"),
                                      (len(frame), int((frame.prediction == 0).sum()), int((frame.prediction == 1).sum())),
                                      ("result_total", "result_real", "result_fake")):
        with col:
            metric_card(label, count(value), key, "Thống kê toàn bộ phiên dự đoán gần nhất.")
    with st.container(key="panel_distribution", border=False):
        st.subheader("Phân bố kết quả dự đoán")
        distribution = pd.DataFrame({"Nhãn": ["Tài khoản thật", "Tài khoản giả"],
                                     "Tài khoản": [int((frame.prediction == 0).sum()), int((frame.prediction == 1).sum())]})
        chart = alt.Chart(distribution).mark_bar(cornerRadiusEnd=6).encode(
            x=alt.X("Tài khoản:Q", axis=alt.Axis(tickMinStep=1)), y=alt.Y("Nhãn:N", title=None),
            color=alt.Color("Nhãn:N", scale=alt.Scale(domain=["Tài khoản thật", "Tài khoản giả"], range=["#6EE7B7", "#FDA4AF"]), legend=None),
            tooltip=["Nhãn:N", "Tài khoản:Q"]).properties(height=130)
        st.altair_chart(chart, key="demo_distribution", alt="Phân bố nhãn thật và giả của phiên dự đoán đang hiển thị")
    with st.container(key="panel_results", border=False):
        st.subheader("Chi tiết tài khoản", icon=":material/table_chart:")
        left, right = st.columns([1, 1], vertical_alignment="bottom")
        with left:
            label = st.segmented_control("Lọc kết quả", ["Tất cả", "Tài khoản thật", "Tài khoản giả"],
                                         default="Tất cả", key="demo_result_label", persist_state="session")
        with right:
            query = st.text_input("Tìm ID tài khoản", key="demo_result_search", placeholder="Nhập một phần ID", persist_state="session")
        filtered = frame.copy()
        if label in ("Tài khoản thật", "Tài khoản giả"):
            filtered = filtered.loc[filtered.prediction == (1 if label == "Tài khoản giả" else 0)]
        if query.strip():
            filtered = filtered.loc[filtered.id.astype(str).str.contains(query.strip(), regex=False)] if "id" in filtered else filtered.iloc[:0]
        filtered = filtered.reset_index(drop=True)
        st.caption(f"Hiển thị {count(len(filtered))} / {count(len(frame))} tài khoản · CSV tải xuống khớp bộ lọc hiện tại.")
        st.dataframe(filtered.rename(columns=OUTPUT_LABELS), key="demo_results_table", hide_index=True, width="stretch",
                     column_config={OUTPUT_LABELS["probability_fake"]: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                    OUTPUT_LABELS["model_run_id"]: None}, alt="Bảng kết quả dự đoán sau khi lọc theo nhãn và ID")
        st.download_button("Tải CSV kết quả đã lọc", filtered.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_da_loc.csv", "text/csv", key="demo_download_filtered", icon=":material/download:", disabled=filtered.empty)
        st.caption(UNCALIBRATED_NOTE)


def render_model(summary):
    st.title("Thông tin mô hình", icon=":material/account_tree:")
    st.caption("Số liệu từ phiên M4 chính thức, không dùng kết quả chạy nháp M2/M3 hoặc dữ liệu demo.")
    with st.container(key="panel_model_details", border=False):
        st.subheader("Random Forest trên bộ B · RF_B")
        a, b, c = st.columns(3)
        a.metric("Số cây", summary["params"]["numTrees"])
        b.metric("maxDepth", summary["params"]["maxDepth"])
        c.metric("CV F1_fake trên Train", percent(summary["cv_f1_fake"]))
        st.markdown("**Quy trình:** split 80/20 phân tầng theo group, seed 42 → CV 3-fold trên Train → "
                    "khóa đủ sáu mô hình và lưu/tải xác minh → đánh giá một lần trên Test đã khóa.")
        st.caption("Class weight tính từ Train. Median Imputer được fit trong từng Pipeline CV; chỉ Logistic Regression sử dụng StandardScaler. "
                   "id, group, label, cv_fold và trọng số lớp không vào vector.")
    left, right = st.columns([1.4, 1])
    with left, st.container(key="panel_model_comparison", border=False):
        metric = st.selectbox("Chỉ số so sánh sáu thí nghiệm", ["cv_f1_fake", "f1_fake", "accuracy", "auc"],
                             format_func=lambda value: {"cv_f1_fake": "CV F1_fake (chọn mô hình)", "f1_fake": "Test F1_fake", "accuracy": "Test Accuracy", "auc": "Test ROC-AUC"}[value], key="demo_comparison_metric")
        comparison_chart(summary, metric, "model_comparison")
    with right, st.container(key="panel_model_confusion", border=False):
        st.subheader("Confusion matrix RF_B")
        confusion_chart(summary, "model_confusion")
    with st.expander("Bảng kết quả chính thức và tham số", expanded=False):
        st.dataframe(summary["comparison"], hide_index=True, alt="Đầy đủ kết quả sáu thí nghiệm từ results.csv và JSON CV")
        st.json(summary["params"])
    definitions = {"Accuracy": "Tỷ lệ tổng tài khoản được dự đoán đúng.",
                   "Precision_fake": "Trong các tài khoản dự đoán giả, tỷ lệ tài khoản giả thực tế.",
                   "Recall_fake": "Trong các tài khoản giả thực tế, tỷ lệ được mô hình phát hiện.",
                   "F1_fake": "Trung bình điều hòa của Precision_fake và Recall_fake; label=1 là lớp dương.",
                   "ROC-AUC": "Khả năng xếp hạng phân biệt hai lớp trên các ngưỡng; số liệu chính thức dùng rawPrediction."}
    with st.container(key="panel_metric_glossary", border=False):
        st.subheader("Hiểu đúng các chỉ số")
        for name, meaning in definitions.items():
            st.markdown(f"**{name}** — {meaning}")
    with st.expander("Nguồn artifact đã xác minh SHA-256", icon=":material/verified:"):
        st.code("\n".join(summary["source_paths"].values()), language=None)
        st.caption(f"{summary['verification']['official_files']} checksum bàn giao · {summary['verification']['native_model_files']} file model · dữ liệu và model giữ nguyên.")


st.set_page_config(page_title="Fake Account Detection | Cybersecurity Analytics", page_icon=":material/shield:", layout="wide")
st.html(Path(__file__).with_name("dashboard.css"))
st.session_state.setdefault("demo_page", PAGES[0])
st.session_state.setdefault("demo_model_loaded", False)
with st.sidebar:
    with st.container(key="dashboard_sidebar_brand", border=False):
        st.markdown("### :material/shield: Fake Account Detection")
        st.caption("CYBERSECURITY ANALYTICS")
    page = st.radio("Điều hướng", PAGES, key="demo_page", label_visibility="collapsed",
                    format_func=lambda name: f":material/{PAGE_ICONS[PAGES.index(name)]}: {name}")
    status_slot = st.empty()
    st.caption("RF_B · M4 chính thức\n\n50 cây · maxDepth 10\n\nPySpark MLlib · xử lý cục bộ")
    st.caption("Big Data · Fake Account Detection\n\nThành viên 2")
try:
    summary = official_summary(str(ROOT), summary_signature(ROOT))
except Exception as exc:
    status_slot.error("Artifact chưa được xác minh", icon=":material/error:")
    st.error(str(exc), title="Không thể hiển thị số liệu chính thức")
    st.stop()
with st.container(key="dashboard_shell", border=False):
    if page == "Tổng quan":
        render_overview(summary)
    elif page == "Dự đoán tài khoản":
        render_prediction()
    elif page == "Phân tích kết quả":
        render_analysis()
    else:
        render_model(summary)
if st.session_state["demo_model_loaded"]:
    status_slot.success("Mô hình đã tải · RF_B", icon=":material/check_circle:")
else:
    status_slot.info("RF_B sẵn sàng · chưa tải vào Spark", icon=":material/verified_user:")
