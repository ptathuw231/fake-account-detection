import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import re
import time

import numpy as np
import pandas as pd
import streamlit as st
from pyspark.ml import PipelineModel
from pyspark.sql.types import DoubleType, LongType, StructField, StructType
import config
from src.spark_session import get_spark

OUT = Path(__file__).resolve().parent         # thư mục chứa demo (tên gì cũng được)
sys.path.insert(0, str(OUT))
import tv2_nguon as T                        # đọc mô hình + kết quả chính thức (chỉ đọc)

EDA = config.FIGURES if (config.FIGURES / "EDA_so_tai_khoan.png").exists() else OUT / "figures_eda"  # 6 hình EDA (phần dữ liệu)
FIG = OUT / "figures_tv2"                    # 7 hình KQ_* vẽ từ mô hình đã lưu (ve_hinh_tv2.py)

st.set_page_config(page_title="Fake Account Detection – Phát hiện tài khoản giả", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")


def html(s):
    """Hiện một đoạn HTML (bỏ thụt đầu dòng để Markdown không hiểu nhầm thành code)."""
    st.markdown(" ".join(dong.strip() for dong in s.splitlines()), unsafe_allow_html=True)


# ====================== GIAO DIỆN (CSS) ======================
html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');
:root { --nen:#0b1020; --the:#121a2f; --vien:rgba(148,163,184,.14); --chu:#e2e8f0; --mo:#94a3b8;
        --tim:#8b5cf6; --xanh:#22d3ee; --do:#f43f5e; --la:#10b981; }
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3
  { font-family:'Be Vietnam Pro', sans-serif !important; }
.stApp { background: radial-gradient(1100px 520px at 0% -10%, rgba(139,92,246,.22), transparent 60%),
                     radial-gradient(900px 480px at 100% 0%, rgba(34,211,238,.13), transparent 60%), var(--nen); }
.block-container { padding: 1.6rem 3rem 3rem 3rem !important; max-width: 100% !important; }
header[data-testid="stHeader"] { background: transparent; }
.stAppDeployButton, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stToolbarActions"], #MainMenu, footer { display: none !important; }
/* không cho thu gọn thanh bên (tránh lỡ tay khi trình bày) */
[data-testid="stSidebarCollapseButton"] { display: none !important; }
/* nút mở lại thanh bên khi lỡ thu gọn: luôn hiện rõ */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {
  display:flex !important; visibility:visible !important; opacity:1 !important; z-index:1000;
  background: rgba(139,92,246,.25); border-radius:10px; color:white; }
@keyframes len { from { opacity:0; transform: translateY(14px); } to { opacity:1; transform:none; } }
@keyframes sang { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }
@keyframes cung { from { stroke-dasharray: 0 283; } }
@keyframes nhay { 0%,100% { opacity:1; } 50% { opacity:.35; } }

section[data-testid="stSidebar"] { background: #0e1529; border-right: 1px solid var(--vien); }
.logo { display:flex; align-items:center; gap:12px; margin: 4px 0 22px 0; }
.logo .o { width:42px; height:42px; border-radius:12px; display:grid; place-items:center;
           background: linear-gradient(135deg, var(--tim), var(--xanh)); box-shadow: 0 8px 20px rgba(139,92,246,.35); }
.logo b { font-size:1.15rem; color:white; letter-spacing:.3px; } .logo span { display:block; font-size:.75rem; color:var(--mo); }
.nhan { font-size:.72rem; letter-spacing:1.4px; text-transform:uppercase; color:var(--mo); margin: 18px 0 8px 0; font-weight:600; }
.hop { background: var(--the); border:1px solid var(--vien); border-radius:14px; padding:14px 16px; margin-top:10px; }
.hop .dong { display:flex; justify-content:space-between; font-size:.86rem; padding:5px 0; color:var(--mo); }
.hop .dong b { color: var(--chu); font-weight:600; }
.the-nho { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.75rem; font-weight:700; }
.the-nho.gia { background: rgba(244,63,94,.15); color:#fb7185; } .the-nho.an { background: rgba(148,163,184,.14); color: var(--mo); } .the-nho.that { background: rgba(16,185,129,.15); color:#34d399; }

.hero { position:relative; border-radius:24px; padding:30px 34px; margin-bottom:22px; overflow:hidden;
        background: linear-gradient(135deg, rgba(139,92,246,.20), rgba(34,211,238,.08)), var(--the);
        border:1px solid rgba(139,92,246,.35); animation: len .6s ease;
        display:grid; grid-template-columns: 1.6fr 1fr; gap: 28px; align-items:center; }
.hero .tag { display:inline-flex; align-items:center; gap:8px; font-size:.78rem; color:#c4b5fd; font-weight:600;
             background: rgba(139,92,246,.14); border:1px solid rgba(139,92,246,.35); padding:5px 12px; border-radius:999px; }
.hero .tag i { width:8px; height:8px; border-radius:50%; background: var(--la); animation: nhay 1.6s infinite; }
.hero h1 { font-size:clamp(1.7rem, 2.3vw, 2.35rem); line-height:1.2; font-weight:800; margin:14px 0 8px 0; padding:0;
           background: linear-gradient(90deg, #ffffff, #c4b5fd, #67e8f9, #ffffff); background-size:200% auto;
           -webkit-background-clip:text; background-clip:text; color:transparent; animation: sang 6s linear infinite; }
.hero p { color: var(--mo); margin:0; font-size:.98rem; }
.chiso { display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; }
.chiso div { background: rgba(11,16,32,.55); border:1px solid var(--vien); border-radius:16px; padding:14px; text-align:center; }
.chiso b { display:block; font-size:1.45rem; font-weight:800; color:white; }
.chiso span { font-size:.75rem; color: var(--mo); }

.stTabs [role="tablist"] { gap:6px; background: var(--the); border:1px solid var(--vien) !important;
        padding:6px; border-radius:14px; width: fit-content; box-shadow:none !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs [role="tablist"]::after, .stTabs [role="tab"]::after { display:none !important; content:none !important; }
.stTabs [role="tab"] { height:40px; padding: 0 20px !important; border-radius:10px !important;
        background: transparent; border:none !important; margin:0 !important; transition: background .2s; }
.stTabs [role="tab"]:focus, .stTabs [role="tab"]:focus-visible { outline:none !important; box-shadow:none; }
.stTabs [role="tab"]:hover { background: rgba(139,92,246,.12); }
.stTabs [role="tab"] p { color: var(--mo); font-weight:600; font-size:.92rem; }
.stTabs [role="tab"][aria-selected="true"] { background: linear-gradient(135deg, var(--tim), #6366f1) !important;
        box-shadow: 0 6px 16px rgba(139,92,246,.35); }
.stTabs [role="tab"][aria-selected="true"] p { color: white !important; }
.stTabs [data-baseweb="tab-panel"], .stTabs [role="tabpanel"] { padding-top: 18px; }

div[data-testid="stForm"] { background: var(--the); border:1px solid var(--vien) !important; border-radius:20px;
        padding: 24px 26px 18px 26px; animation: len .5s ease; }
.khoi { display:flex; align-items:center; gap:10px; margin: 0 0 14px 0; }
.khoi .icon { width:34px; height:34px; border-radius:10px; display:grid; place-items:center; font-size:1rem; }
.khoi b { color:white; font-size:1rem; } .khoi span { display:block; color:var(--mo); font-size:.75rem; }
div[data-testid="stFormSubmitButton"] button { width:100%; height:48px; border:none; border-radius:14px; font-weight:700;
        background: linear-gradient(135deg, var(--tim), #6366f1 50%, var(--xanh)); color:white;
        box-shadow: 0 10px 24px rgba(139,92,246,.35); transition: transform .15s, box-shadow .15s; }
div[data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); color:white;
        box-shadow: 0 14px 30px rgba(139,92,246,.5); }

.ketqua { background: var(--the); border:1px solid var(--vien); border-radius:20px; padding:24px; text-align:center;
          animation: len .5s ease; min-height: 470px; display:flex; flex-direction:column; justify-content:center; }
.ketqua.gia { border-color: rgba(244,63,94,.5); box-shadow: 0 20px 50px rgba(244,63,94,.18); }
.ketqua.that { border-color: rgba(16,185,129,.5); box-shadow: 0 20px 50px rgba(16,185,129,.18); }
.ketqua .tieu { font-size:.75rem; letter-spacing:1.4px; text-transform:uppercase; color:var(--mo); font-weight:600; }
.ketqua svg .gtri { animation: cung 1.2s ease-out; }
.ketqua .lon { font-size:1.7rem; font-weight:800; margin: 6px 0 4px 0; }
.ketqua.gia .lon { color:#fb7185; } .ketqua.that .lon { color:#34d399; }
.ketqua .phu { color: var(--mo); font-size:.88rem; }
.sosanh { margin-top:16px; border-radius:12px; padding:10px 14px; font-size:.88rem; font-weight:600; }
.sosanh.dung { background: rgba(16,185,129,.12); color:#34d399; } .sosanh.sai { background: rgba(244,63,94,.12); color:#fb7185; }
.cho { color: var(--mo); } .cho .vong { width:88px; height:88px; margin: 0 auto 16px auto; border-radius:50%;
       border:2px dashed rgba(139,92,246,.5); display:grid; place-items:center; font-size:2rem; }

.kpi { background: var(--the); border:1px solid var(--vien); border-radius:18px; padding:18px 20px; animation: len .5s ease; }
.kpi span { color: var(--mo); font-size:.8rem; } .kpi b { display:block; font-size:1.9rem; font-weight:800; color:white; margin-top:4px; }
.kpi i { font-style:normal; font-size:.78rem; color:#34d399; }
.muc { color:white; font-weight:700; font-size:1.1rem; margin: 26px 0 10px 0; }
.gtg { display:grid; grid-template-columns: repeat(3, 1fr); gap:16px; align-items:stretch; }
.gt { background: var(--the); border:1px solid var(--vien); border-radius:18px; padding:20px 22px; height:100%; }
[data-testid="stBaseButton-primary"], button[kind="primary"] { border:none !important; border-radius:14px !important;
        background: linear-gradient(135deg, var(--tim), #6366f1 50%, var(--xanh)) !important; color:white !important;
        font-weight:700 !important; padding: 10px 26px !important; box-shadow: 0 10px 24px rgba(139,92,246,.35); }

.giai { background: var(--the); border:1px solid var(--vien); border-radius:20px; padding:22px 26px; margin-top:22px;
        animation: len .6s ease; }
.giai .dau { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:14px; }
.giai .dau b { color:white; font-size:1.05rem; } .giai .dau span { color:var(--mo); font-size:.8rem; }
.chu-giai { display:flex; gap:16px; font-size:.78rem; color:var(--mo); }
.chu-giai i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:-1px; }
.gx { display:grid; grid-template-columns: 1.25fr 2.4fr .8fr; gap:18px; align-items:center; padding:11px 0;
      border-top:1px solid var(--vien); }
.gx-ten { color: var(--chu); font-size:.9rem; font-weight:600; }
.gx-ten span { display:block; color: var(--mo); font-size:.76rem; font-weight:400; margin-top:2px; }
.gx-track { position:relative; height:10px; border-radius:999px;
            background: rgba(148,163,184,.16); }
.gx-track .m0, .gx-track .m1 { position:absolute; top:-5px; width:4px; height:20px; border-radius:3px; transform:translateX(-50%); }
.gx-track .m0 { background:#34d399; } .gx-track .m1 { background:#fb7185; }
.gx-truc { display:flex; align-items:center; gap:10px; }
.gx-truc small { color: var(--mo); font-size:.7rem; white-space:nowrap; }
.gx-truc .gx-track { flex:1; }
.gx-track b { position:absolute; top:50%; width:16px; height:16px; border-radius:50%; background:white;
              transform:translate(-50%,-50%); box-shadow: 0 0 0 4px rgba(255,255,255,.15), 0 0 16px rgba(255,255,255,.5);
              animation: truot .9s ease-out; }
@keyframes truot { from { left:50%; opacity:0; } }
.gx-kl { font-size:.78rem; font-weight:700; text-align:center; padding:5px 8px; border-radius:999px; }
.gx-kl.that { background: rgba(16,185,129,.14); color:#34d399; } .gx-kl.gia { background: rgba(244,63,94,.14); color:#fb7185; }
.gx-kl.giua { background: rgba(148,163,184,.12); color: var(--mo); }

.cm { display:grid; grid-template-columns: 110px 1fr 1fr; gap:8px; max-width:520px; }
.cm div { border-radius:14px; padding:16px 10px; text-align:center; font-size:.8rem; color:var(--mo); }
.cm .h { padding:6px; font-weight:600; } .cm .h.trai { text-align:right; align-self:center; }
.cm b { display:block; font-size:1.6rem; font-weight:800; color:white; }
.cm .dung { background: rgba(16,185,129,.16); border:1px solid rgba(16,185,129,.35); }
.cm .sai { background: rgba(244,63,94,.12); border:1px solid rgba(244,63,94,.30); }

.qt { display:grid; grid-template-columns: repeat(6, 1fr); gap:22px; margin-top:6px; }
.buoc { display:flex; flex-direction:column; position:relative; background: var(--the); border:1px solid var(--vien); border-radius:18px; padding:18px 16px;
        opacity:0; animation: len .5s ease forwards; }
.buoc:not(:last-child)::after { content:"➜"; position:absolute; right:-19px; top:42%; color:#a78bfa; font-size:1rem; }
.buoc .so { width:30px; height:30px; border-radius:50%; display:grid; place-items:center; font-weight:800; color:white;
            font-size:.85rem; background: linear-gradient(135deg, var(--tim), var(--xanh)); margin-bottom:10px; }
.buoc b { color:white; font-size:.95rem; display:block; margin-bottom:6px; }
.buoc p { color: var(--mo); font-size:.8rem; margin:0 0 12px 0; line-height:1.45; }
.buoc .con { align-self:flex-start; margin-top:auto; padding-top:0; display:inline-block; font-size:.72rem; font-weight:700; color:#c4b5fd;
             background: rgba(139,92,246,.14); border-radius:999px; padding:3px 9px; }
.chip { display:inline-block; margin:4px 6px 4px 0; padding:6px 12px; border-radius:999px; font-size:.8rem; color:var(--chu);
        background: var(--the); border:1px solid var(--vien); }
.ghim { position:absolute; top:-7px; width:0; height:0; transform:translateX(-50%);
        border-left:7px solid transparent; border-right:7px solid transparent; border-top:10px solid white;
        filter: drop-shadow(0 0 6px rgba(255,255,255,.6)); animation: truot .9s ease-out; }
.ghim::after { content:""; position:absolute; left:-1px; top:-1px; width:2px; height:22px; background:white; }
.bangvn { width:100%; border-collapse:collapse; font-size:.86rem; color: var(--chu); background: var(--the);
          border:1px solid var(--vien); border-radius:14px; overflow:hidden; }
.bangvn th { text-align:left; color: var(--mo); font-weight:600; padding:10px 12px; border-bottom:1px solid var(--vien);
             background: rgba(148,163,184,.06); }
.bangvn td { padding:9px 12px; border-bottom:1px solid var(--vien); }
.bangvn tr:last-child td { border-bottom:none; }
.bangvn .so { text-align:right; font-variant-numeric: tabular-nums; }
.bangvn .co { color:#34d399; font-weight:600; } .bangvn .khong { color: var(--mo); }
.bangvn tr.mo td { color: var(--mo); }
.chantrang { margin-top:40px; padding-top:18px; border-top:1px solid var(--vien); color:var(--mo); font-size:.78rem;
             display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }
.nguong { margin:0 0 4px 0; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:18px !important; border-color: var(--vien) !important; background: var(--the); }
.nguong b { color:white; } .nguong span { color:var(--mo); font-size:.82rem; }
.ghichu { background: rgba(139,92,246,.08); border:1px solid rgba(139,92,246,.30); border-radius:16px; padding:16px 20px;
          color: var(--chu); font-size:.88rem; margin-top:18px; }
.gt h4 { color:white; margin:0 0 8px 0; font-size:1rem; } .gt p, .gt li { color: var(--mo); font-size:.9rem; }
/* khung kết quả bên phải tab Phân tích tài khoản dính theo khi cuộn */
div[data-testid="stColumn"]:has(.ketqua) { position: sticky; top: 72px; align-self: flex-start; }
</style>
""")

thieu = T.thieu_file()
if thieu:
    st.error("Chưa thấy mô hình và kết quả. Giải nén gói dữ liệu (link trong README) vào thư mục gốc repo "
             f"(đang tìm ở {T.TV2}) hoặc đặt biến môi trường TV2_DIR.")
    st.code("\n".join(thieu))
    st.stop()

TEN = {
    "statuses_count": "Số tweet đã đăng", "favourites_count": "Số lượt thích", "listed_count": "Số danh sách được thêm vào",
    "followers_count": "Số người theo dõi", "friends_count": "Số người đang theo dõi",
    "follower_friend_ratio": "Tỉ lệ followers / friends",
    "has_description": "Có mô tả hồ sơ", "description_len": "Độ dài mô tả (ký tự)", "has_url": "Có link trong hồ sơ",
    "screen_name_len": "Độ dài tên tài khoản", "digits_in_name": "Số chữ số trong tên",
    "default_profile_image": "Dùng ảnh đại diện mặc định",
    "avg_tweet_len": "Độ dài tweet trung bình", "std_tweet_len": "Độ lệch chuẩn độ dài tweet",
    "retweet_ratio": "Tỉ lệ retweet", "url_ratio": "Tỉ lệ tweet có link", "hashtag_ratio": "Tỉ lệ tweet có hashtag",
    "mention_ratio": "Tỉ lệ tweet nhắc tên người khác", "duplicate_ratio": "Tỉ lệ tweet trùng lặp",
    "std_tweet_len_missing": "Cờ: chỉ có 1 tweet",
}
NHOM = [
    ("📈", "rgba(139,92,246,.18)", "Hoạt động", "Mức độ đăng bài và tương tác",
     ["statuses_count", "favourites_count", "listed_count"]),
    ("🌐", "rgba(34,211,238,.18)", "Mạng lưới", "Quan hệ theo dõi",
     ["followers_count", "friends_count", "follower_friend_ratio"]),
    ("🪪", "rgba(16,185,129,.18)", "Hồ sơ", "Thông tin trang cá nhân",
     ["has_description", "description_len", "has_url", "screen_name_len", "digits_in_name", "default_profile_image"]),
    ("💬", "rgba(244,63,94,.16)", "Hành vi tweet", "Gom từ toàn bộ tweet của tài khoản",
     ["avg_tweet_len", "std_tweet_len", "retweet_ratio", "url_ratio", "hashtag_ratio", "mention_ratio", "duplicate_ratio"]),
]
GOI_Y_TRONG = None
GIAI_THICH = {
    "statuses_count": "Tổng số tweet tài khoản đã đăng (cột statuses_count trong hồ sơ).",
    "favourites_count": "Số tweet tài khoản đã bấm thích.",
    "listed_count": "Số danh sách (list) mà người khác đã thêm tài khoản này vào.",
    "followers_count": "Số người đang theo dõi tài khoản này.",
    "friends_count": "Số tài khoản mà tài khoản này đang theo dõi.",
    "follower_friend_ratio": "followers / (friends + 1). Tài khoản giả thường theo dõi nhiều nhưng ít được theo dõi lại.",
    "has_description": "Bật nếu hồ sơ có phần mô tả (bio).",
    "description_len": "Số ký tự của phần mô tả hồ sơ.",
    "has_url": "Bật nếu hồ sơ có gắn đường link.",
    "screen_name_len": "Số ký tự của tên tài khoản (@...).",
    "digits_in_name": "Số chữ số có trong tên tài khoản.",
    "default_profile_image": "Bật nếu tài khoản vẫn dùng ảnh đại diện mặc định của Twitter.",
    "avg_tweet_len": "Độ dài trung bình (số ký tự) các tweet của tài khoản.",
    "std_tweet_len": "Độ lệch chuẩn độ dài tweet. Để trống nếu tài khoản chỉ có 1 tweet (cờ 'chỉ có 1 tweet' tự bật).",
    "retweet_ratio": "Tỉ lệ tweet là retweet (bắt đầu bằng 'RT @'), từ 0 đến 1.",
    "url_ratio": "Tỉ lệ tweet có chứa đường link, từ 0 đến 1.",
    "hashtag_ratio": "Tỉ lệ tweet có hashtag (#), từ 0 đến 1.",
    "mention_ratio": "Tỉ lệ tweet có nhắc tên người khác (@), từ 0 đến 1.",
    "duplicate_ratio": "Tỉ lệ tweet trùng nội dung = 1 − số nội dung khác nhau / số tweet, từ 0 đến 1.",
}
CO = ["has_description", "has_url", "default_profile_image", "std_tweet_len_missing"]   # cột chỉ có 0/1
TI_LE = ["follower_friend_ratio", "avg_tweet_len", "std_tweet_len", "retweet_ratio", "url_ratio",
         "hashtag_ratio", "mention_ratio", "duplicate_ratio"]                              # cột có số lẻ


@st.cache_resource
def load_model():
    """Mô hình chính RF_B (50 cây, maxDepth 10) – chỉ tải, không huấn luyện lại."""
    spark = get_spark("Fake Account Detection - demo")
    model = PipelineModel.load(str(T.MODELS / "RF_B"))
    return spark, model, model.stages[0].getInputCols()


@st.cache_resource
def load_data():
    """Trung vị theo nhãn (chỉ trên train), tập test cho phân tích hàng loạt, 12 tài khoản mẫu từ test."""
    train, test = T.doc_tap(spark)
    tr = train.select("label", *cols).toPandas()
    med = tr.groupby("label")[cols].median()
    test = test.cache()
    te = test.select("id", "group", "label", *cols).toPandas()
    mau = (te.sort_values("id").groupby("group", sort=True).head(2)
             .sort_values(["label", "group"]).reset_index(drop=True))
    return med, test, len(te), mau


@st.cache_data
def ket_qua_chinh_thuc():
    return T.doc_ket_qua()


@st.cache_data
def kiem_tra_sha():
    return T.xac_minh_sha()


def fso(x, c):
    """Hiện số kiểu Việt Nam: số nguyên có dấu chấm ngăn cách, tỉ lệ có 2 chữ số thập phân."""
    if c in TI_LE:
        return f"{x:.2f}".replace(".", ",")
    return f"{int(round(x)):,}".replace(",", ".")


def du_doan_bang(pdf):
    """Dự đoán nhiều dòng bằng RF_B. Ô trống được Imputer (trung vị học trên tập train) tự điền."""
    schema = StructType([StructField("_stt", LongType(), False)] + [StructField(c, DoubleType(), True) for c in cols])
    dong = [(i,) + tuple(None if pd.isna(v) else float(v) for v in r)
            for i, r in enumerate(pdf[cols].itertuples(index=False, name=None))]
    phan = spark.sparkContext.parallelize(dong, max(1, len(dong) // 5000))   # ít dòng → 1 phân vùng, đỡ gửi mô hình nhiều lần
    out = (model.transform(spark.createDataFrame(phan, schema)).select("_stt", "prediction", "probability")
           .toPandas().sort_values("_stt"))
    return out["prediction"].astype(int).to_numpy(), out["probability"].map(lambda v: float(v[1])).to_numpy()


def vn(x, k=3):
    """Định dạng số kiểu Việt Nam: 0,995."""
    return f"{x:.{k}f}".replace(".", ",")


def n(x):
    return f"{x:,}".replace(",", ".")


def dong_ho(p, mau):
    """Đồng hồ nửa vòng tròn hiện xác suất giả (SVG)."""
    return f"""
    <svg viewBox="0 0 220 125" width="100%" style="max-width:300px;display:block;margin:6px auto 0 auto">
      <defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#10b981"/>
        <stop offset=".5" stop-color="#facc15"/><stop offset="1" stop-color="#f43f5e"/></linearGradient></defs>
      <path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="#1e293b" stroke-width="16" stroke-linecap="round"/>
      <path class="gtri" d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="url(#g)" stroke-width="16"
            stroke-linecap="round" stroke-dasharray="{p * 282.7:.1f} 283"/>
      <text x="110" y="92" text-anchor="middle" font-size="34" font-weight="800" fill="{mau}">{p:.0%}</text>
      <text x="110" y="114" text-anchor="middle" font-size="11" fill="#94a3b8">xác suất giả</text>
    </svg>"""


spark, model, cols = load_model()
med, test_sdf, n_test, sample = load_data()
quan_trong = pd.Series(model.stages[-1].featureImportances.toArray(), index=cols).sort_values(ascending=False)
results = ket_qua_chinh_thuc()
chinh = results.loc[results["cv_f1_fake"].idxmax()]          # mô hình chính: chọn theo F1 giả CV (= RF_B)
so_cay = (re.search(r"numTrees = (\d+)", chinh["tham_so"]) or [None, "?"])[1]
do_sau = (re.search(r"maxDepth = (\d+)", chinh["tham_so"]) or [None, "?"])[1]

# ====================== THANH BÊN ======================
with st.sidebar:
    html("""<div class="logo"><div class="o">🛡️</div><div><b>Fake Account Detection</b><span>Phát hiện tài khoản giả</span></div></div>""")
    html('<div class="nhan">Tài khoản mẫu</div>')
    chon = st.selectbox("Chọn tài khoản trong tập test", ["Tự nhập"] + list(sample["id"]),
                        label_visibility="collapsed")
    row = None if chon == "Tự nhập" else sample[sample["id"] == chon].iloc[0]
    if row is not None:
        o_mau = st.empty()

        def the_mau(mo=False):
            if mo:
                loai = "gia" if row["label"] == 1 else "that"
                nhan = f'<span class="the-nho {loai}">{"GIẢ" if loai == "gia" else "THẬT"}</span>'
                nhom = f'<div class="dong">Nhóm <b>{row["group"]}</b></div>'
            else:
                nhan, nhom = '<span class="the-nho an">🔒 Ẩn</span>', ""
            o_mau.markdown(" ".join(f"""<div class="hop">
                <div class="dong">ID <b>{row['id']}</b></div>
                <div class="dong">Nguồn <b>Tập test</b></div>{nhom}
                <div class="dong">Nhãn thật {nhan}</div></div>""".split()), unsafe_allow_html=True)

        the_mau(False)
    else:
        html('<div class="hop"><div class="dong">Tự nhập giá trị các đặc trưng ở khung bên phải.</div></div>')
    html('<div class="nhan">Mô hình</div>')
    html(f"""<div class="hop">
        <div class="dong">Thuật toán <b>Random Forest</b></div>
        <div class="dong">Bộ đặc trưng <b>B · 20</b></div>
        <div class="dong">Cấu hình <b>{so_cay} cây · sâu {do_sau}</b></div>
        <div class="dong">Chọn tham số <b>CV 3 fold</b></div>
        <div class="dong">Nền tảng <b>PySpark MLlib</b></div>
        </div>""")
    html('<div class="nhan">Lưu ý</div>')
    html("""<div class="hop"><div class="dong" style="display:block">Demo minh hoạ trên dữ liệu nghiên cứu
        Cresci-2017, không phải công cụ quét tài khoản X thời gian thực.</div></div>""")

# ====================== BANNER ======================
html(f"""
<div class="hero">
  <div>
    <span class="tag"><i></i>Đề tài 19 · Introduction to Big Data</span>
    <h1>Phát hiện tài khoản giả trên mạng xã hội</h1>
    <p>Phân loại tài khoản Twitter thật / giả từ đặc trưng hồ sơ và hành vi đăng bài,
       xử lý và huấn luyện trên Apache Spark.</p>
  </div>
  <div class="chiso">
    <div><b>10.197</b><span>tài khoản</span></div>
    <div><b>6,6 triệu</b><span>tweet</span></div>
    <div><b>{vn(chinh['f1_fake'])}</b><span>F1 lớp giả</span></div>
  </div>
</div>
""")

tab1, tab_lo, tab_dl, tab2, tab_qt, tab3 = st.tabs([":material/radar: Phân tích tài khoản",
                                           ":material/table_chart: Phân tích hàng loạt",
                                           ":material/database: Dữ liệu",
                                           ":material/monitoring: Kết quả mô hình",
                                           ":material/account_tree: Quy trình",
                                           ":material/info: Giới thiệu"])

# ====================== TAB 1: DỰ ĐOÁN 1 TÀI KHOẢN ======================
with tab1:
    trai, phai = st.columns([2.3, 1], gap="large")
    with trai:
        with st.form("nhap"):
            st.caption("Nhập đặc trưng của tài khoản (dấu phẩy cho số thập phân). Ô nào chưa có số liệu thì để trống, "
                       "mô hình tự điền bằng trung vị của tập train. Rê chuột vào dấu ? để xem ý nghĩa từng ô.")
            vals = {}
            loi_nhap = []
            for hang in (NHOM[:2], NHOM[2:]):
                for khung, (icon, mau, ten_khoi, mo_ta, ds) in zip(st.columns(2, gap="medium"), hang):
                    with khung:
                        html(f"""<div class="khoi"><div class="icon" style="background:{mau}">{icon}</div>
                             <div><b>{ten_khoi}</b><span>{mo_ta}</span></div></div>""")
                        for c in ds:
                            v0 = None if row is None or pd.isna(row[c]) else float(row[c])
                            if c in CO:
                                vals[c] = 1.0 if st.toggle(TEN[c], value=(v0 == 1.0), key=f"{c}_{chon}",
                                                           help=GIAI_THICH[c]) else 0.0
                            elif c in TI_LE:
                                chu = st.text_input(TEN[c], value="" if v0 is None else f"{v0:.2f}".replace(".", ","),
                                                    key=f"{c}_{chon}", help=GIAI_THICH[c], placeholder=GOI_Y_TRONG)
                                if not chu.strip():
                                    vals[c] = None                     # để trống → Imputer điền trung vị
                                    continue
                                try:
                                    vals[c] = max(float(chu.strip().replace(",", ".")), 0.0)
                                except ValueError:
                                    vals[c] = 0.0
                                    loi_nhap.append(TEN[c])
                            else:
                                so = st.number_input(TEN[c], value=v0, min_value=0.0, step=1.0, format="%.0f",
                                                     key=f"{c}_{chon}", help=GIAI_THICH[c], placeholder=GOI_Y_TRONG)
                                vals[c] = None if so is None else float(so)
            vals["std_tweet_len_missing"] = 1.0 if vals["std_tweet_len"] is None else 0.0
            ok = st.form_submit_button(":material/bolt: Phân tích tài khoản")

    with phai:
        if ok and loi_nhap:
            st.error("Các ô sau phải là số (dùng dấu phẩy, ví dụ 0,35): " + ", ".join(loi_nhap))
            ok = False
        if ok:
            with st.spinner("Mô hình đang phân tích..."):
                du, xs = du_doan_bang(pd.DataFrame([vals]))
                pred, p = int(du[0]), float(xs[0])
            loai = "gia" if pred == 1 else "that"
            mau = "#fb7185" if pred == 1 else "#34d399"
            ket_luan = "TÀI KHOẢN GIẢ" if pred == 1 else "TÀI KHOẢN THẬT"
            mo_ta = ("Hồ sơ và cách đăng tweet có nhiều dấu hiệu giống bot / tài khoản ảo." if pred == 1
                     else "Hồ sơ và cách đăng tweet giống người dùng bình thường.")
            so_sanh = ""
            if row is not None:
                the_mau(True)
                dung = (pred == int(row["label"]))
                so_sanh = (f'<div class="sosanh {"dung" if dung else "sai"}">Nhóm {row["group"]} · Nhãn thật: '
                           f'{"GIẢ" if row["label"] == 1 else "THẬT"} · Mô hình đoán {"ĐÚNG ✓" if dung else "SAI ✗"}</div>')
            html(f"""<div class="ketqua {loai}">
                <div class="tieu">Kết quả phân tích</div>
                {dong_ho(p, mau)}
                <div class="lon">{ket_luan}</div>
                <div class="phu">{mo_ta}</div>
                {so_sanh}
                </div>""")
            so_trong = sum(vals[c] is None for c in cols if c != "std_tweet_len_missing")
            if so_trong:
                st.caption(f"Có {so_trong} ô để trống, được điền bằng trung vị của tập train (đa số là tài khoản giả) "
                           "nên kết quả nghiêng về giả. Nhập đủ số để có kết quả chính xác.")
            st.toast("Phát hiện tài khoản đáng ngờ!" if pred == 1 else "Tài khoản có vẻ bình thường",
                     icon="🚨" if pred == 1 else "✅")
        else:
            html("""<div class="ketqua"><div class="cho"><div class="vong">🔍</div>
                <b style="color:white">Sẵn sàng phân tích</b><br>
                Chọn một tài khoản mẫu ở thanh bên trái hoặc tự nhập số liệu,
                rồi bấm <b style="color:#c4b5fd">Phân tích tài khoản</b>.</div></div>""")

    if ok:
        dong = []
        for c in [c for c in quan_trong.index if c not in CO and vals.get(c) is not None][:6]:
            v, m0, m1 = (float(np.log1p(max(x, 0.0))) for x in (vals[c], med.loc[0, c], med.loc[1, c]))
            lo, hi = min(v, m0, m1), max(v, m0, m1)
            pad = (hi - lo) * 0.18 or 0.5
            vt = lambda x: (x - lo + pad) / (hi - lo + 2 * pad) * 100
            d0, d1 = abs(v - m0), abs(v - m1)
            if abs(d0 - d1) < 0.05 * (abs(m0 - m1) + 1e-9):
                kl, nhan = "giua", "Ở giữa"
            elif d0 < d1:
                kl, nhan = "that", "Giống tài khoản thật"
            else:
                kl, nhan = "gia", "Giống tài khoản giả"
            dong.append(f"""<div class="gx"><div class="gx-ten">{TEN[c]}
                <span>Tài khoản này: <b style="color:white">{fso(vals[c], c)}</b> · thật {fso(med.loc[0, c], c)}
                · giả {fso(med.loc[1, c], c)} · quan trọng {quan_trong[c]:.0%}</span></div>
                <div class="gx-truc"><small>Ít</small><div class="gx-track">
                <i class="m0" style="left:{vt(m0):.1f}%"></i><i class="m1" style="left:{vt(m1):.1f}%"></i>
                <span class="ghim" style="left:{vt(v):.1f}%"></span></div><small>Nhiều</small></div>
                <div class="gx-kl {kl}">{nhan}</div></div>""")
        if not dong:
            dong.append('<div class="gx" style="display:block;color:#94a3b8">Chưa có đặc trưng nào được nhập nên '
                        'không có gì để so sánh. Nhập số liệu (hoặc chọn một tài khoản mẫu) rồi phân tích lại.</div>')
        html(f"""<div class="giai"><div class="dau"><div><b>Vì sao mô hình kết luận như vậy?</b><br>
            <span>6 đặc trưng số mà Random Forest dựa vào nhiều nhất, so với trung vị của tài khoản thật và giả
            trong tập train (thang log). Biểu đồ chỉ để xem, muốn đổi thì sửa số ở khung nhập rồi phân tích lại.</span></div>
            <div class="chu-giai"><span><i style="background:#34d399"></i>Trung vị tài khoản thật</span>
            <span><i style="background:#fb7185"></i>Trung vị tài khoản giả</span>
            <span><i style="background:white;width:3px"></i>Tài khoản này</span></div></div>
            {"".join(dong)}</div>""")
        st.caption("Phần so sánh giúp đọc kết quả dễ hơn; Random Forest thực tế kết hợp cả 20 đặc trưng qua "
                   f"{so_cay} cây quyết định.")

# ====================== TAB: PHÂN TÍCH HÀNG LOẠT ======================
with tab_lo:
    nguon = st.radio("Nguồn dữ liệu", [f"Tập test ({n(n_test)} tài khoản)", "Tải file CSV của bạn"],
                     horizontal=True, label_visibility="collapsed")
    if nguon.startswith("Tập test"):
        html(f"""<div class="ghichu" style="margin-top:0">⚡ Chạy mô hình Random Forest (bộ B) trên <b>toàn bộ {n(n_test)}
            tài khoản của tập test</b> bằng Spark – tập này mô hình chưa từng thấy khi huấn luyện.</div>""")
        st.write("")
        if st.button(f"Chạy phân tích {n(n_test)} tài khoản", type="primary", icon=":material/rocket_launch:"):
            with st.spinner("Spark đang dự đoán toàn bộ tập test..."):
                t0 = time.time()
                kq = model.transform(test_sdf).select("id", "group", "label", "prediction", "probability").toPandas()
                thoi_gian = time.time() - t0
            kq["p_gia"] = kq["probability"].apply(lambda v: float(v[1]))
            kq = kq.drop(columns=["probability", "prediction"]).astype({"label": int})
            st.session_state["lo"] = (kq, thoi_gian, "tập test")
            st.session_state["lo_id"] = st.session_state.get("lo_id", 0) + 1
    else:
        html("""<div class="ghichu" style="margin-top:0">📄 File CSV (UTF-8) có dòng tiêu đề, đủ <b>20 cột đặc trưng</b> đã xử lý
            (dấu thập phân là dấu chấm), tối đa 10.000 dòng. Có thể kèm cột <b>id</b>, <b>group</b>, <b>label</b>
            (0 = thật, 1 = giả) – nếu có label, demo tự so đúng/sai. Cột <b>std_tweet_len_missing</b> có thể bỏ, demo tự tạo.</div>""")
        st.write("")
        c1, c2 = st.columns([1, 2.2], gap="medium")
        with c1:
            st.download_button("Tải CSV mẫu (12 tài khoản test – minh hoạ định dạng)", sample[["id", "group", "label"] + cols]
                               .to_csv(index=False).encode("utf-8-sig"), file_name="mau_12_tai_khoan.csv",
                               mime="text/csv", icon=":material/download:")
        with c2:
            tep = st.file_uploader("CSV đặc trưng bộ B", type="csv", label_visibility="collapsed")
        if tep is not None and st.button("Phân tích file CSV", type="primary", icon=":material/rocket_launch:"):
            loi = None
            try:
                df = pd.read_csv(tep, dtype={"id": str}, encoding="utf-8-sig")
            except Exception as e:                                       # file hỏng / không phải CSV
                df, loi = None, f"Không đọc được file CSV ({type(e).__name__})."
            if df is not None:
                if "std_tweet_len_missing" not in df.columns and "std_tweet_len" in df.columns:
                    df["std_tweet_len_missing"] = df["std_tweet_len"].isna().astype(float)
                thieu_cot = [c for c in cols if c not in df.columns]
                if df.empty:
                    loi = "File không có dòng dữ liệu nào."
                elif len(df) > 10_000:
                    loi = "Tối đa 10.000 tài khoản mỗi lần."
                elif thieu_cot:
                    loi = "File thiếu cột: " + ", ".join(thieu_cot)
                else:
                    so = df[cols].apply(pd.to_numeric, errors="coerce")
                    hong = [c for c in cols if (so[c].isna() & df[c].notna()).any()]
                    am = [c for c in cols if (so[c] < 0).any()]
                    if hong:
                        loi = "Có ô không phải số ở cột: " + ", ".join(hong)
                    elif am:
                        loi = "Có giá trị âm ở cột: " + ", ".join(am)
            if loi:
                st.error(loi)
                st.session_state.pop("lo", None)
            else:
                with st.spinner("Spark đang dự đoán..."):
                    t0 = time.time()
                    _, xs = du_doan_bang(so)
                    thoi_gian = time.time() - t0
                kq = pd.DataFrame({"id": df["id"] if "id" in df.columns else [str(i + 1) for i in range(len(df))]})
                if "group" in df.columns:
                    kq["group"] = df["group"].astype(str)
                if "label" in df.columns and df["label"].isin([0, 1]).all():
                    kq["label"] = df["label"].astype(int)
                kq["p_gia"] = xs
                st.session_state["lo"] = (kq, thoi_gian, tep.name)
                st.session_state["lo_id"] = st.session_state.get("lo_id", 0) + 1

    if "lo" in st.session_state:
        kq, thoi_gian, ten_nguon = st.session_state["lo"]
        co_nhan = "label" in kq.columns
        with st.container(border=True):
            html("""<div class="nguong"><b>Ngưỡng kết luận GIẢ</b><br><span>Mô hình kết luận “giả” khi xác suất giả lớn hơn
                ngưỡng. Mặc định 0,5. Kéo lên thì ít báo nhầm người thật hơn nhưng dễ bỏ sót tài khoản giả, kéo xuống thì ngược lại.</span></div>""")
            nguong = st.select_slider("Ngưỡng", options=[round(i * 0.05, 2) for i in range(1, 20)], value=0.5,
                                      format_func=lambda v: vn(v, 2), label_visibility="collapsed")
        kq = kq.assign(prediction=(kq["p_gia"] > nguong).astype(int))
        so_gia = int(kq.prediction.sum())
        if co_nhan:
            tp = int(((kq.label == 1) & (kq.prediction == 1)).sum()); tn = int(((kq.label == 0) & (kq.prediction == 0)).sum())
            fp = int(((kq.label == 0) & (kq.prediction == 1)).sum()); fn = int(((kq.label == 1) & (kq.prediction == 0)).sum())
            acc = (tp + tn) / len(kq); pre = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            f1 = 2 * pre * rec / max(pre + rec, 1e-9)
            kpi = [("Thời gian Spark", f"{thoi_gian:.1f} giây".replace(".", ","), "lần chạy gần nhất · đổi ngưỡng không chạy lại"),
                   ("Số tài khoản", n(len(kq)), f"{n(int((kq.label == 0).sum()))} thật · {n(int((kq.label == 1).sum()))} giả"),
                   ("Accuracy", vn(acc), f"đúng {n(tp + tn)}/{n(len(kq))}"),
                   ("F1 lớp giả", vn(f1), f"precision {vn(pre)} · recall {vn(rec)}")]
        else:
            kpi = [("Thời gian Spark", f"{thoi_gian:.1f} giây".replace(".", ","), "lần chạy gần nhất"),
                   ("Số tài khoản", n(len(kq)), ten_nguon),
                   ("Đoán THẬT", n(len(kq) - so_gia), "theo ngưỡng đang chọn"),
                   ("Đoán GIẢ", n(so_gia), "file không có cột label nên không so đúng/sai")]
        for khung, (ten, gt, ghi) in zip(st.columns(4), kpi):
            with khung:
                html(f'<div class="kpi"><span>{ten}</span><b>{gt}</b><i>{ghi}</i></div>')

        if co_nhan:
            c1, c2 = st.columns([1, 1.3], gap="large")
            with c1:
                html('<div class="muc">Ma trận nhầm lẫn</div>')
                html(f"""<div class="cm"><div class="h"></div><div class="h">Đoán THẬT</div><div class="h">Đoán GIẢ</div>
                    <div class="h trai">Thực tế THẬT</div><div class="dung"><b>{n(tn)}</b>đúng</div>
                    <div class="sai"><b>{n(fp)}</b>báo nhầm</div>
                    <div class="h trai">Thực tế GIẢ</div><div class="sai"><b>{n(fn)}</b>bỏ sót</div>
                    <div class="dung"><b>{n(tp)}</b>bắt đúng</div></div>""")
            with c2:
                if "group" in kq.columns:
                    html('<div class="muc">Kết quả theo từng nhóm tài khoản</div>')
                    nhom = (kq.assign(dung=(kq.label == kq.prediction).astype(int))
                              .groupby("group").agg(so_tk=("id", "count"), dung=("dung", "sum")).reset_index())
                    html('<table class="bangvn"><tr><th>Nhóm</th><th class="so">Số tài khoản</th><th class="so">Đoán đúng</th>'
                         '<th class="so">Tỉ lệ đúng</th></tr>' + "".join(
                             f'<tr><td>{g}</td><td class="so">{n(a)}</td><td class="so">{n(b)}</td>'
                             f'<td class="so">{vn(b / a * 100, 1)}%</td></tr>'
                             for g, a, b in nhom.itertuples(index=False)) + '</table>')

        # Bảng chi tiết: lọc + tìm ID + tải đúng phần đang lọc
        html('<div class="muc">Chi tiết từng tài khoản</div>')
        loc_ds = ["Tất cả", "Đoán THẬT", "Đoán GIẢ"] + (["Đoán sai"] if co_nhan else [])
        c1, c2 = st.columns([1.4, 1], gap="medium")
        with c1:
            loc = st.radio("Lọc", loc_ds, horizontal=True, label_visibility="collapsed",
                           key=f"loc_{st.session_state.get('lo_id', 0)}")
        with c2:
            tim = st.text_input("Tìm ID", placeholder="🔎 Tìm theo một phần ID", label_visibility="collapsed",
                                key=f"tim_{st.session_state.get('lo_id', 0)}")
        xem = kq
        if loc == "Đoán THẬT":
            xem = xem[xem.prediction == 0]
        elif loc == "Đoán GIẢ":
            xem = xem[xem.prediction == 1]
        elif loc == "Đoán sai":
            xem = xem[xem.label != xem.prediction]
        if tim.strip():
            xem = xem[xem["id"].astype(str).str.contains(tim.strip(), regex=False)]
        xem = xem.sort_values("p_gia", ascending=False)
        bang = pd.DataFrame({"ID": xem["id"].astype(str)})
        if "group" in xem.columns:
            bang["Nhóm"] = xem["group"].values
        if co_nhan:
            bang["Nhãn thật"] = xem["label"].map({0: "THẬT", 1: "GIẢ"}).values
        bang["Mô hình đoán"] = xem["prediction"].map({0: "THẬT", 1: "GIẢ"}).values
        if co_nhan:
            bang["Kết quả"] = np.where(xem["label"].values == xem["prediction"].values, "✓ Đúng", "✗ Sai")
        bang["Xác suất giả"] = xem["p_gia"].map(lambda v: vn(v, 2)).values
        st.caption(f"Hiển thị {n(len(bang))} / {n(len(kq))} tài khoản · nguồn: {ten_nguon} · sắp theo xác suất giả giảm dần.")
        if bang.empty:
            html('<div class="ghichu" style="margin-top:4px;text-align:center">Không có tài khoản nào khớp bộ lọc '
                 'hoặc ô tìm ID.</div>')
        else:
            st.dataframe(bang, hide_index=True, height=min(38 + 35 * len(bang), 420))
        if co_nhan and ten_nguon == "tập test":
            st.caption("Ở ngưỡng 0,5 kết quả khớp ma trận nhầm lẫn chính thức của RF_B ở tab Kết quả mô hình. "
                       "Báo nhầm = tài khoản thật bị đoán là giả; bỏ sót = tài khoản giả bị đoán là thật.")
        if not bang.empty:
            st.download_button("Tải bảng đang lọc (CSV)", bang.to_csv(index=False).encode("utf-8-sig"),
                               file_name="ket_qua_loc.csv", mime="text/csv", icon=":material/download:")
    else:
        html("""<div class="ketqua" style="min-height:260px;margin-top:18px"><div class="cho"><div class="vong">🚀</div>
            <b style="color:white">Chưa chạy</b><br>Chạy trên tập test hoặc tải file CSV của bạn
            để xem ma trận nhầm lẫn, kết quả theo nhóm và từng tài khoản.</div></div>""")

# ====================== TAB: DỮ LIỆU ======================
with tab_dl:
    kpi = [("Nhóm tài khoản", "9", "1 nhóm thật · 8 nhóm giả"), ("Tài khoản gốc", "14.368", "hồ sơ đọc bằng Spark"),
           ("Tweet", "6.637.615", "khoảng 2,2 GB CSV"), ("Dùng trong thí nghiệm", "10.197", "1.083 thật · 9.114 giả")]
    for khung, (ten, gt, ghi) in zip(st.columns(4), kpi):
        with khung:
            html(f'<div class="kpi"><span>{ten}</span><b>{gt}</b><i>{ghi}</i></div>')

    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        html('<div class="muc">9 nhóm tài khoản trong Cresci-2017</div>')
        du_lieu = [("genuine_accounts", "THẬT", 3474, 2839362, 1083), ("fake_followers", "GIẢ", 3351, 196027, 3202),
                   ("social_spambots_1", "GIẢ", 991, 1610034, 991), ("social_spambots_2", "GIẢ", 3457, 428542, 3457),
                   ("social_spambots_3", "GIẢ", 464, 1418557, 464), ("traditional_spambots_1", "GIẢ", 1000, 145094, 1000),
                   ("traditional_spambots_2", "GIẢ", 100, 0, 0), ("traditional_spambots_3", "GIẢ", 403, 0, 0),
                   ("traditional_spambots_4", "GIẢ", 1128, 0, 0)]
        n = lambda x: f"{x:,}".replace(",", ".")
        dong_bang = "".join(
            f'<tr class="{"" if co else "mo"}"><td>{g}</td><td>{nh}</td><td class="so">{n(tk)}</td><td class="so">{n(tw)}</td>'
            f'<td class="so">{n(ct)}</td><td class="{"co" if co else "khong"}">{"✓ Có" if co else "✗ Không"}</td></tr>'
            for g, nh, tk, tw, ct in du_lieu for co in [ct > 0])
        html('<table class="bangvn"><tr><th>Nhóm</th><th>Nhãn</th><th class="so">Tài khoản</th><th class="so">Tweet</th>'
             '<th class="so">Tài khoản có tweet</th><th>Dùng trong thí nghiệm</th></tr>' + dong_bang + '</table>')
        st.caption("3 nhóm traditional_spambots_2/3/4 không có tweet nên không dùng trong thí nghiệm chính; "
                   "nhóm thật chỉ 1.083/3.474 tài khoản có tweet.")
    with c2:
        html('<div class="muc">Trung vị: thật so với giả (14.368 tài khoản ban đầu)</div>')
        html('<table class="bangvn"><tr><th>Đặc trưng</th><th class="so">Thật</th><th class="so">Giả</th></tr>' + "".join(
            f'<tr><td>{t}</td><td class="so">{a}</td><td class="so">{b}</td></tr>' for t, a, b in
            [("Số tweet đã đăng", "6.609", "47"), ("Số người theo dõi", "341", "12"),
             ("Số người đang theo dõi", "319", "225"), ("Số lượt thích", "1.286", "0"), ("Số danh sách", "2", "0")])
             + '</table>')
        html("""<div class="ghichu" style="margin-top:8px">Tài khoản giả đăng ít, gần như không thích bài nào và ít người
            theo dõi – khác biệt rất rõ, là một lý do mô hình đạt điểm cao.</div>""")

    html('<div class="muc">Biểu đồ khám phá dữ liệu (EDA)</div>')
    c1, c2 = st.columns([2, 1], gap="medium")
    with c1:
        if (EDA / "EDA_so_tai_khoan.png").exists():
            with st.container(border=True):
                st.image(str(EDA / "EDA_so_tai_khoan.png"), caption="Số tài khoản theo nhóm")
    with c2:
        html("""<div class="gt"><h4>📦 Cách đọc boxplot</h4><ul>
             <li>Vạch giữa hộp là <b>trung vị</b>; hộp chứa 50% tài khoản ở giữa.</li>
             <li>Các chấm tròn là giá trị ngoại lai (rất lớn hoặc rất nhỏ).</li>
             <li>Trục dọc dùng thang <b>log(1 + x)</b> vì số liệu chênh nhau rất xa (từ 0 tới hàng trăm nghìn).</li>
             <li>Hộp của tài khoản thật và tài khoản giả càng tách xa nhau thì đặc trưng đó càng dễ phân biệt.</li></ul></div>""")
    box = [("EDA_statuses_count.png", "Số tweet đã đăng"), ("EDA_followers_count.png", "Số người theo dõi"),
           ("EDA_favourites_count.png", "Số lượt thích"), ("EDA_friends_count.png", "Số người đang theo dõi"),
           ("EDA_listed_count.png", "Số danh sách")]
    for hang in [box[:3], box[3:]]:
        for khung, (f, cap) in zip(st.columns(3, gap="medium"), hang):
            if (EDA / f).exists():
                with khung.container(border=True):
                    st.image(str(EDA / f), caption=cap)

# ====================== TAB: QUY TRÌNH ======================
with tab_qt:
    buoc = [("Dữ liệu gốc", "Cresci-2017: 9 nhóm tài khoản Twitter, hồ sơ và tweet dạng CSV.", "14.368 tài khoản · 6,6 triệu tweet"),
            ("Làm sạch", "Spark đọc song song, kiểm tra khoá id, ép kiểu, khử trùng tweet, chỉ giữ tài khoản có tweet.", "10.197 tài khoản"),
            ("Đặc trưng", "Bộ A: 12 đặc trưng hồ sơ. Bộ B: thêm 8 đặc trưng hành vi gom từ toàn bộ tweet.", "A: 12 · B: 20"),
            ("Chia dữ liệu", "80/20 phân tầng theo nhóm, seed 42, khoá danh sách ID, dùng chung cho A và B; trọng số lớp tính từ train.", "8.157 / 2.040"),
            ("Huấn luyện", "Pipeline Spark MLlib: điền thiếu → gom vector → (chuẩn hoá cho LR) → LR / DT / RF; CV 3 fold, "
             "khoá mô hình chính trước khi mở tập test.", "6 mô hình"),
            ("Đánh giá & demo", "Accuracy, precision, recall, F1 lớp giả, AUC trên tập test; lưu mô hình, xác minh SHA-256.",
             f"F1 giả {vn(chinh['f1_fake'])}")]
    html('<div class="qt">' + "".join(
        f'<div class="buoc" style="animation-delay:{i * 0.12:.2f}s"><div class="so">{i + 1}</div><b>{t}</b><p>{m}</p>'
        f'<span class="con">{c}</span></div>' for i, (t, m, c) in enumerate(buoc)) + '</div>')
    html('<div class="muc">Công nghệ sử dụng</div>')
    html("".join(f'<span class="chip">{x}</span>' for x in
                 ["Python 3.11", "Apache Spark 3.5 (PySpark)", "Spark SQL", "Spark MLlib", "pandas", "scikit-learn",
                  "matplotlib · seaborn", "Streamlit", "Git · GitHub"]))
    html("""<div class="ghichu"><b>Big Data nằm ở đâu?</b> Bước 2–3 dùng Spark xử lý khoảng 6,6 triệu tweet (≈2,2 GB) song song
        trên nhiều nhân CPU và gom thành đặc trưng theo từng tài khoản. Bước 5 dùng Spark MLlib nên cùng mã nguồn có thể
        chạy trên cụm nhiều máy khi dữ liệu lớn hơn.</div>""")

# ====================== TAB 2: KẾT QUẢ ======================
with tab2:
    ten_chinh = f"Bộ {chinh['feature_set']} · {chinh['model']}"
    kpi = [("F1 lớp giả (test)", vn(chinh['f1_fake']), ten_chinh),
           ("Recall lớp giả", vn(chinh['recall_fake']), ten_chinh),
           ("AUC", vn(chinh['auc']), ten_chinh),
           ("Accuracy", vn(chinh['accuracy']), ten_chinh)]
    for khung, (ten, so, ghi) in zip(st.columns(4), kpi):
        with khung:
            html(f'<div class="kpi"><span>{ten}</span><b>{so}</b><i>Mô hình chính · {ghi}</i></div>')

    html('<div class="muc">So sánh 6 mô hình trên tập test</div>')
    ten_bo = {"A": "A · hồ sơ", "B": "B · hồ sơ + hành vi"}
    so = ["cv_f1_fake", "accuracy", "precision_fake", "recall_fake", "f1_fake", "auc"]
    bang = results[["feature_set", "model", "tham_so"] + so].copy()
    bang["feature_set"] = bang["feature_set"].map(ten_bo)
    bang[so] = bang[so].round(3)
    doi_ten = {"feature_set": "Bộ đặc trưng", "model": "Mô hình", "tham_so": "Tham số tốt nhất",
               "cv_f1_fake": "F1 giả (CV)", "accuracy": "Accuracy", "precision_fake": "Precision giả",
               "recall_fake": "Recall giả", "f1_fake": "F1 giả", "auc": "AUC"}
    bang = bang.rename(columns=doi_ten)
    cot_so = [doi_ten[c] for c in so]
    st.dataframe(bang.style.format(lambda v: vn(v), subset=cot_so)
                     .highlight_max(subset=cot_so, color="rgba(139,92,246,.35)"),
                 hide_index=True)
    st.caption("Ô được tô tím là giá trị cao nhất mỗi cột. Mô hình chính được chọn theo F1 giả (CV) – CrossValidator 3 fold chỉ trên "
               "train, khoá lại trước khi đánh giá tập test; tập test chỉ dùng để báo cáo. Demo dùng chính mô hình này.")

    hinh = [("KQ_f1_fake_A_vs_B.png", "F1 (lớp giả): bộ A so với bộ B"),
            ("KQ_recall_fake_A_vs_B.png", "Recall (lớp giả): bộ A so với bộ B"),
            ("KQ_confusion_A.png", "Ma trận nhầm lẫn – bộ A (Random Forest)"),
            ("KQ_confusion_B.png", "Ma trận nhầm lẫn – bộ B (Random Forest)"),
            ("KQ_roc_A.png", "Đường ROC – bộ A (Random Forest)"),
            ("KQ_roc_B.png", "Đường ROC – bộ B (Random Forest)")]
    html('<div class="muc">Biểu đồ đánh giá</div>')
    if not (FIG / "KQ_feature_importance.png").exists():
        st.info("Chưa có hình. Chạy `ve_hinh_tv2.py` (trong thư mục demo) một lần để vẽ 7 hình từ mô hình đã lưu.")
    for i in range(0, len(hinh), 2):
        for khung, (f, cap) in zip(st.columns(2, gap="medium"), hinh[i:i + 2]):
            if (FIG / f).exists():
                with khung.container(border=True):
                    st.image(str(FIG / f), caption=cap)
    tot = results.loc[results.groupby("feature_set")["cv_f1_fake"].idxmax()].set_index("feature_set")
    top3 = ", ".join(TEN[c].lower() for c in quan_trong.index[:3])
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if (FIG / "KQ_feature_importance.png").exists():
            with st.container(border=True):
                st.image(str(FIG / "KQ_feature_importance.png"), caption="Mức quan trọng đặc trưng (Random Forest, bộ B)")
    with c2:
        html(f"""<div class="gt"><h4>📌 Cách đọc kết quả</h4><ul>
             <li><b>Ma trận nhầm lẫn:</b> đường chéo là số đoán đúng; ô lệch là báo nhầm người thật hoặc bỏ sót tài khoản giả.</li>
             <li><b>Đường ROC:</b> càng ôm sát góc trên bên trái càng tốt; đường chéo đứt nét là đoán ngẫu nhiên.
                 AUC bộ A {vn(tot.loc['A', 'auc'])}, bộ B {vn(tot.loc['B', 'auc'])}.</li>
             <li><b>Mức quan trọng:</b> 3 đặc trưng Random Forest bộ B dựa vào nhiều nhất là {top3}.</li>
             <li>F1 lớp giả bộ A {vn(tot.loc['A', 'f1_fake'])}, bộ B {vn(tot.loc['B', 'f1_fake'])}: thêm hành vi tweet
                 chỉ cải thiện nhẹ vì đặc trưng hồ sơ đã tách gần hết hai lớp.</li></ul></div>""")
        html("""<div class="gt" style="margin-top:14px"><h4>📖 Hiểu đúng các chỉ số</h4><ul>
             <li><b>Accuracy</b> – tỉ lệ tài khoản đoán đúng trên tổng số.</li>
             <li><b>Precision giả</b> – trong các tài khoản bị đoán là giả, bao nhiêu % giả thật.</li>
             <li><b>Recall giả</b> – trong các tài khoản giả thật, mô hình bắt được bao nhiêu %.</li>
             <li><b>F1 giả</b> – trung bình điều hoà của precision và recall lớp giả (lớp 1).</li>
             <li><b>AUC</b> – khả năng xếp tài khoản giả cao hơn tài khoản thật, xét trên mọi ngưỡng.</li></ul></div>""")

    with st.expander("🔐 Xác minh nguồn kết quả (SHA-256)"):
        st.write(f"Số liệu và mô hình đọc từ phiên huấn luyện chính thức `{T.RUN}`. "
                 "Bấm để đối chiếu mã SHA-256 (“dấu vân tay”) từng file với danh mục kiểm tra HANDOVER_M5_MANIFEST.json.")
        if st.button("Kiểm tra SHA-256", icon=":material/verified:"):
            khop, tong, lech = kiem_tra_sha()
            if tong and not lech:
                st.success(f"Toàn vẹn: {khop}/{tong} file mô hình, kết quả và dữ liệu khớp mã SHA-256 – không file nào bị thay đổi sau khi huấn luyện.")
            else:
                st.warning(f"{khop}/{tong} file khớp. Lệch hoặc thiếu: " + ", ".join(lech[:5]))

# ====================== TAB 3: GIỚI THIỆU ======================
with tab3:
    html(f"""<div class="gtg">
         <div class="gt"><h4>🎯 Bài toán</h4><p>Phân loại một tài khoản Twitter là <b>thật</b> hay
         <b>giả</b> (bot, spam, follower ảo) dựa trên thông tin hồ sơ và hành vi đăng tweet.</p>
         <h4 style="margin-top:16px">🗂️ Dữ liệu</h4><ul>
         <li>Cresci-2017, 6 nhóm tài khoản có tweet</li>
         <li>10.197 tài khoản (1.083 thật / 9.114 giả), ~6,6 triệu tweet</li>
         <li>Chia 80/20 phân tầng theo nhóm, seed 42: train 8.157, test 2.040</li></ul></div>
         <div class="gt"><h4>🧩 Đặc trưng</h4><ul>
         <li><b>Bộ A</b> – 12 đặc trưng hồ sơ: số tweet, followers, friends, lượt thích, mô tả, tên...</li>
         <li><b>Bộ B</b> – bộ A + 8 đặc trưng hành vi tweet: độ dài, tỉ lệ retweet, link, hashtag,
             mention, trùng lặp...</li></ul>
         <h4 style="margin-top:16px">⚙️ Mô hình</h4><ul>
         <li>Logistic Regression, Decision Tree, Random Forest (PySpark MLlib)</li>
         <li>Trọng số lớp vì dữ liệu lệch</li>
         <li>CrossValidator 3 fold, chọn theo F1 lớp giả → mô hình chính {chinh['model']} bộ {chinh['feature_set']}</li></ul></div>
         <div class="gt"><h4>⚠️ Giới hạn</h4><p>Điểm rất cao một phần do mỗi nhóm tài khoản giả trong
         Cresci-2017 được thu thập riêng, nên mô hình có thể chưa tổng quát sang dữ liệu thực tế mới.</p>
         <p>Demo nhận đặc trưng đã xử lý, chưa tự thu thập dữ liệu từ đường link tài khoản; bộ B cần
         dữ liệu tweet của tài khoản.</p></div>
         </div>""")

html("""<div class="chantrang"><span>🛡️ Fake Account Detection · Đề tài 19 – Fake account detection in social networks</span>
     <span>Introduction to Big Data · Trường Đại học Công nghiệp TP.HCM · 2026</span></div>""")
