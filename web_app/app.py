"""Interactive Streamlit Web Demo for CUB-200-2011 Bird Species Recognition (Few-Shot Learning & DINOv2)."""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from inference import BirdInferenceEngine, PROJECT_ROOT, safe_load_rgb_image

CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
SAMPLE_DIR = os.path.join(PROJECT_ROOT, "sample_images")

st.set_page_config(
    page_title="Nhận dạng Loài Chim — CUB-200-2011 (DINOv2 & Few-Shot)",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle scholarly CSS polish
st.markdown(
    """
    <style>
    .main-title { font-size: 1.85rem; font-weight: 700; color: #1B365D; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.0rem; color: #475569; margin-bottom: 1.2rem; }
    .metric-card {
        background-color: #F8FAFC; border: 1px solid #CBD5E1; border-left: 5px solid #1B365D;
        border-radius: 6px; padding: 14px 16px; margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_checkpoints():
    proto_main = os.path.join(CKPT_DIR, "dinov2_cub_prototypes.pt")
    proto_small = os.path.join(CKPT_DIR, "dinov2_small_cub_prototypes.pt")
    proto_path = proto_main if os.path.exists(proto_main) else (proto_small if os.path.exists(proto_small) else None)
    resnet_path = os.path.join(CKPT_DIR, "resnet_baseline_best.pth")
    resnet_path = resnet_path if os.path.exists(resnet_path) else None
    return proto_path, resnet_path


@st.cache_resource(show_spinner="Đang nạp mô hình DINOv2 và kho Prototype vào bộ nhớ...")
def load_engine(default_backbone: str, proto_path, resnet_path):
    return BirdInferenceEngine(
        dinov2_model_name=default_backbone,
        proto_ckpt_path=proto_path,
        resnet_ckpt_path=resnet_path,
        ckpt_dir=CKPT_DIR,
    )


def plot_topk_bar(rows, title="Phân bố xác suất dự đoán Top-K (%)"):
    df_plot = pd.DataFrame(rows).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, max(2.6, 0.55 * len(df_plot))), dpi=180)
    colors = ["#94A3B8"] * (len(df_plot) - 1) + ["#1B7A78"]
    bars = ax.barh(df_plot["species"], df_plot["probability"], color=colors, height=0.6)
    for bar, prob in zip(bars, df_plot["probability"]):
        ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2, f"{prob:.2f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, min(115, max(df_plot["probability"]) + 18))
    ax.set_xlabel("Xác suất Softmax (%)")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1B365D")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def render_prediction_panel(res, low_conf_threshold=35.0, low_sim_threshold=0.35):
    top1 = res["top_k"][0]
    cos_part = f" &nbsp;|&nbsp; Cosine Similarity: <b>{top1['cosine_sim']:.4f}</b>" if top1["cosine_sim"] is not None else ""
    card_html = (
        '<div class="metric-card">'
        '<div style="font-size:0.85rem;color:#64748B;">LOÀI CHIM DỰ ĐOÁN HÀNG ĐẦU (TOP-1)</div>'
        f'<div style="font-size:1.45rem;font-weight:700;color:#1B365D;">{top1["species"]}</div>'
        f'<div style="font-size:0.95rem;color:#166534;margin-top:4px;">'
        f'Độ tin cậy: <b>{top1["probability"]:.2f}%</b>{cos_part}'
        f' &nbsp;|&nbsp; Thời gian suy luận: <b>{res["latency_ms"]:.1f} ms</b> ({res["device"]})'
        '</div></div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    # Cảnh báo ngoài miền / độ tin cậy thấp (Test Case #8 trong Chương 7)
    is_low_prob = top1["probability"] < low_conf_threshold
    is_low_sim = (res["max_cosine_sim"] is not None) and (res["max_cosine_sim"] < low_sim_threshold)
    if is_low_prob or is_low_sim:
        st.warning(
            "**Cảnh báo độ tin cậy thấp:** Bức ảnh có thể bị mờ, chim quá nhỏ, ánh sáng phức tạp, "
            "hoặc đối tượng không nằm trong 200 loài của bộ dữ liệu CUB-200-2011. "
            "Vui lòng tham khảo Top-K hoặc thử chế độ Few-Shot."
        )

    fig = plot_topk_bar(res["top_k"])
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    df_tbl = pd.DataFrame(res["top_k"])
    df_tbl.index = range(1, len(df_tbl) + 1)
    rename_cols = {"species": "Tên loài chim", "probability": "Xác suất (%)", "cosine_sim": "Cosine Similarity"}
    show_cols = [c for c in ["species", "probability", "cosine_sim"] if df_tbl[c].notna().any()]
    st.dataframe(df_tbl[show_cols].rename(columns=rename_cols), use_container_width=True)


# ===================== HEADER =====================
st.markdown('<div class="main-title">🐦 Hệ thống Nhận dạng Loài Chim — CUB-200-2011</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Đồ án môn Lập trình Trí tuệ nhân tạo | Ứng dụng Few-Shot Learning kết hợp trích xuất đặc trưng tự giám sát DINOv2 + Prototype Classifier</div>',
    unsafe_allow_html=True,
)

# ===================== SIDEBAR =====================
proto_path, resnet_path = find_checkpoints()

with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống")
    mode = st.radio(
        "Chọn chế độ trình diễn:",
        [
            "1. Nhận dạng 200 loài chim chuẩn (CUB-200-2011)",
            "2. Thử nghiệm Few-Shot trực tiếp (N-way K-shot)",
            "3. Đối chứng song song (DINOv2 vs ResNet Baseline)",
            "4. Thông tin hệ thống & Trạng thái Checkpoint",
        ],
    )

    st.divider()
    fallback_backbone = st.selectbox(
        "Backbone DINOv2 (dùng cho Few-Shot khi chưa có checkpoint 200 lớp):",
        ["facebook/dinov2-small", "facebook/dinov2-base"],
        index=0,
    )
    top_k = st.slider("Số lượng loài hiển thị (Top-K):", min_value=3, max_value=10, value=5)
    temperature = st.slider("Hệ số nhiệt độ Softmax (τ):", min_value=0.02, max_value=0.25, value=0.07, step=0.01)

    st.divider()
    st.caption("**Trạng thái tệp Checkpoint:**")
    st.write(f"- DINOv2 Prototype (200 lớp): {'✅ Sẵn sàng' if proto_path else '⚠️ Chưa có (chạy Colab để xuất)'}")
    st.write(f"- ResNet Baseline (200 lớp): {'✅ Sẵn sàng' if resnet_path else '⚠️ Chưa có (tùy chọn đối chứng)'}")

engine = load_engine(fallback_backbone, proto_path, resnet_path)


# ===================== HELPER: IMAGE PICKER =====================
def pick_query_image(key_prefix="std"):
    sample_files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.jpg")) + glob.glob(os.path.join(SAMPLE_DIR, "*.png")))
    src_choice = st.radio(
        "Nguồn ảnh kiểm thử:",
        ["Tải ảnh từ máy tính"] + (["Chọn ảnh mẫu CUB-200-2011 có sẵn"] if sample_files else []),
        horizontal=True,
        key=f"{key_prefix}_src",
    )
    if src_choice == "Tải ảnh từ máy tính":
        uploaded = st.file_uploader(
            "Kéo thả hoặc chọn ảnh loài chim (.jpg, .jpeg, .png):",
            type=["jpg", "jpeg", "png"],
            key=f"{key_prefix}_upload",
        )
        if uploaded is None:
            return None, None
        return safe_load_rgb_image(uploaded)
    else:
        chosen_name = st.selectbox(
            "Chọn ảnh mẫu:",
            [os.path.basename(p) for p in sample_files],
            key=f"{key_prefix}_sample",
        )
        chosen_path = os.path.join(SAMPLE_DIR, chosen_name)
        return safe_load_rgb_image(chosen_path)


# ===================== MODE 1: STANDARD 200 SPECIES =====================
if mode.startswith("1."):
    st.subheader("Chế độ 1: Nhận dạng 200 loài chim chuẩn (DINOv2 + Prototype Classifier)")
    if engine.prototypes_200 is None:
        st.info(
            "Chưa tìm thấy tệp `checkpoints/dinov2_cub_prototypes.pt`. "
            "Hãy chạy notebook Google Colab `notebooks/CUB200_FewShot_DINOv2_Colab.ipynb`, tải tệp nén về và giải nén thư mục `checkpoints/` vào thư mục dự án.\n\n"
            "👉 **Lưu ý:** Trong lúc chờ chạy Colab, bạn vẫn có thể chuyển sang **Chế độ 2 (Few-Shot trực tiếp)** bên thanh trái để trải nghiệm mô hình DINOv2 + Prototype ngay lập tức!"
        )
    else:
        col_l, col_r = st.columns([1.0, 1.25], gap="large")
        with col_l:
            img, info = pick_query_image("m1")
            if img is None and info is not None:
                st.error(info)
            elif img is not None:
                st.image(img, caption=f"Ảnh đầu vào ({info})", use_container_width=True)
        with col_r:
            if img is not None:
                with st.spinner("Đang trích xuất đặc trưng DINOv2 và tính Cosine Similarity..."):
                    res = engine.predict_200_dinov2(img, top_k=top_k, temperature=temperature)
                render_prediction_panel(res)
            else:
                st.info("Hãy tải lên một bức ảnh loài chim (hoặc chọn ảnh mẫu) ở cột bên trái để bắt đầu nhận dạng.")


# ===================== MODE 2: LIVE FEW-SHOT LEARNING =====================
elif mode.startswith("2."):
    st.subheader("Chế độ 2: Thử nghiệm Few-Shot Learning trực tiếp (Không cần huấn luyện lại)")
    st.write(
        "Cơ chế này minh họa trực tiếp ưu thế của **DINOv2 + Prototype Classifier**: "
        "bạn chỉ cần tải lên **1 đến 5 ảnh mẫu (Support Set)** cho từ **2 đến 5 loài chim bất kỳ** (kể cả loài mới chưa từng có trong CUB-200-2011), "
        "hệ thống sẽ tính vector nguyên mẫu tức thời và phân loại ảnh truy vấn mới."
    )

    n_way = st.slider("Số lượng loài cần phân biệt (N-way):", min_value=2, max_value=5, value=3)
    cols = st.columns(n_way)
    support_dict = {}

    for i in range(n_way):
        with cols[i]:
            sp_name = st.text_input(f"Tên loài {i+1}:", value=f"Loài chim {i+1}", key=f"fs_name_{i}")
            files = st.file_uploader(
                f"Ảnh hỗ trợ (K-shot):",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key=f"fs_files_{i}",
            )
            valid_imgs = []
            for f in files or []:
                im, err_or_info = safe_load_rgb_image(f)
                if im is not None:
                    valid_imgs.append(im)
                else:
                    st.error(err_or_info)
            support_dict[sp_name] = valid_imgs
            if valid_imgs:
                st.image(valid_imgs[0], caption=f"{len(valid_imgs)} ảnh hỗ trợ", use_container_width=True)

    st.divider()
    q_col1, q_col2 = st.columns([1.0, 1.3], gap="large")
    with q_col1:
        st.markdown("**Ảnh truy vấn cần phân loại (Query Image):**")
        q_file = st.file_uploader("Tải ảnh truy vấn (.jpg, .png):", type=["jpg", "jpeg", "png"], key="fs_query")
        q_img, q_info = (safe_load_rgb_image(q_file) if q_file is not None else (None, None))
        if q_img is None and q_info is not None:
            st.error(q_info)
        elif q_img is not None:
            st.image(q_img, caption=f"Ảnh truy vấn ({q_info})", use_container_width=True)

    with q_col2:
        valid_class_cnt = sum(1 for v in support_dict.values() if len(v) > 0)
        if st.button("🚀 Tính Prototype & Dự đoán Few-Shot", type="primary", disabled=(q_img is None or valid_class_cnt < 2)):
            with st.spinner("Đang trích xuất đặc trưng DINOv2 và tính Cosine Similarity..."):
                fs_res = engine.predict_few_shot_live(support_dict, q_img, temperature=temperature)
            top1 = fs_res["ranked"][0]
            st.success(
                f"**Dự đoán Few-Shot ({fs_res['n_way']}-way):** **{top1['species']}** — "
                f"Xác suất: **{top1['probability']:.2f}%** | Cosine Similarity: **{top1['cosine_sim']:.4f}** | "
                f"Thời gian: **{fs_res['latency_ms']:.1f} ms**"
            )
            fig = plot_topk_bar(fs_res["ranked"], title="Kết quả phân loại Few-Shot (Cosine Prototype)")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.dataframe(
                pd.DataFrame(fs_res["ranked"]).rename(columns={
                    "species": "Loài chim", "support_count": "Số ảnh Support (K)",
                    "probability": "Xác suất (%)", "cosine_sim": "Cosine Similarity",
                }),
                use_container_width=True,
            )
        elif q_img is None or valid_class_cnt < 2:
            st.info("Hãy tải ít nhất 1 ảnh hỗ trợ cho tối thiểu 2 loài phía trên và tải 1 ảnh truy vấn ở bên trái.")


# ===================== MODE 3: SIDE-BY-SIDE COMPARISON =====================
elif mode.startswith("3."):
    st.subheader("Chế độ 3: Đối chứng song song — DINOv2 + Prototype vs. ResNet Baseline")
    if engine.prototypes_200 is None or engine.resnet_model is None:
        st.info(
            "Chế độ đối chứng yêu cầu cả hai tệp checkpoint trong `checkpoints/`:\n"
            "- `dinov2_cub_prototypes.pt`\n"
            "- `resnet_baseline_best.pth`\n\n"
            "Hãy chạy notebook Google Colab để xuất đầy đủ hai tệp trên."
        )
    else:
        img, info = pick_query_image("m3")
        if img is None and info is not None:
            st.error(info)
        elif img is not None:
            st.image(img, caption=f"Ảnh kiểm thử chung ({info})", width=360)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown("#### 🌟 Mô hình Đề xuất: DINOv2 + Prototype")
                res_dino = engine.predict_200_dinov2(img, top_k=top_k, temperature=temperature)
                render_prediction_panel(res_dino)
            with c2:
                st.markdown("#### 📌 Mô hình Baseline: ResNet Fine-tuned")
                res_res = engine.predict_200_resnet(img, top_k=top_k)
                render_prediction_panel(res_res)


# ===================== MODE 4: SYSTEM INFO =====================
else:
    st.subheader("Thông tin kiến trúc & Trạng thái hệ thống")
    info_rows = [
        {"Thành phần": "Thiết bị suy luận hiện tại", "Giá trị": str(engine.device).upper()},
        {"Thành phần": "Backbone DINOv2 đang nạp", "Giá trị": f"{engine.dinov2_model_name} (pooling={engine.pooling})"},
        {"Thành phần": "Kích thước tiền xử lý ảnh", "Giá trị": f"{engine.image_size} × {engine.image_size} RGB (ImageNet Norm)"},
        {"Thành phần": "Kho Prototype 200 loài", "Giá trị": f"Sẵn sàng ({tuple(engine.prototypes_200.shape)})" if engine.prototypes_200 is not None else "Chưa nạp (cần file checkpoints/dinov2_cub_prototypes.pt)"},
        {"Thành phần": "Checkpoint ResNet Baseline", "Giá trị": f"Sẵn sàng ({engine.resnet_arch})" if engine.resnet_model is not None else "Chưa nạp (tùy chọn)"},
        {"Thành phần": "Thư mục Checkpoint", "Giá trị": CKPT_DIR},
    ]
    st.table(pd.DataFrame(info_rows))
    st.caption(
        "Lưu ý học thuật: Ứng dụng này phục vụ mục đích học tập, nghiên cứu và gợi ý xác suất; "
        "không thay thế kết luận định loại chuyên môn của chuyên gia sinh học."
    )
