import json
import pandas as pd
import streamlit as st
import config, models, analyzers

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:2rem;max-width:1100px}
.banner{padding:1.4rem 1.8rem;border-radius:16px;margin-bottom:1.2rem;color:#fff;
        background:linear-gradient(135deg,#0ea5e9 0%,#6366f1 100%)}
.banner .tieu_de{font-size:2.2rem;font-weight:800;line-height:1.2}
.banner .phu_de{opacity:.92;margin-top:.3rem}
.nhan_cam_xuc{display:inline-block;padding:.35rem 1rem;border-radius:999px;font-weight:700;color:#fff;font-size:1.15rem}
.the{display:inline-block;padding:.2rem .7rem;margin:.15rem;border-radius:999px;
     background:#eef2ff;color:#3730a3;font-weight:600;font-size:.9rem}
</style>
<div class="banner"><div class="tieu_de">🧳 MyTravelHelper</div>
<div class="phu_de">Trợ lý phân tích văn bản du lịch – model Hugging Face chạy cục bộ trên CPU</div></div>
""", unsafe_allow_html=True)

MAU_SAC = {"positive": "#16a34a", "neutral": "#6b7280", "negative": "#dc2626"}
BIEU_TUONG = {"positive": "😊", "neutral": "😐", "negative": "😞"}
KHIA_CANH_HIEN_THI = {"gia_ca": ("💰", "Giá cả"), "dich_vu": ("🛎️", "Dịch vụ"),
                      "phong_o": ("🛏️", "Phòng ở"), "do_an": ("🍜", "Đồ ăn"),
                      "vi_tri": ("📍", "Vị trí"), "ve_sinh": ("🧼", "Vệ sinh")}
Y_DINH_HIEN_THI = {"tim_khach_san": ("🏨", "Tìm khách sạn"), "dat_tour": ("🎫", "Đặt tour"),
                   "hoi_duong_di": ("🧭", "Hỏi đường đi"), "tim_quan_an": ("🍽️", "Tìm quán ăn"),
                   "xem_thoi_tiet": ("⛅", "Xem thời tiết")}
TRUONG_THUC_THE = [("dia_diem", "📍 Địa điểm"), ("thoi_gian", "🕒 Thời gian"),
                   ("so_nguoi", "👥 Số người"), ("ngan_sach", "💵 Ngân sách")]
GOI_Y = "👆 Nhập hoặc chọn ví dụ, rồi bấm **Phân tích** bên dưới để xem kết quả."


@st.cache_resource(show_spinner="Đang tải model cảm xúc (lần đầu hơi lâu)...")
def lay_model_cam_xuc():
    return models.tai_model_cam_xuc()


@st.cache_resource(show_spinner="Đang tải model zero-shot (lần đầu hơi lâu)...")
def lay_model_zeroshot():
    return models.tai_model_zeroshot()


@st.cache_resource(show_spinner="Đang tải model NER (lần đầu hơi lâu)...")
def lay_model_ner():
    return models.tai_model_ner()


def the_nhan_cam_xuc(nhan):
    nhan = str(nhan).lower()
    mau = MAU_SAC.get(nhan, "#6b7280")
    icon = BIEU_TUONG.get(nhan, "💬")
    return f'<span class="nhan_cam_xuc" style="background:{mau}">{icon} {nhan.upper()}</span>'


def dat_van_ban(khoa, van_ban):
    st.session_state[khoa] = van_ban


def vi_du_mau(khoa, danh_sach):
    st.caption("Thử nhanh với ví dụ:")
    for cot, (ten, van_ban) in zip(st.columns(len(danh_sach)), danh_sach):
        cot.button(ten, key=f"{khoa}_{ten}", on_click=dat_van_ban, args=(khoa, van_ban),
                   use_container_width=True)


with st.sidebar:
    st.header("ℹ️ Thông tin")
    st.markdown("**Model đang dùng**")
    st.caption(f"😊 Cảm xúc: `{config.MODEL_CAM_XUC}`")
    st.caption(f"🎯 Zero-shot: `{config.MODEL_ZEROSHOT}`")
    st.caption(f"📌 NER: `{config.MODEL_NER}`")
    st.divider()
    st.markdown("Hỗ trợ tiếng **Việt** và **Anh**. Lần phân tích đầu tiên sẽ chậm "
                "vì phải tải model, các lần sau nhanh hơn.")

tab_cam_xuc, tab_y_dinh, tab_chu_de = st.tabs(
    ["😊 Cảm xúc review", "🎯 Ý định & thực thể", "🏷️ Chủ đề review"])

with tab_cam_xuc:
    vi_du_mau("nhap_review", [
        ("Khách sạn (EN)", "The room was spacious and clean. But the price was too high and the staff were rude."),
        ("Nhà hàng (VI)", "Đồ ăn rất ngon và giá hợp lý. Tuy nhiên nhân viên phục vụ hơi chậm."),
        ("Tour (EN)", "The tour guide was amazing! The bus was late though, and lunch was just okay."),
    ])
    bai_review = st.text_area("Nhập review chuyến đi", key="nhap_review", height=130,
                              placeholder="Dán review của bạn vào đây...")
    st.caption(GOI_Y)
    che_do_khia_canh = st.toggle("Phân tích theo khía cạnh (aspect-based)", value=True)
    if st.button("🔍 Phân tích", key="nut_cam_xuc", type="primary") and bai_review.strip():
        with st.spinner("Đang phân tích..."):
            tong_the = analyzers.phan_tich_cam_xuc(bai_review, lay_model_cam_xuc())
            khia_canh = (analyzers.cam_xuc_theo_khia_canh(
                bai_review, lay_model_zeroshot(), lay_model_cam_xuc()) if che_do_khia_canh else None)
        st.session_state["kq_cam_xuc"] = {"van_ban": bai_review, "tong_the": tong_the,
                                          "khia_canh": khia_canh}

    kq = st.session_state.get("kq_cam_xuc")
    if kq:
        tong_the = kq["tong_the"]
        diem = float(tong_the.get("diem", 0))
        with st.container(border=True):
            st.markdown("**Cảm xúc tổng thể**")
            st.markdown(the_nhan_cam_xuc(tong_the.get("nhan", "")), unsafe_allow_html=True)
            st.progress(min(diem, 1.0), text=f"Độ tin cậy: {diem:.1%}")
        if kq["khia_canh"] is not None:
            st.subheader("Theo khía cạnh")
            if not kq["khia_canh"]:
                st.info("Không phát hiện khía cạnh nào trong review.")
            else:
                cac_cot = st.columns(2)
                for i, (ma, cac_cau) in enumerate(kq["khia_canh"].items()):
                    icon, ten = KHIA_CANH_HIEN_THI.get(ma, ("🏷️", ma))
                    with cac_cot[i % 2].container(border=True):
                        st.markdown(f"**{icon} {ten}**")
                        for muc in cac_cau:
                            nhan = str(muc.get("nhan", "")).lower()
                            st.markdown(f"{BIEU_TUONG.get(nhan, '💬')} *{muc.get('cau', '')}*  \n"
                                        f"<small>{nhan} · {float(muc.get('diem', 0)):.0%}</small>",
                                        unsafe_allow_html=True)
        st.download_button("⬇️ Tải kết quả (JSON)", json.dumps(kq, ensure_ascii=False, indent=2),
                           file_name="cam_xuc.json", mime="application/json", key="tai_cam_xuc")

with tab_y_dinh:
    vi_du_mau("nhap_yeu_cau", [
        ("Tìm khách sạn", "Find me a hotel in Da Nang under $100 for 2 people tomorrow"),
        ("Đặt tour (VI)", "Đặt tour Hạ Long dưới 2 triệu cho 4 người vào cuối tuần"),
        ("Chỉ đường", "How do I get from Hanoi airport to the Old Quarter?"),
    ])
    yeu_cau = st.text_input("Nhập yêu cầu của bạn", key="nhap_yeu_cau",
                            placeholder="Ví dụ: Find me a hotel in Da Nang tomorrow")
    st.caption(GOI_Y)
    if st.button("🔍 Phân tích", key="nut_y_dinh", type="primary") and yeu_cau.strip():
        with st.spinner("Đang phân tích..."):
            y_dinh = analyzers.phan_loai_y_dinh(yeu_cau, lay_model_zeroshot())
            thuc_the = analyzers.trich_xuat_thuc_the(yeu_cau, lay_model_ner())
        st.session_state["kq_y_dinh"] = {"van_ban": yeu_cau, "y_dinh": y_dinh, "thuc_the": thuc_the}

    kq = st.session_state.get("kq_y_dinh")
    if kq:
        y_dinh, thuc_the = kq["y_dinh"], kq["thuc_the"]
        cot_trai, cot_phai = st.columns(2)
        with cot_trai.container(border=True):
            st.markdown("**Ý định**")
            icon, ten = Y_DINH_HIEN_THI.get(y_dinh.get("y_dinh", ""), ("🎯", y_dinh.get("y_dinh", "")))
            st.markdown(f"### {icon} {ten}")
            st.caption(f"Độ tin cậy: {float(y_dinh.get('diem', 0)):.1%}")
            for ma, diem in y_dinh.get("tat_ca", {}).items():
                st.progress(min(float(diem), 1.0),
                            text=f"{Y_DINH_HIEN_THI.get(ma, ('', ma))[1]} – {float(diem):.0%}")
        with cot_phai.container(border=True):
            st.markdown("**Thực thể trích xuất**")
            for khoa, tieu_de in TRUONG_THUC_THE:
                gia_tri = thuc_the.get(khoa, [])
                the = "".join(f'<span class="the">{g}</span>' for g in gia_tri) if gia_tri else "—"
                st.markdown(f"{tieu_de}<br>{the}", unsafe_allow_html=True)
        st.download_button("⬇️ Tải kết quả (JSON)", json.dumps(kq, ensure_ascii=False, indent=2),
                           file_name="y_dinh_thuc_the.json", mime="application/json", key="tai_y_dinh")

with tab_chu_de:
    vi_du_mau("nhap_chu_de", [
        ("Resort (EN)", "Great breakfast buffet and the hotel is close to the beach, but taxis are expensive."),
        ("Homestay (VI)", "Phòng sạch sẽ, chủ nhà thân thiện, nhưng giá hơi cao so với vị trí."),
    ])
    bai_review_chu_de = st.text_area("Nhập review", key="nhap_chu_de", height=130,
                                     placeholder="Dán review của bạn vào đây...")
    st.caption(GOI_Y)
    if st.button("🔍 Phát hiện chủ đề", key="nut_chu_de", type="primary") and bai_review_chu_de.strip():
        with st.spinner("Đang phân tích..."):
            chu_de = analyzers.phat_hien_chu_de(bai_review_chu_de, lay_model_zeroshot())
        st.session_state["kq_chu_de"] = {"van_ban": bai_review_chu_de, "chu_de": chu_de}

    kq = st.session_state.get("kq_chu_de")
    if kq:
        if not kq["chu_de"]:
            st.info("Không có chủ đề nào vượt ngưỡng.")
        else:
            bang = pd.DataFrame(sorted(kq["chu_de"].items(), key=lambda kv: kv[1], reverse=True),
                                columns=["ma", "diem"])
            bang["chu_de"] = bang["ma"].map(lambda m: KHIA_CANH_HIEN_THI.get(m, ("", m))[1])
            cot_trai, cot_phai = st.columns(2)
            with cot_trai.container(border=True):
                st.markdown("**Chủ đề được nhắc đến**")
                for _, dong in bang.iterrows():
                    icon = KHIA_CANH_HIEN_THI.get(dong["ma"], ("🏷️", ""))[0]
                    st.progress(min(float(dong["diem"]), 1.0),
                                text=f"{icon} {dong['chu_de']} – {dong['diem']:.0%}")
            with cot_phai.container(border=True):
                try:
                    st.bar_chart(bang, x="chu_de", y="diem", sort="-diem")
                except TypeError:  # Streamlit bản cũ chưa có tham số sort
                    st.bar_chart(bang, x="chu_de", y="diem")
            st.download_button("⬇️ Tải kết quả (CSV)",
                               bang[["chu_de", "diem"]].to_csv(index=False).encode("utf-8-sig"),
                               file_name="chu_de.csv", mime="text/csv", key="tai_chu_de")
