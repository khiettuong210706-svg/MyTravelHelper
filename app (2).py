"""MyTravelHelper - chạy: streamlit run app.py"""
import streamlit as st
import config, models, analyzers

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:2rem;max-width:1100px}
.hero{padding:1.4rem 1.8rem;border-radius:16px;margin-bottom:1.2rem;color:#fff;
      background:linear-gradient(135deg,#0ea5e9 0%,#6366f1 100%)}
.hero .t{font-size:2.2rem;font-weight:800;line-height:1.2}
.hero .s{opacity:.92;margin-top:.3rem}
.badge{display:inline-block;padding:.35rem 1rem;border-radius:999px;font-weight:700;color:#fff;font-size:1.15rem}
.chip{display:inline-block;padding:.2rem .7rem;margin:.15rem;border-radius:999px;
      background:#eef2ff;color:#3730a3;font-weight:600;font-size:.9rem}
</style>
<div class="hero"><div class="t">🧳 MyTravelHelper</div>
<div class="s">Trợ lý phân tích văn bản du lịch – model Hugging Face chạy cục bộ trên CPU</div></div>
""", unsafe_allow_html=True)

COLORS = {"positive": "#16a34a", "neutral": "#6b7280", "negative": "#dc2626"}
EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞"}
ASPECT_ICON = {"price": "💰", "service": "🛎️", "rooms": "🛏️", "food": "🍜",
               "location": "📍", "cleanliness": "🧼"}
INTENT_ICON = {"find_hotel": "🏨", "book_tour": "🎫", "ask_directions": "🧭",
               "find_restaurant": "🍽️", "check_weather": "⛅"}


@st.cache_resource(show_spinner="Đang tải model cảm xúc (lần đầu hơi lâu)...")
def get_sentiment():
    return models.load_sentiment()


@st.cache_resource(show_spinner="Đang tải model zero-shot (lần đầu hơi lâu)...")
def get_zeroshot():
    return models.load_zeroshot()


@st.cache_resource(show_spinner="Đang tải model NER (lần đầu hơi lâu)...")
def get_ner():
    return models.load_ner()


def badge(label):
    return (f'<span class="badge" style="background:{COLORS[label]}">'
            f'{EMOJI[label]} {label.upper()}</span>')


def set_text(key, text):
    st.session_state[key] = text


def examples(key, items):
    st.caption("Thử nhanh với ví dụ:")
    cols = st.columns(len(items))
    for c, (name, text) in zip(cols, items):
        c.button(name, key=f"{key}_{name}", on_click=set_text, args=(key, text),
                 use_container_width=True)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("ℹ️ Thông tin")
    st.markdown("**Model đang dùng**")
    st.caption(f"😊 Cảm xúc: `{config.SENTIMENT_MODEL}`")
    st.caption(f"🎯 Zero-shot: `{config.ZEROSHOT_MODEL}`")
    st.caption(f"📌 NER: `{config.NER_MODEL}`")
    st.divider()
    st.markdown("Hỗ trợ tiếng **Việt** và **Anh**. Lần phân tích đầu tiên sẽ chậm "
                "vì phải tải model, các lần sau nhanh hơn.")

tab1, tab2, tab3 = st.tabs(["😊 Cảm xúc review", "🎯 Ý định & thực thể", "🏷️ Chủ đề review"])

# ---------- Tab 1 ----------
with tab1:
    examples("r1", [
        ("Khách sạn (EN)", "The room was spacious and clean. But the price was too high and the staff were rude."),
        ("Nhà hàng (VI)", "Đồ ăn rất ngon và giá hợp lý. Tuy nhiên nhân viên phục vụ hơi chậm."),
        ("Tour (EN)", "The tour guide was amazing! The bus was late though, and lunch was just okay."),
    ])
    review = st.text_area("Nhập review chuyến đi", key="r1", height=130,
                          placeholder="Dán review của bạn vào đây...")
    aspect_mode = st.toggle("Phân tích theo khía cạnh (aspect-based)", value=True)
    if st.button("🔍 Phân tích", key="b1", type="primary") and review.strip():
        with st.spinner("Đang phân tích..."):
            s = analyzers.analyze_sentiment(review, get_sentiment())
            res = (analyzers.aspect_sentiment(review, get_zeroshot(), get_sentiment())
                   if aspect_mode else None)
        with st.container(border=True):
            st.markdown("**Cảm xúc tổng thể**")
            st.markdown(badge(s["label"]), unsafe_allow_html=True)
            st.progress(min(s["score"], 1.0), text=f"Độ tin cậy: {s['score']:.1%}")
        if res is not None:
            st.subheader("Theo khía cạnh")
            if not res:
                st.info("Không phát hiện khía cạnh nào trong review.")
            else:
                cols = st.columns(2)
                for i, (asp, items) in enumerate(res.items()):
                    with cols[i % 2].container(border=True):
                        st.markdown(f"**{ASPECT_ICON.get(asp, '🏷️')} {asp.capitalize()}**")
                        for it in items:
                            st.markdown(f"{EMOJI[it['label']]} *{it['sentence']}*  \n"
                                        f"<small>{it['label']} · {it['score']:.0%}</small>",
                                        unsafe_allow_html=True)

# ---------- Tab 2 ----------
with tab2:
    examples("r2", [
        ("Tìm khách sạn", "Find me a hotel in Da Nang for 2 people tomorrow"),
        ("Đặt tour (VI)", "Đặt tour Hạ Long cho 4 người vào cuối tuần"),
        ("Chỉ đường", "How do I get from Hanoi airport to the Old Quarter?"),
    ])
    req = st.text_input("Nhập yêu cầu của bạn", key="r2",
                        placeholder="Ví dụ: Find me a hotel in Da Nang tomorrow")
    if st.button("🔍 Phân tích", key="b2", type="primary") and req.strip():
        with st.spinner("Đang phân tích..."):
            intent = analyzers.classify_intent(req, get_zeroshot())
            ents = analyzers.extract_entities(req, get_ner())
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("**Ý định**")
            st.markdown(f"### {INTENT_ICON.get(intent['intent'], '🎯')} {intent['intent']}")
            st.caption(f"Độ tin cậy: {intent['score']:.1%}")
            for k, v in intent["all"].items():
                st.progress(min(v, 1.0), text=f"{k} – {v:.0%}")
        with c2.container(border=True):
            st.markdown("**Thực thể trích xuất**")
            for name, icon in [("location", "📍 Địa điểm"), ("time", "🕒 Thời gian"),
                               ("people", "👥 Số người")]:
                vals = ents[name]
                chips = "".join(f'<span class="chip">{v}</span>' for v in vals) if vals else "—"
                st.markdown(f"{icon}<br>{chips}", unsafe_allow_html=True)

# ---------- Tab 3 ----------
with tab3:
    examples("r3", [
        ("Resort (EN)", "Great breakfast buffet and the hotel is close to the beach, but taxis are expensive."),
        ("Homestay (VI)", "Phòng sạch sẽ, chủ nhà thân thiện, nhưng giá hơi cao so với vị trí."),
    ])
    review3 = st.text_area("Nhập review", key="r3", height=130,
                           placeholder="Dán review của bạn vào đây...")
    if st.button("🔍 Phát hiện chủ đề", key="b3", type="primary") and review3.strip():
        with st.spinner("Đang phân tích..."):
            topics = analyzers.detect_topics(review3, get_zeroshot())
        if not topics:
            st.info("Không có chủ đề nào vượt ngưỡng.")
        else:
            c1, c2 = st.columns([1, 1])
            with c1.container(border=True):
                st.markdown("**Chủ đề được nhắc đến**")
                for t, sc in topics.items():
                    st.progress(min(sc, 1.0), text=f"{ASPECT_ICON.get(t, '🏷️')} {t} – {sc:.0%}")
            with c2.container(border=True):
                st.bar_chart(topics)
