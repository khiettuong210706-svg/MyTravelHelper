"""MyTravelHelper - chạy: streamlit run app.py"""
import streamlit as st
import models, analyzers

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳")


@st.cache_resource(show_spinner="Đang tải model cảm xúc...")
def get_sentiment():
    return models.load_sentiment()


@st.cache_resource(show_spinner="Đang tải model zero-shot...")
def get_zeroshot():
    return models.load_zeroshot()


@st.cache_resource(show_spinner="Đang tải model NER...")
def get_ner():
    return models.load_ner()


st.title("🧳 MyTravelHelper")
st.caption("Phân tích văn bản du lịch bằng các model Hugging Face chạy cục bộ")

tab1, tab2, tab3 = st.tabs(["Cảm xúc review", "Ý định & thực thể", "Chủ đề review"])

with tab1:
    review = st.text_area("Nhập review chuyến đi", key="r1",
                          value="The room was spacious and clean. But the price was too high and the staff were rude.")
    aspect_mode = st.checkbox("Phân tích theo khía cạnh (aspect-based)")
    if st.button("Phân tích", key="b1") and review.strip():
        s = analyzers.analyze_sentiment(review, get_sentiment())
        st.metric("Cảm xúc tổng thể", s["label"].upper(), f"độ tin cậy {s['score']}")
        if aspect_mode:
            res = analyzers.aspect_sentiment(review, get_zeroshot(), get_sentiment())
            if not res:
                st.info("Không phát hiện khía cạnh nào.")
            for asp, items in res.items():
                st.subheader(asp)
                for it in items:
                    st.write(f"- *{it['sentence']}* → **{it['label']}** ({it['score']})")

with tab2:
    req = st.text_input("Nhập yêu cầu", key="r2",
                        value="Find me a hotel in Da Nang for 2 people tomorrow")
    if st.button("Phân tích", key="b2") and req.strip():
        intent = analyzers.classify_intent(req, get_zeroshot())
        st.success(f"Ý định: **{intent['intent']}** ({intent['score']})")
        st.json(intent["all"])
        st.write("Thực thể:")
        st.json(analyzers.extract_entities(req, get_ner()))

with tab3:
    review3 = st.text_area("Nhập review", key="r3",
                           value="Great breakfast buffet and the hotel is close to the beach, but taxis are expensive.")
    if st.button("Phát hiện chủ đề", key="b3") and review3.strip():
        topics = analyzers.detect_topics(review3, get_zeroshot())
        st.write(topics if topics else "Không phát hiện chủ đề nào vượt ngưỡng.")
        if topics:
            st.bar_chart(topics)
