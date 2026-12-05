MODEL_CAM_XUC = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
MODEL_ZEROSHOT = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
MODEL_NER = "Davlan/bert-base-multilingual-cased-ner-hrl"

# Nhãn viết bằng tiếng Anh vì model zero-shot hiểu tốt hơn; văn bản đầu vào vẫn có thể là tiếng Việt
Y_DINH = {
    "tim_khach_san": "finding a hotel or accommodation",
    "dat_tour": "booking a tour or activity",
    "hoi_duong_di": "asking for directions or transportation",
    "tim_quan_an": "finding a restaurant or food",
    "xem_thoi_tiet": "checking the weather",
}

KHIA_CANH = {
    "gia_ca": "price and cost",
    "dich_vu": "staff and service",
    "phong_o": "room and accommodation",
    "do_an": "food and drink",
    "vi_tri": "location and transportation",
    "ve_sinh": "cleanliness and hygiene",
}

NGUONG_CHU_DE = 0.6
NGUONG_KHIA_CANH = 0.5
