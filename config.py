"""Cấu hình tập trung: tên model, nhãn và ngưỡng."""

SENTIMENT_MODEL = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"  # ~540 MB
ZEROSHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"      # ~1.1 GB
NER_MODEL = "Davlan/bert-base-multilingual-cased-ner-hrl"                        # ~700 MB

# Nhãn tiếng Anh (model đa ngôn ngữ vẫn hiểu văn bản tiếng Việt)
INTENTS = {
    "find_hotel": "finding a hotel or accommodation",
    "book_tour": "booking a tour or activity",
    "ask_directions": "asking for directions or transportation",
    "find_restaurant": "finding a restaurant or food",
    "check_weather": "checking the weather",
}

ASPECTS = {
    "price": "price and cost",
    "service": "staff and service",
    "rooms": "room and accommodation",
    "food": "food and drink",
    "location": "location and transportation",
    "cleanliness": "cleanliness and hygiene",
}

TOPIC_THRESHOLD = 0.6
ASPECT_THRESHOLD = 0.5
