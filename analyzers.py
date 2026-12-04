"""Logic xử lý cho 3 tính năng. Các hàm nhận pipeline làm tham số (dễ cache/test)."""
import re
from collections import defaultdict
import config


def split_sentences(text):
    parts = re.split(r"(?<=[.!?。])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---- 1. Cảm xúc ----
def analyze_sentiment(text, sent_pipe):
    """Input: review (str) -> Output: {label, score} (positive/neutral/negative)."""
    r = sent_pipe(text, truncation=True, max_length=512)[0]
    return {"label": r["label"].lower(), "score": round(r["score"], 3)}


def aspect_sentiment(text, zs_pipe, sent_pipe):
    """Tách câu -> gán khía cạnh (zero-shot, multi-label) -> cảm xúc từng câu -> gộp theo khía cạnh."""
    label_to_key = {v: k for k, v in config.ASPECTS.items()}
    result = defaultdict(list)
    for s in split_sentences(text):
        z = zs_pipe(s, candidate_labels=list(config.ASPECTS.values()),
                    hypothesis_template="This text is about {}.", multi_label=True)
        senti = analyze_sentiment(s, sent_pipe)
        for lab, sc in zip(z["labels"], z["scores"]):
            if sc >= config.ASPECT_THRESHOLD:
                result[label_to_key[lab]].append({"sentence": s, **senti, "aspect_score": round(sc, 3)})
    return dict(result)


# ---- 2. Ý định + thực thể ----
TIME_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
    r"\b\d{1,2}\s?(?:h|giờ|am|pm)\b",
    r"\b(?:tomorrow|today|tonight|next week|weekend|ngày mai|hôm nay|tối nay|tuần sau|cuối tuần)\b",
]
COUNT_PATTERN = r"\b(\d+)\s*(?:people|persons|guests|người|khách)\b"


def classify_intent(text, zs_pipe):
    """Input: câu yêu cầu -> Output: nhãn ý định + điểm (single-label)."""
    label_to_key = {v: k for k, v in config.INTENTS.items()}
    z = zs_pipe(text, candidate_labels=list(config.INTENTS.values()),
                hypothesis_template="The user wants help with {}.")
    return {"intent": label_to_key[z["labels"][0]], "score": round(z["scores"][0], 3),
            "all": {label_to_key[l]: round(s, 3) for l, s in zip(z["labels"], z["scores"])}}


def extract_entities(text, ner_pipe):
    """NER (địa điểm) + regex (thời gian, số người)."""
    ents = {"location": [], "time": [], "people": []}
    for e in ner_pipe(text):
        if e["entity_group"] == "LOC":
            ents["location"].append(e["word"])
    for p in TIME_PATTERNS:
        ents["time"] += [m.group(0) for m in re.finditer(p, text, flags=re.I)]
    ents["people"] = [m.group(1) for m in re.finditer(COUNT_PATTERN, text, flags=re.I)]
    return ents


# ---- 3. Chủ đề ----
def detect_topics(text, zs_pipe):
    """Multi-label zero-shot: trả về các chủ đề có điểm >= ngưỡng."""
    label_to_key = {v: k for k, v in config.ASPECTS.items()}
    z = zs_pipe(text, candidate_labels=list(config.ASPECTS.values()),
                hypothesis_template="This text is about {}.", multi_label=True)
    return {label_to_key[l]: round(s, 3) for l, s in zip(z["labels"], z["scores"])
            if s >= config.TOPIC_THRESHOLD}
