"""Tải các pipeline chạy cục bộ (lần đầu sẽ tải về ~/.cache/huggingface)."""
from transformers import pipeline
import config


def load_sentiment():
    return pipeline("text-classification", model=config.SENTIMENT_MODEL, device=-1)


def load_zeroshot():
    return pipeline("zero-shot-classification", model=config.ZEROSHOT_MODEL, device=-1)


def load_ner():
    return pipeline("token-classification", model=config.NER_MODEL,
                    aggregation_strategy="simple", device=-1)
