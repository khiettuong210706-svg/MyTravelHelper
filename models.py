from transformers import pipeline
import config


def tai_model_cam_xuc():
    return pipeline("text-classification", model=config.MODEL_CAM_XUC, device=-1)


def tai_model_zeroshot():
    return pipeline("zero-shot-classification", model=config.MODEL_ZEROSHOT, device=-1)


def tai_model_ner():
    return pipeline("token-classification", model=config.MODEL_NER,
                    aggregation_strategy="simple", device=-1)
