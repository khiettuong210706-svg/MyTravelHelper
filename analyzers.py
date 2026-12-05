import re
import unicodedata
from collections import defaultdict
import config

MAU_THOI_GIAN = [
    r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
    r"\b\d{1,2}\s?(?:h|giờ|am|pm)\b",
    r"\b(?:tomorrow|today|tonight|next week|weekend|ngày mai|hôm nay|tối nay|tuần sau|cuối tuần)\b",
]
MAU_SO_NGUOI = r"\b(\d+)\s*(?:people|persons|guests|người|khách)\b"
MAU_NGAN_SACH = (r"(?:under|below|less than|up to|max|around|about|dưới|tối đa|khoảng|tầm)?\s*"
                 r"(?:\$\s?\d[\d.,]*\s*(?:k|usd)?"
                 r"|\d[\d.,]*\s*(?:triệu|tr|nghìn|ngàn|k|usd|vnd|vnđ|đồng|dollars?|bucks)\b)")

DIA_DANH_VN = [
    "Hà Nội", "Hanoi", "Hồ Chí Minh", "Ho Chi Minh City", "Sài Gòn", "Saigon", "Đà Nẵng", "Huế",
    "Hội An", "Nha Trang", "Đà Lạt", "Dalat", "Phú Quốc", "Hạ Long", "Vịnh Hạ Long", "Halong",
    "Sa Pa", "Sapa", "Ninh Bình", "Hải Phòng", "Cần Thơ", "Vũng Tàu", "Quy Nhơn", "Phan Thiết",
    "Mũi Né", "Côn Đảo", "Phong Nha", "Hà Giang", "Mộc Châu", "Buôn Ma Thuột", "Quảng Bình",
    "Nghệ An", "Thanh Hóa", "Tam Cốc", "Mỹ Tho", "Bến Tre", "Châu Đốc", "Cát Bà", "Lý Sơn",
    "Đồng Hới", "Điện Biên", "Cao Bằng", "Tuy Hòa", "Quảng Ninh", "Bình Định", "Khánh Hòa",
]


def bo_dau(chuoi):
    chuoi = unicodedata.normalize("NFD", chuoi.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in chuoi if unicodedata.category(c) != "Mn")


MAU_DIA_DANH = re.compile(
    r"\b(?:" + "|".join(re.escape(bo_dau(d).lower()).replace(r"\ ", r"\s+")
                        for d in sorted(DIA_DANH_VN, key=len, reverse=True)) + r")\b",
    flags=re.I)


def tim_dia_danh(van_ban):
    van_ban = unicodedata.normalize("NFC", van_ban)
    khong_dau = bo_dau(van_ban)
    nguon = van_ban if len(khong_dau) == len(van_ban) else khong_dau
    return [nguon[m.start():m.end()] for m in MAU_DIA_DANH.finditer(khong_dau)]


def tach_cau(van_ban):
    cac_cau = re.split(r"(?<=[.!?。])\s+|\n+", van_ban.strip())
    return [c.strip() for c in cac_cau if c.strip()]


def phan_tich_cam_xuc(van_ban, pipe_cam_xuc):
    kq = pipe_cam_xuc(van_ban, truncation=True, max_length=512)[0]
    return {"nhan": kq["label"].lower(), "diem": round(kq["score"], 3)}


def cam_xuc_theo_khia_canh(van_ban, pipe_zeroshot, pipe_cam_xuc):
    nhan_sang_khoa = {v: k for k, v in config.KHIA_CANH.items()}
    ket_qua = defaultdict(list)
    for cau in tach_cau(van_ban):
        zs = pipe_zeroshot(cau, candidate_labels=list(config.KHIA_CANH.values()),
                           hypothesis_template="This text is about {}.", multi_label=True)
        cam_xuc = phan_tich_cam_xuc(cau, pipe_cam_xuc)
        for nhan, diem in zip(zs["labels"], zs["scores"]):
            if diem >= config.NGUONG_KHIA_CANH:
                ket_qua[nhan_sang_khoa[nhan]].append(
                    {"cau": cau, **cam_xuc, "diem_khia_canh": round(diem, 3)})
    return dict(ket_qua)


def phan_loai_y_dinh(van_ban, pipe_zeroshot):
    nhan_sang_khoa = {v: k for k, v in config.Y_DINH.items()}
    zs = pipe_zeroshot(van_ban, candidate_labels=list(config.Y_DINH.values()),
                       hypothesis_template="The user wants help with {}.")
    return {"y_dinh": nhan_sang_khoa[zs["labels"][0]], "diem": round(zs["scores"][0], 3),
            "tat_ca": {nhan_sang_khoa[n]: round(d, 3) for n, d in zip(zs["labels"], zs["scores"])}}


def trich_xuat_thuc_the(van_ban, pipe_ner):
    thuc_the = {"dia_diem": [], "thoi_gian": [], "so_nguoi": [], "ngan_sach": []}
    dia_diem = tim_dia_danh(van_ban) + [tu["word"].strip() for tu in pipe_ner(van_ban)
                                        if tu["entity_group"] == "LOC"]
    da_thay = {}
    for dd in dia_diem:
        da_thay.setdefault(bo_dau(dd).lower(), dd)
    thuc_the["dia_diem"] = list(da_thay.values())
    for mau in MAU_THOI_GIAN:
        thuc_the["thoi_gian"] += [m.group(0) for m in re.finditer(mau, van_ban, flags=re.I)]
    thuc_the["so_nguoi"] = [m.group(1) for m in re.finditer(MAU_SO_NGUOI, van_ban, flags=re.I)]
    thuc_the["ngan_sach"] = [m.group(0).strip().rstrip(".,")
                             for m in re.finditer(MAU_NGAN_SACH, van_ban, flags=re.I)]
    return {khoa: list(dict.fromkeys(gia_tri)) for khoa, gia_tri in thuc_the.items()}


def phat_hien_chu_de(van_ban, pipe_zeroshot):
    nhan_sang_khoa = {v: k for k, v in config.KHIA_CANH.items()}
    zs = pipe_zeroshot(van_ban, candidate_labels=list(config.KHIA_CANH.values()),
                       hypothesis_template="This text is about {}.", multi_label=True)
    return {nhan_sang_khoa[n]: round(d, 3) for n, d in zip(zs["labels"], zs["scores"])
            if d >= config.NGUONG_CHU_DE}
