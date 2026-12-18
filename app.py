"""Segmentasi semantik, instance, dan panoptik keramba jaring apung."""
import os
import urllib.request

import cv2
import numpy as np
import streamlit as st
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

# GANTI dengan username dan nama repositori GitHub-mu
URL_BOBOT = "https://github.com/USERNAME/NAMA-REPO/releases/download/v1.0/"
FILE_UNET = "unet_keramba.pt"
FILE_MASK = "maskrcnn_keramba_v2.pt"

# Harus sama dengan notebook latihan
KELAS = ["latar", "langit", "vegetasi", "bangunan", "air", "rangka",
         "rumah_jaga", "perahu", "pelampung"]
THINGS = ["pelampung", "perahu", "rumah_jaga"]
WARNA = np.array([(0, 0, 0), (174, 199, 232), (255, 127, 14), (255, 187, 120),
                  (44, 160, 44), (152, 223, 138), (214, 39, 40), (255, 152, 150),
                  (148, 103, 189)], np.uint8)
IMG_H, IMG_W = 448, 768
SKOR = 0.5
OVERLAP_THR = 0.5
MIN_INSTANCE = 20
MIN_STUFF = 1000
MAKS_SISI = 1920          # foto lebih besar diperkecil agar hemat memori
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
THING_IDX = [KELAS.index(k) for k in THINGS]
STUFF_IDX = [i for i in range(1, len(KELAS)) if i not in THING_IDX]


def ambil_bobot(nama):
    """Pakai file lokal kalau ada, kalau tidak unduh dari GitHub Releases."""
    if not os.path.exists(nama):
        urllib.request.urlretrieve(URL_BOBOT + nama, nama + ".part")
        os.replace(nama + ".part", nama)
    return nama


@st.cache_resource(show_spinner="Memuat model (pertama kali agak lama)...")
def muat_model():
    unet = smp.Unet("resnet34", encoder_weights=None, in_channels=3,
                    classes=len(KELAS) - 1)
    unet.load_state_dict(torch.load(ambil_bobot(FILE_UNET), map_location="cpu"))

    m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                              min_size=896, max_size=1500,
                              box_score_thresh=SKOR, box_detections_per_img=200)
    m.rpn.anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    n = len(THINGS) + 1
    m.roi_heads.box_predictor = FastRCNNPredictor(
        m.roi_heads.box_predictor.cls_score.in_features, n)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(
        m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, n)
    m.load_state_dict(torch.load(ambil_bobot(FILE_MASK), map_location="cpu"))
    return unet.eval(), m.eval()


@torch.inference_mode()
def prediksi(img, unet, maskrcnn):
    h, w = img.shape[:2]
    x = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    x = (x.astype(np.float32) / 255 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1))[None]
    lg = F.interpolate(unet(x), size=(h, w), mode="bilinear", align_corners=False)
    sem = lg.argmax(1)[0].numpy().astype(np.uint8) + 1

    t = torch.from_numpy(img).permute(2, 0, 1).float().div(255)
    out = maskrcnn([t])[0]
    inst = [(float(s), KELAS.index(THINGS[int(l) - 1]), (mk[0] > 0.5).numpy())
            for s, l, mk in zip(out["scores"], out["labels"], out["masks"])]
    return sem, sorted(inst, key=lambda a: -a[0])


def gabung(sem, inst):
    """Fusi panoptik: objek dari Mask R-CNN, area dari U-Net."""
    pan, seg, nid = np.zeros(sem.shape, np.int32), {}, 1
    for skor, k, m in inst:
        luas = int(m.sum())
        if skor < SKOR or luas < MIN_INSTANCE:
            continue
        bebas = m & (pan == 0)
        sisa = int(bebas.sum())
        if sisa < MIN_INSTANCE or sisa / luas < OVERLAP_THR:
            continue
        pan[bebas] = nid
        seg[nid] = k
        nid += 1
    for k in STUFF_IDX:
        m = (sem == k) & (pan == 0)
        if m.sum() >= MIN_STUFF:
            pan[m] = nid
            seg[nid] = k
            nid += 1
    return pan, seg


def warnai_panoptik(pan, seg):
    out = np.zeros(pan.shape + (3,), np.uint8)
    rng = np.random.default_rng(0)
    for i, k in seg.items():
        c = WARNA[k].astype(np.float32)
        if k in THING_IDX:
            c = np.clip(c * rng.uniform(0.75, 1.15), 0, 255)
        out[pan == i] = c.astype(np.uint8)
        if k in THING_IDX:
            tepi, _ = cv2.findContours((pan == i).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, tepi, -1, (255, 255, 255), 2)
    return out


def warnai_instance(img, inst):
    out = img.copy()
    for skor, k, m in inst:
        out[m] = (0.4 * out[m] + 0.6 * WARNA[k]).astype(np.uint8)
        ys, xs = np.where(m)
        if len(xs):
            cv2.putText(out, f"{KELAS[k]} {skor:.2f}", (int(xs.min()), max(int(ys.min()) - 4, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


st.set_page_config(page_title="Segmentasi Keramba", page_icon="🐟", layout="wide")
st.title("Segmentasi Citra Keramba Jaring Apung")
st.caption("U-Net (semantik) + Mask R-CNN (instance) = segmentasi panoptik")

berkas = st.file_uploader("Unggah foto keramba", type=["jpg", "jpeg", "png"])
if berkas:
    foto = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
    foto.thumbnail((MAKS_SISI, MAKS_SISI))
    img = np.array(foto)

    unet, maskrcnn = muat_model()
    with st.spinner("Memproses..."):
        sem, inst = prediksi(img, unet, maskrcnn)
        pan, seg = gabung(sem, inst)

    kiri, kanan = st.columns(2)
    kiri.image(img, caption="Foto asli", use_container_width=True)
    kanan.image(WARNA[sem], caption="Semantik (U-Net)", use_container_width=True)
    kiri.image(warnai_instance(img, inst), caption="Instance (Mask R-CNN)", use_container_width=True)
    kanan.image(warnai_panoptik(pan, seg), caption="Panoptik (gabungan)", use_container_width=True)

    st.subheader("Jumlah objek pada hasil panoptik")
    for kolom, nama in zip(st.columns(3), THINGS):
        kolom.metric(nama.replace("_", " ").title(),
                     sum(k == KELAS.index(nama) for k in seg.values()))

    st.subheader("Keterangan warna")
    st.markdown(" ".join(
        f'<span style="display:inline-block;margin-right:14px">'
        f'<span style="display:inline-block;width:14px;height:14px;background:rgb{tuple(int(v) for v in WARNA[i])}"></span> '
        f'{KELAS[i]}</span>' for i in range(1, len(KELAS))), unsafe_allow_html=True)
