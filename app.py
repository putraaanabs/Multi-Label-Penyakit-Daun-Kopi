"""
app.py — Deteksi Multi-Label Penyakit Daun Kopi
EfficientNet-B0 | Grad-CAM | miner · rust · phoma
"""

import base64, cv2, numpy as np, streamlit as st, torch, torch.nn as nn
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from io import BytesIO

# ── Logo & Config ──────────────────────────────────────────────
LOGO_PATH = "logo.png"
MODEL_PATH = "outputs/best_model.pt"
LABEL_COLS = ["miner", "rust", "phoma"]
IMG_SIZE   = 224
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DISEASE_INFO = {
    "miner": {
        "label": "Leaf Miner", "latin": "Leucoptera coffeella",
        "warna": "#4ade80",
        "gejala": "Lesi transparan atau coklat tidak beraturan pada permukaan daun, "
                  "terbentuk akibat larva yang menggerek jaringan mesofil dari dalam.",
        "tindakan": [
            "Periksa kebun rutin tiap 2 minggu, terutama sisi bawah daun",
            "Pangkas dan bakar daun yang terserang berat",
            "Semprot insektisida berbahan aktif imidakloprid atau abamektin",
            "Pertimbangkan pelepasan parasitoid alami Cirrospilus pictus",
            "Jaga jarak tanam agar sirkulasi udara tetap baik",
        ],
    },
    "rust": {
        "label": "Karat Daun", "latin": "Hemileia vastatrix",
        "warna": "#fb923c",
        "gejala": "Bercak kuning-oranye berbentuk tepung di permukaan bawah daun, "
                  "bagian atas menguning. Infeksi berat menyebabkan daun rontok massal.",
        "tindakan": [
            "Buang dan bakar daun yang sudah terinfeksi",
            "Semprot fungisida tembaga (copper hydroxide) atau triazol",
            "Lakukan penyemprotan preventif sebelum musim hujan",
            "Pertimbangkan varietas tahan karat seperti Catimor",
            "Atur jarak tanam agar tidak terlalu rapat",
        ],
    },
    "phoma": {
        "label": "Phoma Blight", "latin": "Phoma spp.",
        "warna": "#c084fc",
        "gejala": "Bercak coklat gelap dengan tepi kuning pucat, meluas menjadi lesi "
                  "nekrotik yang merusak jaringan daun secara permanen.",
        "tindakan": [
            "Pangkas dan musnahkan daun yang bergejala segera",
            "Pastikan drainase kebun baik, hindari genangan air",
            "Penuhi kebutuhan nutrisi tanaman untuk kurangi stres",
            "Semprot fungisida berbahan aktif mankozeb atau chlorothalonil",
            "Perkuat ketahanan tanaman dengan pupuk kalium",
        ],
    },
}


# ── CSS ────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #0f0f0f !important;
    color: #e5e7eb !important;
}
.stApp::before {
    content: '';
    position: fixed; inset: 0;
    background-image: radial-gradient(circle at 1px 1px,rgba(255,255,255,.025) 1px,transparent 0);
    background-size: 28px 28px;
    pointer-events: none; z-index: 0;
}
.block-container {
    padding: 2.5rem 2rem !important;
    max-width: 860px !important;
    position: relative; z-index: 1;
}
div[data-testid="stFileUploader"] > div {
    background: #161616 !important;
    border: 1px solid #262626 !important;
    border-radius: 10px !important;
}
div[data-testid="stButton"] > button {
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    transition: all 0.2s !important;
}
#MainMenu, footer, header { visibility: hidden; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0f0f0f; }
::-webkit-scrollbar-thumb { background: #1f2937; border-radius: 3px; }
</style>
"""

# ── Model ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not Path(MODEL_PATH).exists():
        return None, None
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(LABEL_COLS))
    m.load_state_dict(ckpt["model_state_dict"])
    m.to(DEVICE).eval()
    return m, ckpt.get("thresholds", {l: 0.5 for l in LABEL_COLS})

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

@torch.no_grad()
def run_predict(model, tensor):
    return torch.sigmoid(model(tensor)).cpu().numpy()[0]

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.grads = None
        self.acts  = None
        model.features[-1].register_forward_hook(
            lambda m, i, o: setattr(self, "acts", o.detach()))
        model.features[-1].register_full_backward_hook(
            lambda m, gi, go: setattr(self, "grads", go[0].detach()))

    def generate(self, tensor, idx):
        self.model.zero_grad()
        out = self.model(tensor)
        out[0, idx].backward()
        w   = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1).squeeze()).cpu().numpy()
        return cam / cam.max() if cam.max() > 0 else cam

def make_heatmap(pil_img, cam):
    orig = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)))
    h    = cv2.applyColorMap(
        (cv2.resize(cam, (IMG_SIZE, IMG_SIZE)) * 255).astype(np.uint8),
        cv2.COLORMAP_JET)
    h    = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
    return (0.5 * orig + 0.5 * h).astype(np.uint8)

def arr_to_b64(arr):
    buf = BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── Header (sama di kedua halaman) ────────────────────────────
def render_header():
    st.markdown(CSS, unsafe_allow_html=True)

    # Logo
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        st.image("logo.png", width=90)

    # Judul
    st.markdown(
        '<div style="text-align:center;margin-bottom:28px">'
        '<div style="font-size:21px;font-weight:800;color:#fff;line-height:1.35;'
        'letter-spacing:-.2px;margin-bottom:5px">'
        'Aplikasi Deteksi Multi-Label Penyakit Daun Kopi<br>'
        'Berbasis Hybrid CNN&#8211;Transformer dan Explainable AI<br>'
        'untuk Rekomendasi Pengendalian'
        '</div>'
        '<div style="font-size:11px;color:#4b5563;letter-spacing:.08em;'
        'text-transform:uppercase;margin-bottom:10px">'
        'Riset Tematik &nbsp;·&nbsp; UPN Veteran Jawa Timur &nbsp;·&nbsp; 2026'
        '</div>'
        '<div style="display:flex;justify-content:center;gap:7px;flex-wrap:wrap">'
        + "".join(
            f'<span style="background:#1a1a1a;border:1px solid #262626;border-radius:99px;'
            f'padding:3px 11px;font-size:11px;color:#6b7280">{b}</span>'
            for b in ["EfficientNet-B0", "Grad-CAM XAI", "Leaf Miner", "Karat Daun", "Phoma Blight"]
        )
        + '</div></div>',
        unsafe_allow_html=True
    )


# ── Halaman 1: Upload ─────────────────────────────────────────
def page_upload(model, thresholds):
    render_header()

    st.markdown(
        '<div style="font-size:11px;font-weight:700;color:#6b7280;letter-spacing:.1em;'
        'text-transform:uppercase;margin-bottom:8px;display:flex;align-items:center;gap:7px">'
        '<span style="width:7px;height:7px;border-radius:50%;background:#3b82f6;'
        'display:inline-block"></span>Select an Image</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Drag and drop file here · JPG, JPEG, PNG",
        type=["jpg", "jpeg", "png"],
        label_visibility="visible",
    )

    if uploaded is not None:
        pil_image = Image.open(uploaded).convert("RGB")
        col_img, col_side = st.columns([3, 2], gap="large")

        with col_img:
            st.image(pil_image, caption="Uploaded Image", use_container_width=True)

        with col_side:
            st.markdown(
                f'<div style="margin-top:16px;background:#161616;border:1px solid #262626;'
                f'border-radius:10px;padding:14px 16px;margin-bottom:16px">'
                f'<div style="font-size:11px;color:#6b7280;margin-bottom:3px">File</div>'
                f'<div style="font-size:13px;font-weight:600;color:#d1d5db">{uploaded.name}</div>'
                f'<div style="font-size:11px;color:#4b5563;margin-top:2px">'
                f'{uploaded.size // 1024} KB</div></div>',
                unsafe_allow_html=True
            )
            st.markdown(
                '<div style="background:linear-gradient(135deg,#1d4ed8,#2563eb);'
                'border-radius:8px;padding:1px"></div>',
                unsafe_allow_html=True
            )
            run = st.button("🚀  Run Detection", use_container_width=True)

        if run:
            with st.spinner("Menganalisis gambar..."):
                tfm        = get_transform()
                img_tensor = tfm(pil_image).unsqueeze(0).to(DEVICE)
                probs      = run_predict(model, img_tensor)
                results    = {
                    lbl: {
                        "prob":     float(probs[i]),
                        "detected": bool(probs[i] >= thresholds.get(lbl, 0.5)),
                    }
                    for i, lbl in enumerate(LABEL_COLS)
                }
                detected = [l for l, v in results.items() if v["detected"]]
                gc       = GradCAM(model)
                heatmaps = {}
                for lbl in LABEL_COLS:
                    _t = tfm(pil_image).unsqueeze(0).to(DEVICE)
                    heatmaps[lbl] = arr_to_b64(
                        make_heatmap(pil_image, gc.generate(_t, LABEL_COLS.index(lbl)))
                    )
                # Simpan ke session state lalu pindah halaman
                st.session_state.update({
                    "results":  results,
                    "detected": detected,
                    "heatmaps": heatmaps,
                    "page":     "result",
                })
                st.rerun()

    _footer()


# ── Halaman 2: Hasil ──────────────────────────────────────────
def page_result():
    render_header()

    results  = st.session_state["results"]
    detected = st.session_state["detected"]
    heatmaps = st.session_state["heatmaps"]

    # Tombol kembali
    if st.button("← Analisis Gambar Baru"):
        st.session_state["page"] = "upload"
        st.rerun()

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Status banner
    if not detected:
        st.markdown(
            '<div style="text-align:center;padding:28px 20px;background:#071a0e;'
            'border:1px solid #14532d;border-radius:12px;margin-bottom:20px">'
            '<div style="font-size:38px;margin-bottom:8px">&#x2705;</div>'
            '<div style="font-size:20px;font-weight:800;color:#4ade80;margin-bottom:5px">'
            'Daun Sehat</div>'
            '<div style="font-size:12px;color:#6b7280">'
            'Tidak ada tanda-tanda penyakit yang terdeteksi.</div></div>',
            unsafe_allow_html=True
        )
    else:
        names = " &middot; ".join(DISEASE_INFO[l]["label"] for l in detected)
        st.markdown(
            '<div style="background:#1c0808;border:1px solid #7f1d1d;border-radius:10px;'
            'padding:12px 16px;display:flex;align-items:center;gap:10px;margin-bottom:20px">'
            '<span style="font-size:20px">&#x26A0;&#xFE0F;</span>'
            '<div>'
            '<div style="font-size:13px;font-weight:700;color:#fca5a5">Penyakit Terdeteksi</div>'
            f'<div style="font-size:12px;color:#9ca3af">{names}</div>'
            '</div></div>',
            unsafe_allow_html=True
        )

    # Grid probabilitas
    _sec_title("Probabilitas Deteksi")
    cols = st.columns(3)
    for i, lbl in enumerate(LABEL_COLS):
        info  = DISEASE_INFO[lbl]
        r     = results[lbl]
        prob  = r["prob"]
        det   = r["detected"]
        color = "#ef4444" if det else info["warna"]
        bg    = "#1c0808" if det else "#0d1117"
        bdr   = "#7f1d1d" if det else "#1f2937"
        sts   = "Terdeteksi" if det else "Aman"
        with cols[i]:
            st.markdown(
                f'<div style="background:{bg};border:1px solid {bdr};border-radius:10px;'
                f'padding:16px">'
                f'<div style="font-size:11px;font-weight:600;color:#9ca3af;margin-bottom:6px">'
                f'{info["label"]}</div>'
                f'<div style="font-size:30px;font-weight:800;color:{color};'
                f'line-height:1;margin-bottom:8px">{prob:.0%}</div>'
                f'<div style="background:#1f2937;border-radius:99px;height:5px;margin-bottom:5px">'
                f'<div style="width:{prob*100:.1f}%;background:{color};height:5px;'
                f'border-radius:99px"></div></div>'
                f'<div style="font-size:11px;font-weight:700;color:{color}">{sts}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    # Grad-CAM
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    _sec_title("Visualisasi Grad-CAM")
    st.markdown(
        '<div style="font-size:12px;color:#6b7280;margin-top:-8px;margin-bottom:12px">'
        'Area merah/kuning = bagian daun yang paling berpengaruh pada hasil deteksi.'
        '</div>',
        unsafe_allow_html=True
    )
    cam_labels = detected if detected else LABEL_COLS
    cam_cols   = st.columns(len(cam_labels))
    for i, lbl in enumerate(cam_labels):
        info = DISEASE_INFO[lbl]
        with cam_cols[i]:
            st.markdown(
                f'<img src="data:image/png;base64,{heatmaps[lbl]}" '
                f'style="width:100%;max-width:220px;display:block;margin:0 auto;'
                f'border-radius:8px;border:1px solid #1f2937">',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div style="text-align:center;font-size:11px;font-weight:700;'
                f'color:{info["warna"]};text-transform:uppercase;'
                f'letter-spacing:.06em;margin-top:6px">{info["label"]}</div>',
                unsafe_allow_html=True
            )

    # Rekomendasi
    if detected:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        _sec_title("Rekomendasi Penanganan")
        for lbl in sorted(detected, key=lambda l: results[l]["prob"], reverse=True):
            info  = DISEASE_INFO[lbl]
            prob  = results[lbl]["prob"]
            li    = "".join(
                f'<li style="font-size:12px;color:#d1d5db;line-height:1.9">{t}</li>'
                for t in info["tindakan"]
            )
            st.markdown(
                f'<div style="background:#0d1117;border:1px solid #1f2937;'
                f'border-radius:10px;padding:18px 20px;margin-bottom:12px">'
                f'<div style="font-size:14px;font-weight:700;color:{info["warna"]};'
                f'margin-bottom:2px">{info["label"]}'
                f'<span style="font-weight:400;font-size:11px;color:#6b7280">'
                f' &mdash; {prob:.0%} confidence</span></div>'
                f'<div style="font-size:11px;color:#6b7280;font-style:italic;'
                f'margin-bottom:10px">{info["latin"]}</div>'
                f'<div style="font-size:12px;color:#9ca3af;line-height:1.6;'
                f'background:#111827;border-radius:6px;padding:10px 12px;margin-bottom:12px">'
                f'<b style="color:#d1d5db">Gejala:</b> {info["gejala"]}</div>'
                f'<div style="font-size:11px;font-weight:700;color:#6b7280;'
                f'text-transform:uppercase;letter-spacing:.05em;margin-bottom:5px">'
                f'Langkah Penanganan</div>'
                f'<ul style="margin:0;padding-left:18px">{li}</ul>'
                f'</div>',
                unsafe_allow_html=True
            )

    _footer()


# ── Helper ────────────────────────────────────────────────────
def _sec_title(text):
    st.markdown(
        f'<div style="font-size:11px;font-weight:700;color:#4b5563;text-transform:uppercase;'
        f'letter-spacing:.1em;margin-bottom:10px">{text}</div>',
        unsafe_allow_html=True
    )

def _footer():
    st.markdown(
        '<div style="text-align:center;font-size:11px;color:#1f2937;'
        'padding:28px 0 8px;margin-top:48px;border-top:1px solid #161616">'
        'Penelitian Tematik UPN Veteran Jawa Timur 2026 &nbsp;&middot;&nbsp;'
        'Kelompok Riset SINERGI-AIoT &nbsp;&middot;&nbsp; EfficientNet-B0 + Grad-CAM'
        '</div>',
        unsafe_allow_html=True
    )


# ── Entry point ───────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Deteksi Penyakit Daun Kopi",
        page_icon="🌿",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    if "page" not in st.session_state:
        st.session_state["page"] = "upload"

    model, thresholds = load_model()

    if st.session_state["page"] == "upload":
        if model is None:
            render_header()
            st.error("Model belum tersedia. Jalankan: python train_effnet.py --config config.yaml")
        else:
            page_upload(model, thresholds)
    else:
        page_result()


if __name__ == "__main__":
    main()
