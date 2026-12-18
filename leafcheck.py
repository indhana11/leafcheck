import numpy as np
import streamlit as st
from PIL import Image

def rgb_to_hsv(rgb):
    """RGB (0-255) -> H (0-360), S (0-1), V (0-1), dihitung manual"""
    x = rgb.astype(np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    ada = d > 0
    m_r = ada & (mx == r)
    m_g = ada & (mx == g) & ~m_r
    m_b = ada & ~m_r & ~m_g
    h[m_r] = ((g - b)[m_r] / d[m_r]) % 6
    h[m_g] = (b - r)[m_g] / d[m_g] + 2
    h[m_b] = (r - g)[m_b] / d[m_b] + 4
    h *= 60
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0)
    return h, s, mx


def segmentasi_warna(rgb):
    """
    Pisahkan piksel daun hijau (sehat) dan piksel cokelat/kuning (sakit) lewat rentang Hue.
    Piksel terlalu pucat atau terlalu gelap diabaikan (S <= 0.25 atau V <= 0.2).
    """
    h, s, v = rgb_to_hsv(rgb)
    valid = (s > 0.25) & (v > 0.2)
    hijau = valid & (h >= 62) & (h <= 170)
    sakit = valid & (h >= 18) & (h < 62)
    return hijau, sakit


def persen_sakit(hijau, sakit):
    total = hijau.sum() + sakit.sum()
    if total == 0:
        return None
    return sakit.sum() / total * 100


def klasifikasi(persen, batas_ringan, batas_parah):
    if persen < batas_ringan:
        return "Sehat"
    if persen < batas_parah:
        return "Sakit ringan"
    return "Sakit parah"


def overlay(roi, hijau, sakit):
    """Hijau tetap, area sakit merah, sisanya digelapkan"""
    out = (roi * 0.3).astype(np.uint8)
    out[hijau] = roi[hijau]
    out[sakit] = [255, 0, 0]
    return out


def gambar_area(rgb, my, mx):
    """Gambar kotak kuning yang menandai area analisis (ROI)"""
    out = rgb.copy()
    t, l = rgb.shape[:2]
    kuning = [255, 220, 0]
    out[my:my + 3, mx:l - mx] = kuning
    out[t - my - 3:t - my, mx:l - mx] = kuning
    out[my:t - my, mx:mx + 3] = kuning
    out[my:t - my, l - mx - 3:l - mx] = kuning
    return out


st.set_page_config(page_title="LeafCheck", layout="wide")
st.title("🍃 LeafCheck")
st.caption("Indikasi penyakit daun tomat berbasis pengolahan citra digital.")

menu = st.sidebar.radio("Menu", ["1. Input", "2. Proses", "3. Hasil"])
file = st.sidebar.file_uploader("Upload foto daun tomat", type=["jpg", "jpeg", "png"])
batas_ringan = 5
batas_parah = 15
margin = 10

if file is None:
    st.info("Upload foto daun tomat di sidebar untuk mulai.")
    st.stop()

pil = Image.open(file).convert("RGB")
pil.thumbnail((400, 400))
rgb = np.array(pil)
tinggi, lebar = rgb.shape[:2]
my, mx = int(tinggi * margin / 100), int(lebar * margin / 100)
roi = rgb[my:tinggi - my, mx:lebar - mx]      # area analisis (ROI)
hijau, sakit = segmentasi_warna(roi)
persen = persen_sakit(hijau, sakit)

if persen is None:
    st.error("Tidak ada daun terdeteksi. Pakai foto daun yang lebih jelas dan terang.")
    st.stop()

kelas = klasifikasi(persen, batas_ringan, batas_parah)

if menu == "1. Input":
    st.subheader("Foto input")
    st.image(gambar_area(rgb, my, mx), width=400, caption="Kotak kuning = area yang dianalisis")
    st.write(f"Ukuran: {rgb.shape[1]} x {rgb.shape[0]} piksel")

elif menu == "2. Proses":
    st.subheader("Tahapan proses")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**1. Citra asli + area analisis**")
        st.image(gambar_area(rgb, my, mx), width="stretch")
    with c2:
        st.markdown("**2. Mask hijau (sehat)**")
        st.image((hijau * 255).astype(np.uint8), width="stretch")
    with c3:
        st.markdown("**3. Mask cokelat/kuning (sakit)**")
        st.image((sakit * 255).astype(np.uint8), width="stretch")
    with c4:
        st.markdown("**4. Hasil tumpang tindih**")
        st.image(overlay(roi, hijau, sakit), width="stretch")
    st.write(f"Piksel hijau: **{int(hijau.sum())}** | Piksel sakit: **{int(sakit.sum())}** | "
             f"Persentase area sakit: **{persen:.1f}%**")
    
else:
    st.subheader("Hasil klasifikasi")
    tampil = {"Sehat": st.success, "Sakit ringan": st.warning, "Sakit parah": st.error}
    tampil[kelas](f"Indikasi: **{kelas}**")
    m1, m2 = st.columns(2)
    m1.metric("Area sakit", f"{persen:.1f}%")
    m2.metric("Batas (ringan / parah)", f"{batas_ringan}% / {batas_parah}%")
    st.image(overlay(roi, hijau, sakit), width=400, caption="Merah = area terindikasi sakit")
    