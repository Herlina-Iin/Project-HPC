"""Aplikasi demo skrining awal TB (Streamlit). Jalankan:  streamlit run app.py
Alat bantu prioritisasi untuk pembelajaran; tidak divalidasi secara klinis dan bukan alat diagnosis."""
import os, json, time
from pathlib import Path
import numpy as np, pandas as pd, psutil, torch
import streamlit as st
from PIL import Image
import engine

st.set_page_config(page_title="Skrining Awal TB - Demo HPC", layout="wide")
DISCLAIMER = "Sistem ini adalah alat bantu prioritisasi untuk pembelajaran. Bukan alat diagnosis dan belum divalidasi secara klinis."
CORES = os.cpu_count() or 1
HAS_GPU = torch.cuda.is_available()
BASE = dict(bs=32, workers=0, pin=False, amp=False, cl=False, cache=False)

st.title("Skrining Awal Tuberkulosis dari Rontgen Dada")
st.warning(DISCLAIMER)

# ---------------- sidebar ----------------
sb = st.sidebar
hasil = sb.text_input("Folder hasil notebook (berisi meta_demo.json dan *_best.pt)", "hasil")
meta_path = Path(hasil) / "meta_demo.json"
if not meta_path.exists():
    st.error(f"{meta_path} tidak ditemukan. Jalankan notebook dulu, lalu isi folder hasil di sidebar."); st.stop()
meta = json.loads(meta_path.read_text())
IMG = meta["img_size"]
avail = [m for m in meta["models"] if (Path(hasil) / meta["models"][m]).exists()]
model_name = sb.selectbox("Model", avail, index=avail.index(meta["main_model"]) if meta["main_model"] in avail else 0)
backends = ["CPU 1 thread", f"CPU multi-thread ({CORES} core)"] + (["GPU NVIDIA (CUDA)"] if HAS_GPU else [])
backend = sb.radio("Backend", backends)
if not HAS_GPU: sb.caption("GPU CUDA tidak terdeteksi di perangkat ini.")
versi = sb.radio("Versi", ["baseline", "optimasi"], horizontal=True)
thr_val = meta["thresholds"][model_name]
thr = sb.slider("Threshold prioritas tinggi", 0.0, 1.0, float(thr_val), 0.01, help="Default: dipilih dari validation set agar recall TB memenuhi target.")
sb.caption(f"Perangkat: {CORES} core CPU" + (f", {torch.cuda.get_device_name(0)}" if HAS_GPU else ""))

kind = "cpu1" if backend.startswith("CPU 1") else ("gpu" if backend.startswith("GPU") else "cpuN")
device = torch.device("cuda") if kind == "gpu" else torch.device("cpu")
def cfg_for(kind, versi):
    if versi == "baseline":
        return dict(threads=1 if kind == "cpu1" else CORES, **BASE)
    o = dict(meta.get("opt_config", {}).get(kind, {}))
    c = dict(bs=o.get("bs", 32), pin=bool(o.get("pin", kind == "gpu")), amp=bool(o.get("amp", kind == "gpu")),
             cl=bool(o.get("cl", True)), cache=bool(o.get("cache", True)))
    if kind == "cpu1": c.update(threads=1, workers=0)
    elif kind == "cpuN": w = 1 if CORES > 2 else 0; c.update(threads=max(1, CORES - w), workers=w)
    else: c.update(threads=CORES, workers=min(4, CORES))
    return c
CFG = cfg_for(kind, versi)
sb.json({"konfigurasi": CFG})

@st.cache_resource
def get_model(hasil, name): return engine.load_model(hasil, name)
model = get_model(hasil, model_name)

if "history" not in st.session_state: st.session_state.history = []

tab_q, tab_1, tab_cmp = st.tabs(["Antrean skrining", "Satu citra", "Perbandingan"])

# ---------------- antrean ----------------
with tab_q:
    c1, c2, c3 = st.columns([3, 1, 1])
    folder = c1.text_input("Folder berisi citra rontgen (antrean)", "")
    n_req = c2.number_input("Ukuran antrean (0 = semua)", min_value=0, value=0, step=100,
                            help="Bila lebih besar dari jumlah citra di folder, citra diulang sampai ukuran tercapai.")
    start = c3.button("Mulai", type="primary", width="stretch")
    ph_status = st.empty(); ph_prog = st.empty(); ph_metrics = st.empty(); ph_table = st.empty(); ph_final = st.empty()
    if start:
        if not folder or not Path(folder).is_dir(): st.error("Folder tidak ditemukan."); st.stop()
        paths = engine.list_images(folder)
        if not paths: st.error("Tidak ada citra (.png/.jpg) di folder."); st.stop()
        n = len(paths) if n_req == 0 else int(n_req)
        order = engine.make_order(len(paths), n)
        cache, t_cache = None, 0.0
        if CFG["cache"]:
            bar = ph_status.progress(0.0, text="Menyiapkan cache resize (satu kali, tidak dihitung dalam waktu antrean)")
            t0 = time.perf_counter(); cache = engine.build_cache(paths, IMG, lambda f: bar.progress(f, text="Menyiapkan cache resize")); t_cache = time.perf_counter() - t0
        ph_status.info(f"{backend} | {versi} | {model_name} | {n} citra" + (f" | cache {t_cache:.1f} detik" if cache is not None else ""))
        scores = np.full(len(paths), np.nan); counts = np.zeros(len(paths))
        rows, t_last, elapsed, done, peak_ram = [], 0.0, 0.0, 0, 0.0
        gen = engine.run_queue_iter(model, paths, order, cache, device, IMG, CFG["threads"], CFG["bs"], CFG["workers"], CFG["pin"], CFG["amp"], CFG["cl"])
        ranking = {}
        for done, idx, p, elapsed in gen:
            for k, s in zip(idx, p): ranking[k] = float(s)
            peak_ram = max(peak_ram, engine.ram_mb())
            if elapsed - t_last >= 0.3 or done == n:
                t_last = elapsed; thr_img = done / elapsed; eta = (n - done) / thr_img if thr_img else 0
                ph_prog.progress(done / n, text=f"{done}/{n} citra")
                with ph_metrics.container():
                    m = st.columns(6)
                    m[0].metric("Citra/detik", f"{thr_img:.1f}"); m[1].metric("Sisa antrean", n - done)
                    m[2].metric("Perkiraan selesai", f"{eta:.0f} dtk"); m[3].metric("Berjalan", f"{elapsed:.1f} dtk")
                    m[4].metric("RAM", f"{peak_ram:.0f} MB"); v = engine.vram_mb(device); m[5].metric("VRAM puncak", f"{v:.0f} MB" if v is not None else "n/a")
                top = sorted(ranking.items(), key=lambda kv: -kv[1])[:25]
                ph_table.dataframe(pd.DataFrame([dict(peringkat=i + 1, file=Path(paths[k]).name, skor_TB=round(s, 4),
                                   prioritas="TINGGI" if s >= thr else "rendah") for i, (k, s) in enumerate(top)]), hide_index=True, width="stretch")
        full = pd.DataFrame([dict(file=Path(paths[k]).name, skor_TB=s, prioritas="TINGGI" if s >= thr else "rendah") for k, s in ranking.items()]).sort_values("skor_TB", ascending=False)
        n_high = int((full.skor_TB >= thr).sum())
        st.session_state.history.append(dict(backend=backend, versi=versi, model=model_name, n_citra=n, waktu_s=round(elapsed, 2),
                                             throughput=round(n / elapsed, 1), ram_mb=round(peak_ram), vram_mb=engine.vram_mb(device), cache_s=round(t_cache, 1)))
        with ph_final.container():
            st.success(f"Selesai: {n} citra dalam {elapsed:.1f} detik ({n/elapsed:.1f} citra/detik). {n_high} citra berprioritas tinggi untuk dibaca lebih dulu.")
            st.caption(DISCLAIMER)
            st.download_button("Unduh daftar prioritas (CSV)", full.to_csv(index=False), "daftar_prioritas.csv", "text/csv")

# ---------------- satu citra ----------------
with tab_1:
    up = st.file_uploader("Unggah satu rontgen dada", type=["png", "jpg", "jpeg"])
    use_cam = st.checkbox("Tampilkan Grad-CAM (waktunya dihitung terpisah)")
    if up is not None:
        pil = Image.open(up)
        r = engine.predict_single(model, model_name, pil, IMG, device, CFG["threads"], with_cam=use_cam)
        a, b = st.columns(2)
        a.image(pil.convert("L"), caption="Citra masukan", width="stretch")
        a.metric("Skor kemungkinan TB", f"{r['skor']:.3f}"); a.metric("Waktu proses (baca + inferensi)", f"{r['waktu_s']*1000:.0f} ms")
        a.write("**Prioritas: TINGGI** (rujuk ke pemeriksaan konfirmasi)" if r["skor"] >= thr else "**Prioritas: rendah**")
        if use_cam:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            g = np.asarray(pil.convert("L").resize((IMG, IMG))); fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(g, cmap="gray"); ax.imshow(r["cam"], cmap="jet", alpha=0.4); ax.axis("off"); b.pyplot(fig)
            b.metric("Waktu Grad-CAM", f"{r['waktu_gradcam_s']*1000:.0f} ms")
        st.caption(DISCLAIMER)

# ---------------- perbandingan ----------------
with tab_cmp:
    st.subheader("Hasil run pada sesi ini")
    if st.session_state.history:
        H = pd.DataFrame(st.session_state.history); st.dataframe(H, hide_index=True, width="stretch")
        g = H.groupby(["backend", "n_citra", "versi"]).waktu_s.last().unstack("versi")
        if {"baseline", "optimasi"} <= set(g.columns):
            g = g.dropna(); g["speedup"] = g.baseline / g.optimasi; st.dataframe(g.round(2), width="stretch")
        if st.button("Hapus riwayat sesi"): st.session_state.history = []; st.rerun()
    else:
        st.info("Jalankan antrean dengan versi baseline lalu optimasi (backend dan ukuran antrean sama) untuk melihat perbandingannya.")
    st.subheader("Hasil benchmark dari notebook")
    for fn, title in [("eksperimen_E_waktu.csv", "Eksperimen E: waktu penyelesaian antrean"), ("eksperimen_E_kualitas.csv", "Eksperimen E: kualitas (recall TB)"),
                      ("latensi_satu_citra.csv", "Latensi satu citra"), ("eksperimen_A_hardware.csv", "Eksperimen A: konfigurasi hardware")]:
        f = Path(hasil) / fn
        if f.exists(): st.markdown(f"**{title}**"); st.dataframe(pd.read_csv(f).round(3), hide_index=True, width="stretch")
    for png in ["eksperimen_E.png", "eksperimen_A.png", "eksperimen_B.png", "profiling_breakdown_tahap.png"]:
        if (Path(hasil) / png).exists(): st.image(str(Path(hasil) / png))
    st.caption(DISCLAIMER)
