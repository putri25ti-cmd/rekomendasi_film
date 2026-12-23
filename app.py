# app.py
# Antarmuka Streamlit. Semua perhitungan matriks dipanggil dari core.py (ditulis manual).
# pandas dipakai HANYA untuk menampilkan tabel, matplotlib HANYA untuk grafik.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Rekomendasi Film - Aljabar Matriks", page_icon="🎬", layout="wide")

BOBOT_CADANGAN = [0.5, 0.3, 0.2]
NAMA_FITUR = ["Kecocokan genre", "Rating pengguna mirip", "Popularitas"]
UTAMA = ":green[FITUR UTAMA]"
EKSPLORASI = ":orange[MODUL EKSPLORASI]"


# ---------- Fungsi bantu tampilan ----------
def teks_matriks(M, baris, kolom, desimal=2):
    """Matriks -> tabel teks polos. NaN (belum dirating) ditampilkan '-'."""
    isi = [["-" if core.is_nan(x) else f"{x:.{desimal}f}" for x in r] for r in M]
    return pd.DataFrame(isi, index=baris, columns=kolom)


def css_sel(x, vmin, vmax, cmap):
    """CSS satu sel: warna latar mengikuti nilai, warna teks menyesuaikan agar terbaca.
    Sel kosong (NaN) = abu-abu muda dengan teks abu-abu."""
    if x is None or core.is_nan(x):
        return "background-color:#EDEDED;color:#8A8A8A;"
    t = min(max((x - vmin) / (vmax - vmin), 0.0), 1.0)
    r, g, b, _ = plt.get_cmap(cmap)(0.12 + 0.73 * t)       # hindari warna terlalu putih/gelap
    terang = 0.299 * r + 0.587 * g + 0.114 * b
    teks = "#FFFFFF" if terang < 0.55 else "#111111"
    return f"background-color:{matplotlib.colors.to_hex((r, g, b))};color:{teks};"


def tabel_warna(M, baris, kolom, desimal=0, vmin=1, vmax=5, cmap="Blues"):
    """Matriks -> tabel berwarna (makin besar makin pekat). NaN tampil '-' di sel abu-abu.
    Jika pewarnaan gagal, kembali ke tabel polos."""
    teks = teks_matriks(M, baris, kolom, desimal)
    try:
        css = pd.DataFrame([[css_sel(x, vmin, vmax, cmap) for x in r] for r in M],
                           index=baris, columns=kolom)
        return teks.style.apply(lambda _: css, axis=None)
    except Exception:
        return teks


def ke_matriks(df):
    """DataFrame hasil editor -> list of lists float. Return None jika ada sel kosong."""
    M = [[float(x) for x in r] for r in df.values.tolist()]
    if any(core.is_nan(x) for r in M for x in r):
        return None
    return M


def alasan(fitur, w):
    """Kalimat singkat: fitur mana yang paling besar menyumbang skor (w_i x f_i)."""
    kontribusi = [w[i] * fitur[i] for i in range(3)]
    terbesar = max(range(3), key=lambda i: kontribusi[i])
    return f"Faktor terkuat: {NAMA_FITUR[terbesar].lower()} (menyumbang {kontribusi[terbesar]:.2f} dari skor)."


# ---------- Judul dan panduan ----------
st.title("🎬 Rekomendasi Film dengan Aljabar Matriks")
st.write("Pilih pengguna di panel kiri, lalu lihat 3 film yang paling cocok untuknya. "
         "Tab lain menunjukkan perhitungan di balik hasil itu.")
with st.expander("Cara membaca aplikasi ini"):
    st.markdown(
        "1. **Rekomendasi**: hasil akhir dan alasannya.\n"
        "2. **Data & Matriks**: tabel rating, di mana sel kosong = belum menonton.\n"
        "3. **Bobot**: cara bobot kriteria dicari dengan sistem persamaan linier.\n"
        "4. **Eksplorasi**: determinan dan eigen, hanya demonstrasi konsep.\n\n"
        f"Label {UTAMA} berarti konsep itu dipakai langsung untuk menghitung rekomendasi. "
        f"Label {EKSPLORASI} berarti hanya contoh pendamping, tidak memengaruhi hasil."
    )
with st.expander("Istilah singkat"):
    st.markdown(
        "- **Matriks**: tabel angka. Di sini baris = pengguna dan kolom = film.\n"
        "- **Cosine similarity**: ukuran kemiripan selera dua pengguna. 1 = sangat mirip.\n"
        "- **SPL / OBE**: cara menemukan angka bobot dari beberapa persamaan lewat langkah-langkah baris.\n"
        "- **Determinan**: angka penentu apakah sistem persamaan punya satu jawaban pasti. Jika 0, tidak.\n"
        "- **Eigen**: arah khusus yang tidak berubah saat dikalikan matriks."
    )

# ---------- Sidebar: data dan pengaturan ----------
st.sidebar.header("Pengaturan")
nama_target = None  # diisi setelah data dibaca

st.sidebar.subheader("Data")
up_r = st.sidebar.file_uploader("Upload ratings.csv", type="csv",
                                help="Kosongkan untuk memakai data/ratings.csv bawaan.")
up_p = st.sidebar.file_uploader("Upload preferensi_genre.csv", type="csv",
                                help="Kosongkan untuk memakai data/preferensi_genre.csv bawaan.")

try:
    if up_r is not None:
        pengguna, film, R = core.baca_rating_teks(up_r.getvalue().decode("utf-8"))
    else:
        pengguna, film, R = core.baca_rating_csv("data/ratings.csv")
    if up_p is not None:
        _, genre, pref = core.baca_rating_teks(up_p.getvalue().decode("utf-8"))
    else:
        _, genre, pref = core.baca_rating_csv("data/preferensi_genre.csv")
except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

if len(pref) != len(R) or len(pref[0]) != len(R[0]):
    st.error("Ukuran preferensi_genre.csv harus sama dengan ratings.csv "
             "(pengguna yang sama, film ke-j bergenre ke-j).")
    st.stop()

st.sidebar.subheader("Pengguna")
nama_target = st.sidebar.selectbox("Pengguna target", pengguna, index=min(7, len(pengguna) - 1),
                                   help="Rekomendasi dibuat untuk pengguna ini.")
target = pengguna.index(nama_target)
k = st.sidebar.slider("Jumlah pengguna mirip", 1, 5, 2,
                      help="Berapa banyak pengguna paling mirip yang ratingnya dipakai.")
jumlah_top = st.sidebar.slider("Jumlah rekomendasi", 1, 5, 3)

tab_rek, tab_data, tab_bobot, tab_eks = st.tabs([
    "🎯 Rekomendasi", "📊 Data & Matriks", "⚖️ Bobot (SPL & OBE)", "🔬 Eksplorasi"])
m, n = core.ukuran(R)

# =====================================================================
# TAB BOBOT dikerjakan lebih dulu karena bobot w dipakai tab Rekomendasi
# =====================================================================
w = list(BOBOT_CADANGAN)
sumber_w = "bobot cadangan (0,5; 0,3; 0,2)"
with tab_bobot:
    st.subheader("Mencari bobot kriteria")
    st.caption(f"{UTAMA} · SPL dan OBE (eliminasi Gauss-Jordan manual)")
    st.write("Skor film dihitung dari 3 kriteria. Seberapa penting tiap kriteria ditentukan oleh bobot "
             "w, dan bobot itu dicari dengan menyelesaikan sistem persamaan **A·w = b**.")
    st.info("Angka di bawah adalah **skenario** untuk demonstrasi, bukan hasil belajar dari data. "
            "Tiap baris adalah satu film acuan: nilai 3 kriterianya, dan nilai akhir yang diinginkan (b).")
    kolom_a = st.columns(2)
    with kolom_a[0]:
        st.markdown("**Matriks A** (kriteria tiap film acuan)")
        A_df = st.data_editor(
            pd.DataFrame([[5.0, 4.0, 3.0], [3.0, 5.0, 4.0], [4.0, 2.0, 5.0]],
                         columns=NAMA_FITUR, index=["Acuan 1", "Acuan 2", "Acuan 3"]),
            key="editor_A")
    with kolom_a[1]:
        st.markdown("**Vektor b** (nilai akhir)")
        b_df = st.data_editor(pd.DataFrame({"b": [4.3, 3.8, 3.6]}, index=["Acuan 1", "Acuan 2", "Acuan 3"]),
                              key="editor_b")
    A = ke_matriks(A_df)
    b = ke_matriks(b_df)
    if A is None or b is None:
        st.warning("Ada sel kosong pada A atau b. Lengkapi dulu.")
    else:
        b = [r[0] for r in b]
        d = core.det3(A)
        hasil = core.gauss_jordan(A, b)
        k1, k2, k3 = st.columns(3)
        k1.metric("Determinan A", f"{d:.2f}")
        k2.metric("Jenis solusi", hasil["jenis"])
        k3.metric("Rank", hasil["rank"])
        if abs(d) < 1e-9:
            st.error("det(A) = 0: matriks singular, sistem tidak punya solusi tunggal "
                     "(ada kriteria yang bergantung pada kriteria lain).")
        else:
            st.success("det(A) ≠ 0: matriks non-singular, sistem punya tepat satu solusi.")

        with st.expander("Langkah OBE satu per satu"):
            for no, (ket, mat) in enumerate(hasil["langkah"]):
                st.markdown(f"**[{no}] {ket}**")
                st.dataframe(teks_matriks(mat, [f"R{i+1}" for i in range(len(mat))],
                                          ["w1", "w2", "w3", "b"], 4))

        if hasil["jenis"] == "tunggal":
            w_hit = hasil["solusi"]
            Aw = core.kali_matriks(A, [[x] for x in w_hit])
            galat = max(abs(Aw[i][0] - b[i]) for i in range(3))
            ok_positif = all(x >= -1e-9 for x in w_hit)
            ok_jumlah = abs(sum(w_hit) - 1) < 1e-6
            st.markdown("**Bobot hasil SPL**")
            kw = st.columns(3)
            for i in range(3):
                kw[i].metric(NAMA_FITUR[i], f"{w_hit[i]:.3f}")
            st.caption(f"Verifikasi A·w ≈ b: galat maksimum {galat:.2e}. "
                       f"Semua w ≥ 0: {'ya' if ok_positif else 'tidak'}. Jumlah w = {sum(w_hit):.4f}.")
            if ok_positif and ok_jumlah:
                w = w_hit
                sumber_w = "hasil SPL pada tab ini"
            else:
                st.warning("Bobot tidak valid (ada yang negatif atau jumlahnya bukan 1), "
                           "maka rekomendasi memakai bobot cadangan.")
        elif hasil["jenis"] == "tak hingga":
            st.warning("Solusi tak hingga banyak (rank lebih kecil dari jumlah kriteria). "
                       "Rekomendasi memakai bobot cadangan.")
        else:
            st.error("Sistem tidak punya solusi (kontradiksi). Rekomendasi memakai bobot cadangan.")

# =====================================================================
# TAB REKOMENDASI
# =====================================================================
with tab_rek:
    belum_idx = [j for j in range(n) if core.is_nan(R[target][j])]
    tetangga = [j for j, _ in core.pengguna_termirip(R, target, k)]

    st.subheader(f"Rekomendasi untuk {nama_target}")
    st.caption(f"{UTAMA} · ruang vektor (cosine similarity) dan transformasi linier (skor = F·w)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Film sudah dirating", n - len(belum_idx))
    c2.metric("Film belum ditonton", len(belum_idx))
    c3.metric("Pengguna paling mirip", ", ".join(pengguna[t] for t in tetangga) or "-")

    if not belum_idx:
        st.info("Pengguna ini sudah merating semua film, tidak ada yang bisa direkomendasikan.")
    else:
        semua, _ = core.rekomendasi(R, pref, target, w, k, top=len(belum_idx))
        top = semua[:jumlah_top]
        if not tetangga:
            st.warning("Tidak ada pengguna yang cukup mirip (film bersama kurang dari 2). "
                       "Fitur 'rating pengguna mirip' memakai rata-rata semua pengguna.")
        if len(belum_idx) < jumlah_top:
            st.info(f"Film yang belum ditonton hanya {len(belum_idx)}, jadi rekomendasi lebih sedikit.")

        st.markdown(f"### 🏆 Top {len(top)} untuk {nama_target}")
        for mulai in range(0, len(top), 3):
            kolom = st.columns(3)
            for pos, (j, skor, fitur) in enumerate(top[mulai:mulai + 3]):
                with kolom[pos]:
                    with st.container(border=True):
                        st.markdown(f"#### #{mulai + pos + 1} {film[j]}")
                        st.metric("Skor (maks 5)", f"{skor:.2f}")
                        for i in range(3):
                            st.progress(min(max(fitur[i] / 5, 0.0), 1.0),
                                        text=f"{NAMA_FITUR[i]}: {fitur[i]:.2f}")
                        st.caption(alasan(fitur, w))

        with st.expander("Skor semua film yang belum ditonton"):
            fig, ax = plt.subplots(figsize=(6, 0.45 * len(semua) + 1))
            ax.barh([film[j] for j, _, _ in semua][::-1], [s for _, s, _ in semua][::-1])
            ax.set_xlabel("Skor rekomendasi")
            ax.set_xlim(0, 5)
            st.pyplot(fig)

        st.markdown("### Bagaimana hasil ini dihitung?")
        with st.expander("Langkah 1 · Siapa yang seleranya mirip? (cosine similarity)"):
            st.write("Selera tiap pengguna dianggap sebagai vektor rating. Makin searah dua vektor, "
                     "makin mirip selera mereka. Hanya film yang sama-sama dirating yang dihitung "
                     "(minimal 2 film).")
            st.latex(r"\cos(a,b)=\frac{a\cdot b}{\|a\|\,\|b\|}")
            baris_sim, nilai_cos = [], []
            for j in range(m):
                if j == target:
                    continue
                h = core.cosine_pengguna(R[target], R[j])
                f4 = lambda x, d: "-" if x is None or core.is_nan(x) else f"{x:.{d}f}"
                baris_sim.append({
                    "Pengguna": pengguna[j],
                    "Film bersama": str(len(h["irisan"])),
                    "a·b": f4(h["dot"], 0),
                    "‖a‖": f4(h["norm_a"], 4),
                    "‖b‖": f4(h["norm_b"], 4),
                    "Cosine": f4(h["similarity"], 4),
                    "Dipilih": "✔" if j in tetangga else "",
                    "Keterangan": h.get("alasan", ""),
                })
                nilai_cos.append(h["similarity"])
            df_sim = pd.DataFrame(baris_sim)
            try:
                css_sim = pd.DataFrame("", index=df_sim.index, columns=df_sim.columns)
                css_sim["Cosine"] = [css_sel(x, 0.5, 1.0, "Greens") for x in nilai_cos]
                st.dataframe(df_sim.style.apply(lambda _: css_sim, axis=None))
            except Exception:
                st.dataframe(df_sim)
            for t in tetangga:
                h = core.cosine_pengguna(R[target], R[t])
                nama_irisan = [film[j] for j in h["irisan"]]
                u = [int(R[target][j]) for j in h["irisan"]]
                v = [int(R[t][j]) for j in h["irisan"]]
                st.markdown(f"- **{nama_target} vs {pengguna[t]}** pada {', '.join(nama_irisan)}: "
                            f"a = {u}, b = {v}, a·b = {h['dot']:.0f}, ‖a‖ = {h['norm_a']:.4f}, "
                            f"‖b‖ = {h['norm_b']:.4f}, cosine = {h['similarity']:.4f}")

        with st.expander("Langkah 2 · Matriks fitur F"):
            st.write("Tiap baris adalah satu film yang belum ditonton, tiap kolom satu kriteria (skala 1-5).")
            F_tampil = [[x for x in fitur] + [skor] for _, skor, fitur in semua]
            st.dataframe(tabel_warna(F_tampil, [film[j] for j, _, _ in semua],
                                     NAMA_FITUR + ["Skor"], 2, 1, 5, "Oranges"))

        with st.expander("Langkah 3 · Skor = F · w"):
            st.write(f"Bobot w = {[round(x, 4) for x in w]} (sumber: {sumber_w})")
            for urut, (j, skor, fitur) in enumerate(top, start=1):
                st.markdown(f"**{urut}. {film[j]}**: skor = {w[0]:.2f}×{fitur[0]:.2f} + {w[1]:.2f}×{fitur[1]:.2f} "
                            f"+ {w[2]:.2f}×{fitur[2]:.2f} = **{skor:.3f}**")
            st.caption("Skor hanya berarti relatif terhadap film lain pada data ini.")

# =====================================================================
# TAB DATA
# =====================================================================
with tab_data:
    st.subheader("Matriks rating R")
    st.caption(f"{UTAMA} · dasar-dasar matriks")
    st.write(f"Ordo R = **{m} × {n}** ({m} pengguna, {n} film). Warna makin pekat = rating makin tinggi. "
             "Sel **'-'** berarti belum menonton (NaN, bukan 0).")
    st.dataframe(tabel_warna(R, pengguna, film, 0))

    with st.expander("Transpose Rᵀ (baris = film, kolom = pengguna)"):
        st.dataframe(tabel_warna(core.transpose(R), film, pengguna, 0))

    st.subheader(f"Profil pengguna: {nama_target}")
    vektor = R[target]
    ditonton = [(film[j], vektor[j]) for j in range(n) if not core.is_nan(vektor[j])]
    belum_nonton = [film[j] for j in range(n) if core.is_nan(vektor[j])]
    kp1, kp2 = st.columns(2)
    with kp1:
        st.markdown("**Sudah dirating**")
        st.write("\n".join(f"- {f}: {int(r)}" for f, r in ditonton) or "-")
    with kp2:
        st.markdown("**Belum ditonton**")
        st.write("\n".join(f"- {f}" for f in belum_nonton) or "-")
    st.caption("Vektor rating: " + str(["-" if core.is_nan(x) else int(x) for x in vektor]))

    with st.expander("Matriks indikator I dan perkalian I × Iᵀ (jumlah film bersama)"):
        I = [[0.0 if core.is_nan(x) else 1.0 for x in r] for r in R]
        st.write("I berisi 1 jika sudah dirating dan 0 jika belum. Elemen (i, j) dari I·Iᵀ adalah jumlah film "
                 "yang sama-sama dirating pengguna i dan j. Inilah alasan cosine butuh minimal 2 film bersama.")
        irisan = core.kali_matriks(I, core.transpose(I))
        st.dataframe(tabel_warna(irisan, pengguna, pengguna, 0, 0, n, "Purples"))
    with st.expander("Demo operasi dasar pada matriks kecil"):
        Ad = [[1, 2], [3, 4]]
        Bd = [[5, 6], [7, 8]]
        st.write("A =", Ad, " B =", Bd)
        st.write("A + B =", core.jumlah(Ad, Bd))
        st.write("2 · A =", core.kali_skalar(2, Ad))
        st.write("A × B =", core.kali_matriks(Ad, Bd))

# =====================================================================
# TAB EKSPLORASI
# =====================================================================
with tab_eks:
    st.subheader("Modul eksplorasi")
    st.caption(f"{EKSPLORASI} · bagian ini mendemonstrasikan konsep dan TIDAK dipakai untuk menghitung "
               "skor rekomendasi.")

    st.markdown("### Determinan 3×3")
    st.write("Ubah angkanya. Contoh bawaan sengaja **singular**: baris 2 = 2 × baris 1.")
    D_df = st.data_editor(pd.DataFrame([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]],
                                       columns=["k1", "k2", "k3"]), key="editor_det")
    D = ke_matriks(D_df)
    if D is None:
        st.warning("Ada sel kosong.")
    else:
        dd = core.det3(D)
        rk = core.gauss_jordan(D, [0, 0, 0])["rank"]
        e1, e2 = st.columns(2)
        e1.metric("Determinan", f"{dd:.2f}")
        e2.metric("Rank", rk)
        if abs(dd) < 1e-9:
            st.error("det = 0: matriks singular, tidak punya invers, rank kurang dari 3.")
        else:
            st.success("det ≠ 0: matriks non-singular, punya invers, rank = 3.")
        st.caption("Determinan bukan skor kualitas rekomendasi. Ia hanya menunjukkan apakah sistem "
                   "persamaan punya solusi tunggal.")

    st.markdown("### Nilai dan vektor eigen (power iteration)")
    anggota = [target] + [j for j, _ in core.pengguna_termirip(R, target, 2)]
    if len(anggota) < 3:
        st.info("Butuh pengguna target dan 2 pengguna mirip untuk membentuk matriks kemiripan 3×3.")
    else:
        S3 = core.kemiripan_submatriks(R, anggota)
        if any(core.is_nan(x) for r in S3 for x in r):
            st.warning("Ada pasangan yang kemiripannya tidak bisa dihitung (film bersama kurang dari 2).")
        else:
            nama3 = [pengguna[j] for j in anggota]
            st.write("Matriks kemiripan S (pengguna target + 2 pengguna termirip):")
            st.dataframe(tabel_warna(S3, nama3, nama3, 4, 0.5, 1.0, "Greens"))
            lam, v, it = core.power_iteration(S3)
            Av, lv, galat = core.verifikasi_eigen(S3, lam, v)
            g1, g2 = st.columns(2)
            g1.metric("Eigenvalue dominan λ", f"{lam:.4f}")
            g2.metric("Iterasi sampai konvergen", it)
            st.write("Eigenvector v =", [round(x, 4) for x in v])
            st.dataframe(pd.DataFrame({"A·v": [round(x, 6) for x in Av],
                                       "λ·v": [round(x, 6) for x in lv]}, index=nama3))
            if galat < 1e-6:
                st.success(f"A·v ≈ λ·v terverifikasi (galat maksimum {galat:.2e}).")
            else:
                st.warning(f"A·v belum sama dengan λ·v (galat {galat:.2e}).")
            st.caption("Power iteration hanya mencari eigenvalue terbesar.")