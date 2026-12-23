# app.py
# Antarmuka Streamlit. Semua perhitungan matriks dipanggil dari core.py (ditulis manual).
# pandas dipakai HANYA untuk menampilkan tabel, matplotlib HANYA untuk grafik.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Rekomendasi Film - Aljabar Matriks", layout="wide")
st.title("Sistem Rekomendasi Film Berbasis Aljabar Matriks")
st.caption("Proyek Akhir Aljabar Matriks - Politeknik Caltex Riau")

BOBOT_CADANGAN = [0.5, 0.3, 0.2]
NAMA_FITUR = ["Kecocokan genre", "Rating pengguna mirip", "Popularitas"]


# ---------- Fungsi bantu tampilan ----------
def teks_matriks(M, baris, kolom, desimal=2):
    """Ubah matriks ke tabel teks. NaN (belum dirating) ditampilkan '-'."""
    isi = [["-" if core.is_nan(x) else f"{x:.{desimal}f}" for x in r] for r in M]
    return pd.DataFrame(isi, index=baris, columns=kolom)


def ke_matriks(df):
    """DataFrame hasil editor -> list of lists float. Return None jika ada sel kosong."""
    M = [[float(x) for x in r] for r in df.values.tolist()]
    if any(core.is_nan(x) for r in M for x in r):
        return None
    return M


# ---------- Sidebar: data dan pengaturan ----------
st.sidebar.header("Data")
up_r = st.sidebar.file_uploader("Upload ratings.csv (opsional)", type="csv")
up_p = st.sidebar.file_uploader("Upload preferensi_genre.csv (opsional)", type="csv")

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

st.sidebar.header("Pengaturan")
nama_target = st.sidebar.selectbox("Pengguna target", pengguna, index=min(7, len(pengguna) - 1))
target = pengguna.index(nama_target)
k = st.sidebar.slider("Jumlah pengguna mirip (k)", 1, 5, 2)
jumlah_top = st.sidebar.slider("Jumlah rekomendasi", 1, 5, 3)

tab_data, tab_rek, tab_bobot, tab_eks = st.tabs([
    "1. Data & Matriks", "2. Rekomendasi", "3. Bobot (SPL & OBE)", "4. Eksplorasi (Determinan & Eigen)"])

# =====================================================================
# TAB 3 dikerjakan lebih dulu karena bobot w dipakai oleh TAB 2
# =====================================================================
w = list(BOBOT_CADANGAN)
sumber_w = "bobot cadangan (0,5; 0,3; 0,2)"
with tab_bobot:
    st.subheader("Mencari bobot kriteria: sistem persamaan linier A·w = b")
    st.caption("FITUR UTAMA - SPL dan OBE (Gauss-Jordan manual)")
    st.info("Data film acuan di bawah adalah SKENARIO untuk demonstrasi, bukan hasil belajar dari data. "
            "Tiap baris: nilai 3 kriteria sebuah film acuan dan nilai akhir yang diinginkan.")
    kolom_a = st.columns(2)
    with kolom_a[0]:
        st.markdown("**Matriks A** (baris = film acuan, kolom = kriteria)")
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
        st.markdown("**Determinan A**")
        d = core.det3(A)
        st.write(f"det(A) = {d:.4f}")
        if abs(d) < 1e-9:
            st.error("det(A) = 0 -> A singular: SPL tidak punya solusi tunggal "
                     "(ada kriteria yang bergantung pada kriteria lain).")
        else:
            st.success("det(A) ≠ 0 -> A non-singular: SPL punya tepat satu solusi.")

        hasil = core.gauss_jordan(A, b)
        st.markdown(f"**Hasil Gauss-Jordan:** jenis solusi = `{hasil['jenis']}`, rank = {hasil['rank']}")
        with st.expander("Lihat langkah OBE satu per satu"):
            for no, (ket, mat) in enumerate(hasil["langkah"]):
                st.markdown(f"**[{no}] {ket}**")
                st.dataframe(teks_matriks(mat, [f"R{i+1}" for i in range(len(mat))],
                                          ["w1", "w2", "w3", "b"], 4))

        if hasil["jenis"] == "tunggal":
            w_hit = hasil["solusi"]
            st.write("Solusi w =", [round(x, 6) for x in w_hit])
            Aw = core.kali_matriks(A, [[x] for x in w_hit])
            galat = max(abs(Aw[i][0] - b[i]) for i in range(3))
            st.write(f"Verifikasi A·w ≈ b: galat maksimum = {galat:.2e}")
            ok_positif = all(x >= -1e-9 for x in w_hit)
            ok_jumlah = abs(sum(w_hit) - 1) < 1e-6
            st.write(f"Semua w_i ≥ 0: {'ya' if ok_positif else 'TIDAK'} | Jumlah w_i = {sum(w_hit):.4f}")
            if ok_positif and ok_jumlah:
                w = w_hit
                sumber_w = "hasil SPL pada tab ini"
            else:
                st.warning("Bobot tidak valid (ada yang negatif atau jumlahnya bukan 1), "
                           "maka rekomendasi memakai bobot cadangan.")
        elif hasil["jenis"] == "tak hingga":
            st.warning("Solusi tak hingga banyak (rank < jumlah kriteria). Rekomendasi memakai bobot cadangan.")
        else:
            st.error("Sistem tidak punya solusi (kontradiksi). Rekomendasi memakai bobot cadangan.")

# =====================================================================
# TAB 1: Data & matriks
# =====================================================================
with tab_data:
    st.subheader("Matriks rating R")
    st.caption("FITUR UTAMA - Dasar matriks. Sel '-' = belum menonton (NaN, bukan 0).")
    m, n = core.ukuran(R)
    st.write(f"Ordo R = {m} × {n} ({m} pengguna, {n} film)")
    st.dataframe(teks_matriks(R, pengguna, film, 0))
    st.markdown("**Transpose Rᵀ** (baris = film, kolom = pengguna)")
    st.dataframe(teks_matriks(core.transpose(R), film, pengguna, 0))

    st.subheader(f"Profil pengguna: {nama_target}")
    vektor = R[target]
    ditonton = [(film[j], vektor[j]) for j in range(n) if not core.is_nan(vektor[j])]
    belum_nonton = [film[j] for j in range(n) if core.is_nan(vektor[j])]
    st.write(f"Vektor rating (dimensi {n}):",
             ["-" if core.is_nan(x) else int(x) for x in vektor])
    st.write("Sudah dirating:", ", ".join(f"{f} ({int(r)})" for f, r in ditonton) or "-")
    st.write("Belum ditonton:", ", ".join(belum_nonton) or "-")

    with st.expander("Matriks indikator I dan perkalian I × Iᵀ (jumlah film yang sama-sama dirating)"):
        I = [[0.0 if core.is_nan(x) else 1.0 for x in r] for r in R]
        st.write("I berisi 1 jika sudah dirating dan 0 jika belum. Elemen (i,j) dari I·Iᵀ = jumlah film "
                 "yang sama-sama dirating pengguna i dan j. Inilah alasan cosine butuh minimal 2 film bersama.")
        irisan = core.kali_matriks(I, core.transpose(I))
        st.dataframe(teks_matriks(irisan, pengguna, pengguna, 0))
    with st.expander("Demo operasi dasar pada matriks kecil"):
        Ad = [[1, 2], [3, 4]]
        Bd = [[5, 6], [7, 8]]
        st.write("A =", Ad, "  B =", Bd)
        st.write("A + B =", core.jumlah(Ad, Bd))
        st.write("2 · A =", core.kali_skalar(2, Ad))
        st.write("A × B =", core.kali_matriks(Ad, Bd))

# =====================================================================
# TAB 2: Rekomendasi
# =====================================================================
with tab_rek:
    st.subheader(f"Rekomendasi untuk {nama_target}")
    st.caption("FITUR UTAMA - Ruang vektor (cosine similarity) dan transformasi linier (skor = F·w)")
    belum_idx = [j for j in range(n) if core.is_nan(R[target][j])]
    if not belum_idx:
        st.info("Pengguna ini sudah merating semua film, tidak ada yang bisa direkomendasikan.")
    else:
        st.markdown("**Langkah 1 - Kemiripan dengan pengguna lain (cosine similarity)**")
        st.latex(r"\cos(a,b)=\frac{a\cdot b}{\|a\|\,\|b\|}")
        st.caption("Dihitung hanya pada film yang sama-sama dirating, minimal 2 film.")
        tetangga = [j for j, _ in core.pengguna_termirip(R, target, k)]
        baris_sim = []
        for j in range(m):
            if j == target:
                continue
            h = core.cosine_pengguna(R[target], R[j])
            baris_sim.append({
                "Pengguna": pengguna[j],
                "Film bersama": len(h["irisan"]),
                "a·b": "-" if h["dot"] is None else round(h["dot"], 2),
                "‖a‖": "-" if h["norm_a"] is None else round(h["norm_a"], 4),
                "‖b‖": "-" if h["norm_b"] is None else round(h["norm_b"], 4),
                "Cosine": "-" if core.is_nan(h["similarity"]) else round(h["similarity"], 4),
                "Dipilih": "Ya" if j in tetangga else "",
                "Keterangan": h.get("alasan", ""),
            })
        st.dataframe(pd.DataFrame(baris_sim))
        if not tetangga:
            st.warning("Tidak ada pengguna yang cukup mirip (film bersama < 2). "
                       "Fitur 'rating mirip' memakai rata-rata semua pengguna.")
        for t in tetangga:
            h = core.cosine_pengguna(R[target], R[t])
            nama_irisan = [film[j] for j in h["irisan"]]
            u = [int(R[target][j]) for j in h["irisan"]]
            v = [int(R[t][j]) for j in h["irisan"]]
            st.markdown(f"- **{nama_target} vs {pengguna[t]}** pada {', '.join(nama_irisan)}: "
                        f"a = {u}, b = {v}, a·b = {h['dot']:.0f}, ‖a‖ = {h['norm_a']:.4f}, "
                        f"‖b‖ = {h['norm_b']:.4f}, cosine = {h['similarity']:.4f}")

        st.markdown("**Langkah 2 - Matriks fitur F** (baris = film yang belum ditonton)")
        semua, _ = core.rekomendasi(R, pref, target, w, k, top=len(belum_idx))
        F_tampil = [[f for f in fitur] + [skor] for _, skor, fitur in semua]
        st.dataframe(teks_matriks(F_tampil, [film[j] for j, _, _ in semua], NAMA_FITUR + ["Skor"], 3))

        st.markdown("**Langkah 3 - Skor = F · w**")
        st.write(f"Bobot w = {[round(x, 4) for x in w]} (sumber: {sumber_w})")
        top = semua[:jumlah_top]
        for urut, (j, skor, fitur) in enumerate(top, start=1):
            st.markdown(f"**{urut}. {film[j]}** - skor = {w[0]:.2f}×{fitur[0]:.2f} + {w[1]:.2f}×{fitur[1]:.2f} "
                        f"+ {w[2]:.2f}×{fitur[2]:.2f} = **{skor:.3f}**")
        if len(belum_idx) < jumlah_top:
            st.info(f"Film yang belum ditonton hanya {len(belum_idx)}, jadi rekomendasi lebih sedikit.")

        fig, ax = plt.subplots(figsize=(6, 0.5 * len(semua) + 1))
        ax.barh([film[j] for j, _, _ in semua][::-1], [s for _, s, _ in semua][::-1])
        ax.set_xlabel("Skor rekomendasi")
        ax.set_xlim(0, 5)
        st.pyplot(fig)
        st.caption("Catatan: nilai akhir hanya berarti relatif terhadap film lain pada data ini.")

# =====================================================================
# TAB 4: Eksplorasi
# =====================================================================
with tab_eks:
    st.subheader("Modul eksplorasi")
    st.caption("MODUL EKSPLORASI - Bagian ini mendemonstrasikan konsep, TIDAK dipakai untuk menghitung "
               "skor rekomendasi.")

    st.markdown("### Determinan 3×3")
    st.write("Ubah angkanya. Contoh bawaan sengaja singular: baris 2 = 2 × baris 1.")
    D_df = st.data_editor(pd.DataFrame([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]],
                                       columns=["k1", "k2", "k3"]), key="editor_det")
    D = ke_matriks(D_df)
    if D is None:
        st.warning("Ada sel kosong.")
    else:
        dd = core.det3(D)
        st.write(f"det = {dd:.4f}")
        rk = core.gauss_jordan(D, [0, 0, 0])["rank"]
        st.write(f"rank = {rk}")
        if abs(dd) < 1e-9:
            st.error("det = 0 → matriks singular, tidak punya invers, rank < 3.")
        else:
            st.success("det ≠ 0 → matriks non-singular, punya invers, rank = 3.")
        st.caption("Determinan di sini bukan skor kualitas rekomendasi; ia hanya menunjukkan "
                   "apakah sistem punya solusi tunggal.")

    st.markdown("### Nilai dan vektor eigen (power iteration)")
    anggota = [target] + [j for j, _ in core.pengguna_termirip(R, target, 2)]
    if len(anggota) < 3:
        st.info("Butuh pengguna target dan 2 pengguna mirip untuk membentuk matriks kemiripan 3×3.")
    else:
        S3 = core.kemiripan_submatriks(R, anggota)
        if any(core.is_nan(x) for r in S3 for x in r):
            st.warning("Ada pasangan yang kemiripannya tidak bisa dihitung (film bersama < 2).")
        else:
            nama3 = [pengguna[j] for j in anggota]
            st.write("Matriks kemiripan S (target + 2 pengguna termirip):")
            st.dataframe(teks_matriks(S3, nama3, nama3, 4))
            lam, v, it = core.power_iteration(S3)
            Av, lv, galat = core.verifikasi_eigen(S3, lam, v)
            st.write(f"Eigenvalue dominan λ = {lam:.6f} (konvergen dalam {it} iterasi)")
            st.write("Eigenvector v =", [round(x, 4) for x in v])
            st.dataframe(pd.DataFrame({"A·v": [round(x, 6) for x in Av],
                                       "λ·v": [round(x, 6) for x in lv]}, index=nama3))
            if galat < 1e-6:
                st.success(f"A·v ≈ λ·v terverifikasi (galat maksimum {galat:.2e}).")
            else:
                st.warning(f"A·v belum sama dengan λ·v (galat {galat:.2e}).")
            st.caption("Power iteration hanya mencari eigenvalue terbesar.")