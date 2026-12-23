# core.py
# Fungsi inti aljabar matriks, ditulis manual (tanpa numpy.linalg).
# Matriks = list of lists. Nilai kosong (belum dirating) = NaN, BUKAN 0.

import csv
import math

NAN = float("nan")


def is_nan(x):
    """True jika x adalah NaN (item belum dirating)."""
    return isinstance(x, float) and math.isnan(x)


# ---------- Membaca data ----------
def baca_rating_csv(path):
    """Baca CSV rating dari file. Return (nama_pengguna, nama_film, matriks R)."""
    with open(path, newline="", encoding="utf-8") as f:
        return _susun_matriks(list(csv.reader(f)))


def baca_rating_teks(teks):
    """Sama seperti baca_rating_csv, tetapi dari teks (untuk file yang diupload di aplikasi)."""
    return _susun_matriks(list(csv.reader(teks.splitlines())))


def _susun_matriks(baris):
    nama_film = baris[0][1:]
    pengguna, R = [], []
    for b in baris[1:]:
        pengguna.append(b[0])
        # sel kosong -> NaN, selain itu -> float
        R.append([NAN if sel.strip() == "" else float(sel) for sel in b[1:]])
    return pengguna, nama_film, R


# ---------- 1. Dasar-dasar matriks ----------
def ukuran(A):
    """Ordo matriks: (jumlah baris, jumlah kolom)."""
    return len(A), len(A[0])


def ambil_elemen(A, i, j):
    """Elemen a_ij dengan indeks mulai dari 1 (seperti notasi matematika)."""
    return A[i - 1][j - 1]


def transpose(A):
    """A^T: baris menjadi kolom. (A^T)_ji = A_ij."""
    m, n = ukuran(A)
    return [[A[i][j] for i in range(m)] for j in range(n)]


def jumlah(A, B):
    """A + B, syarat ordo sama."""
    if ukuran(A) != ukuran(B):
        raise ValueError("Ordo matriks harus sama untuk penjumlahan")
    m, n = ukuran(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(m)]


def kali_skalar(k, A):
    """k * A: setiap elemen dikali k."""
    m, n = ukuran(A)
    return [[k * A[i][j] for j in range(n)] for i in range(m)]


def kali_matriks(A, B):
    """A x B: C_ij = sum_k A_ik * B_kj. Syarat kolom A = baris B."""
    m, n = ukuran(A)
    p, q = ukuran(B)
    if n != p:
        raise ValueError(f"Tidak bisa dikali: {m}x{n} dengan {p}x{q}")
    C = [[0.0] * q for _ in range(m)]
    for i in range(m):
        for j in range(q):
            total = 0.0
            for k in range(n):
                total += A[i][k] * B[k][j]
            C[i][j] = total
    return C


def tampil(A, jumlah_desimal=2):
    """Cetak matriks rapi (NaN ditulis '-')."""
    for baris in A:
        print("  ".join("   -" if is_nan(x) else f"{x:5.{jumlah_desimal}f}" for x in baris))


# ---------- 2. Determinan ----------
def det2(A):
    """det 2x2 = ad - bc."""
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def det3(A):
    """det 3x3 dengan ekspansi kofaktor baris pertama:
    det = a11*M11 - a12*M12 + a13*M13, M = determinan minor 2x2."""
    if ukuran(A) != (3, 3):
        raise ValueError("det3 hanya untuk matriks 3x3")
    total = 0.0
    for j in range(3):
        # minor M_1j: buang baris 1 dan kolom j
        minor = [[A[i][k] for k in range(3) if k != j] for i in range(1, 3)]
        tanda = 1 if j % 2 == 0 else -1      # (-1)^(1+j)
        total += tanda * A[0][j] * det2(minor)
    return total


# ---------- 3 & 4. OBE dan SPL: Gauss-Jordan ----------
EPS = 1e-9   # batas toleransi: angka lebih kecil dari ini dianggap nol


def gauss_jordan(A, b):
    """
    Selesaikan A x = b dengan eliminasi Gauss-Jordan + pivoting parsial.
    Setiap OBE dicatat di `langkah` sebagai (keterangan, salinan matriks augmented).
    Return dict: jenis ('tunggal' | 'tak hingga' | 'tidak ada'), solusi, rank,
                 variabel_bebas, langkah, rref.
    """
    m, n = len(A), len(A[0])
    # matriks augmented [A | b]
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(m)]
    langkah = [("Matriks augmented awal [A|b]", [r[:] for r in M])]

    r = 0                      # baris pivot berikutnya
    kolom_pivot = []
    for c in range(n):
        if r >= m:
            break
        # PIVOTING: pilih baris dengan |nilai| terbesar di kolom c (hindari bagi nol)
        p = r
        for i in range(r + 1, m):
            if abs(M[i][c]) > abs(M[p][c]):
                p = i
        if abs(M[p][c]) < EPS:
            continue           # kolom ini tidak punya pivot -> variabel bebas
        if p != r:             # OBE 1: tukar baris
            M[r], M[p] = M[p], M[r]
            langkah.append((f"R{r+1} <-> R{p+1}", [x[:] for x in M]))
        piv = M[r][c]
        if abs(piv - 1.0) > EPS:   # OBE 2: kali baris dengan skalar tak nol
            M[r] = [x / piv for x in M[r]]
            langkah.append((f"R{r+1} <- R{r+1} / {piv:.4g}", [x[:] for x in M]))
        for i in range(m):         # OBE 3: tambah kelipatan baris untuk menolkan kolom
            if i != r and abs(M[i][c]) > EPS:
                f = M[i][c]
                M[i] = [M[i][k] - f * M[r][k] for k in range(n + 1)]
                langkah.append((f"R{i+1} <- R{i+1} - ({f:.4g}) * R{r+1}", [x[:] for x in M]))
        kolom_pivot.append(c)
        r += 1

    rank = len(kolom_pivot)
    hasil = {"rank": rank, "langkah": langkah, "rref": M,
             "variabel_bebas": [c for c in range(n) if c not in kolom_pivot], "solusi": None}

    # Cek konsistensi: baris 0 0 ... 0 | nilai-tak-nol  -> tidak ada solusi
    for i in range(m):
        if all(abs(M[i][k]) < EPS for k in range(n)) and abs(M[i][n]) > EPS:
            hasil["jenis"] = "tidak ada"
            return hasil
    if rank == n:
        hasil["jenis"] = "tunggal"
        hasil["solusi"] = [M[i][n] for i in range(n)]
    else:
        hasil["jenis"] = "tak hingga"
        # satu solusi khusus: semua variabel bebas = 0
        x = [0.0] * n
        for i, c in enumerate(kolom_pivot):
            x[c] = M[i][n]
        hasil["solusi"] = x
    return hasil


def tampil_langkah(hasil):
    """Cetak semua langkah OBE beserta matriksnya."""
    for no, (ket, mat) in enumerate(hasil["langkah"]):
        print(f"[{no}] {ket}")
        tampil(mat, 3)
        print()
    print("Jenis solusi:", hasil["jenis"], "| rank =", hasil["rank"])
    if hasil["solusi"] is not None:
        print("Solusi:", [round(v, 6) for v in hasil["solusi"]])


# ---------- 5. Ruang vektor: kemiripan antar pengguna ----------
def dot(u, v):
    """Dot product u . v = sum u_i * v_i (panjang vektor harus sama)."""
    if len(u) != len(v):
        raise ValueError("Panjang vektor harus sama")
    total = 0.0
    for i in range(len(u)):
        total += u[i] * v[i]
    return total


def norm(u):
    """Panjang vektor ||u|| = akar(u . u)."""
    return math.sqrt(dot(u, u))


def irisan_item(a, b):
    """Indeks item yang SAMA-SAMA dirating (bukan NaN) oleh pengguna a dan b."""
    return [j for j in range(len(a)) if not is_nan(a[j]) and not is_nan(b[j])]


def cosine_pengguna(a, b, min_irisan=2):
    """
    cos(a,b) = (a . b) / (||a|| * ||b||), HANYA pada item yang sama-sama dirating.
    Return dict: similarity (NaN jika tidak bisa dihitung), indeks irisan, langkah hitung.
    Catatan: jika irisan hanya 1 item, cosine selalu 1 (tidak informatif),
    maka diminta minimal `min_irisan` item.
    """
    idx = irisan_item(a, b)
    hasil = {"similarity": NAN, "irisan": idx, "dot": None, "norm_a": None, "norm_b": None}
    if len(idx) < min_irisan:
        hasil["alasan"] = f"Irisan hanya {len(idx)} item (minimal {min_irisan})"
        return hasil
    u = [a[j] for j in idx]   # vektor a pada item irisan
    v = [b[j] for j in idx]   # vektor b pada item irisan
    d, na, nb = dot(u, v), norm(u), norm(v)
    hasil.update(dot=d, norm_a=na, norm_b=nb)
    if na == 0 or nb == 0:    # hindari pembagian nol
        hasil["alasan"] = "Norma vektor nol"
        return hasil
    hasil["similarity"] = d / (na * nb)
    return hasil


def matriks_kemiripan(R, min_irisan=2):
    """Matriks S (n x n) berisi cosine antar semua pasangan pengguna. NaN = tidak bisa dihitung."""
    n = len(R)
    S = [[NAN] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            S[i][j] = cosine_pengguna(R[i], R[j], min_irisan)["similarity"]
    return S


def pengguna_termirip(R, target, k=2, min_irisan=2):
    """k pengguna paling mirip dengan pengguna ke-`target` (indeks 0), urut menurun."""
    daftar = []
    for j in range(len(R)):
        if j == target:
            continue
        sim = cosine_pengguna(R[target], R[j], min_irisan)["similarity"]
        if not is_nan(sim):
            daftar.append((j, sim))
    daftar.sort(key=lambda x: x[1], reverse=True)
    return daftar[:k]


# ---------- 7. Transformasi linier: skor rekomendasi = F . w ----------
def popularitas(R, j):
    """Popularitas film j: 1 + 4 * (jumlah penonton / jumlah pengguna) -> skala 1..5."""
    penonton = sum(1 for i in range(len(R)) if not is_nan(R[i][j]))
    return 1 + 4 * penonton / len(R)


def rating_mirip(R, tetangga, j):
    """Rata-rata rating film j dari pengguna paling mirip (tetangga).
    Jika tidak ada tetangga yang menilai, pakai rata-rata semua pengguna."""
    nilai = [R[t][j] for t in tetangga if not is_nan(R[t][j])]
    if not nilai:
        nilai = [R[i][j] for i in range(len(R)) if not is_nan(R[i][j])]
    return sum(nilai) / len(nilai)


def matriks_fitur(R, pref, target, k=2, min_irisan=2):
    """
    Bentuk matriks fitur F (jumlah film belum ditonton x 3) untuk pengguna `target`.
    Kolom: [kecocokan genre, rating dari pengguna mirip, popularitas], semua skala 1..5.
    pref = matriks kesukaan genre (film ke-j bergenre ke-j).
    Return (indeks_film, F, tetangga).
    """
    tetangga = [j for j, _ in pengguna_termirip(R, target, k, min_irisan)]
    belum = [j for j in range(len(R[target])) if is_nan(R[target][j])]
    F = [[pref[target][j], rating_mirip(R, tetangga, j), popularitas(R, j)] for j in belum]
    return belum, F, tetangga


def rekomendasi(R, pref, target, w, k=2, top=3):
    """Skor = F . w (perkalian matriks). Return daftar (indeks_film, skor, fitur) urut menurun."""
    belum, F, tetangga = matriks_fitur(R, pref, target, k)
    skor = kali_matriks(F, [[x] for x in w])      # (m x 3) . (3 x 1) = (m x 1)
    hasil = [(belum[i], skor[i][0], F[i]) for i in range(len(belum))]
    hasil.sort(key=lambda x: x[1], reverse=True)
    return hasil[:top], tetangga


# ---------- 6. Nilai & vektor eigen: power iteration (modul eksplorasi) ----------
def power_iteration(A, maks_iterasi=1000, toleransi=1e-10):
    """
    Cari eigenvalue dominan (terbesar) dan eigenvector-nya.
    Ulangi: v <- A v / ||A v||. Setelah konvergen, lambda = v . (A v).
    Return (lambda, v, jumlah_iterasi).
    """
    n = len(A)
    v = [1.0 / math.sqrt(n)] * n                 # tebakan awal
    lam_lama = 0.0
    for it in range(1, maks_iterasi + 1):
        Av = [sum(A[i][j] * v[j] for j in range(n)) for i in range(n)]
        panjang = norm(Av)
        v = [x / panjang for x in Av]            # normalisasi
        Av = [sum(A[i][j] * v[j] for j in range(n)) for i in range(n)]
        lam = dot(v, Av)                         # hasil bagi Rayleigh
        if abs(lam - lam_lama) < toleransi:
            return lam, v, it
        lam_lama = lam
    return lam, v, maks_iterasi


def verifikasi_eigen(A, lam, v):
    """Cek A.v ~ lambda.v. Return (A.v, lambda.v, galat maksimum)."""
    n = len(A)
    Av = [sum(A[i][j] * v[j] for j in range(n)) for i in range(n)]
    lv = [lam * x for x in v]
    galat = max(abs(Av[i] - lv[i]) for i in range(n))
    return Av, lv, galat


def kemiripan_submatriks(R, anggota, min_irisan=2):
    """Matriks kemiripan kecil (mis. 3x3) untuk daftar indeks pengguna `anggota`."""
    return [[cosine_pengguna(R[i], R[j], min_irisan)["similarity"] for j in anggota] for i in anggota]


if __name__ == "__main__":
    pengguna, film, R = baca_rating_csv("data/ratings.csv")
    print("Pengguna:", pengguna)
    print("Film    :", film)
    print("Ordo R  :", ukuran(R))
    print("R_(1,2) :", ambil_elemen(R, 1, 2), "(P01 untuk Interstellar)")
    print("\nR^T (transpose):")
    tampil(transpose(R))

    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    print("\nA + B =", jumlah(A, B))
    print("2 * A =", kali_skalar(2, A))
    print("A x B =", kali_matriks(A, B))

    # --- Tahap 3: cosine similarity ---
    print("\nKemiripan P01 vs P02:", cosine_pengguna(R[0], R[1]))
    print("Matriks kemiripan S:")
    tampil(matriks_kemiripan(R), 3)
    print("Paling mirip dengan P08:", pengguna_termirip(R, 7))

    # --- Tahap 4: determinan + Gauss-Jordan ---
    A3 = [[5, 4, 3], [3, 5, 4], [4, 2, 5]]
    b3 = [4.3, 3.8, 3.6]
    print("\ndet(A) =", det3(A3), "(tidak 0 -> non-singular -> solusi tunggal)")
    tampil_langkah(gauss_jordan(A3, b3))

    # --- Tahap 5: skor rekomendasi (F . w) dan eigen ---
    _, nama_genre, pref = baca_rating_csv("data/preferensi_genre.csv")
    w = [0.5, 0.3, 0.2]          # bobot hasil SPL (skenario)
    target = 7                   # P08 (indeks mulai dari 0)
    top, tetangga = rekomendasi(R, pref, target, w)
    print("\nTarget:", pengguna[target], "| tetangga termirip:", [pengguna[t] for t in tetangga])
    for j, sk, fitur in top:
        print(f"  {film[j]:<18} skor = 0.5*{fitur[0]:.2f} + 0.3*{fitur[1]:.2f} + 0.2*{fitur[2]:.2f} = {sk:.3f}")

    S3 = kemiripan_submatriks(R, [target] + tetangga)
    lam, v, it = power_iteration(S3)
    Av, lv, galat = verifikasi_eigen(S3, lam, v)
    print("\nMatriks kemiripan 3x3:"); tampil(S3, 4)
    print(f"Eigenvalue dominan = {lam:.6f} (iterasi {it}), v = {[round(x, 4) for x in v]}")
    print("A.v      =", [round(x, 6) for x in Av])
    print("lambda.v =", [round(x, 6) for x in lv], "| galat maks =", f"{galat:.2e}")