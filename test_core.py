# test_core.py - uji fungsi dasar (jalankan: python test_core.py)
from core import *

A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]

assert ukuran([[1, 2, 3], [4, 5, 6]]) == (2, 3)
assert ambil_elemen(A, 2, 1) == 3
assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
assert jumlah(A, B) == [[6, 8], [10, 12]]
assert kali_skalar(2, A) == [[2, 4], [6, 8]]
assert kali_matriks(A, B) == [[19, 22], [43, 50]]   # hitung tangan
try:
    kali_matriks(A, [[1, 2, 3]])      # ordo tidak cocok
    assert False
except ValueError:
    pass

# ---- Uji cosine similarity (hitung tangan: 42/(sqrt(42)*sqrt(45)) = 0.966) ----
U1 = [5, 4, 1]; U2 = [4, 5, 2]; U3 = [1, 2, 5]
assert dot(U1, U2) == 42
assert abs(cosine_pengguna(U1, U2)["similarity"] - 0.9661) < 1e-3
assert abs(cosine_pengguna(U1, U3)["similarity"] - 0.5071) < 1e-3
# NaN tidak dianggap 0: hanya item yang sama-sama dirating
a = [5, NAN, 4, 1]; b = [4, 3, NAN, 2]
assert irisan_item(a, b) == [0, 3]
# kasus batas: irisan < 2 -> tidak dihitung
assert is_nan(cosine_pengguna([5, NAN], [4, 3])["similarity"])
# kasus batas: vektor nol -> tidak error
assert is_nan(cosine_pengguna([0, 0], [4, 3])["similarity"])

# ---- Uji determinan (hitung tangan: 5(25-8) - 4(15-16) + 3(6-20) = 47) ----
A3 = [[5, 4, 3], [3, 5, 4], [4, 2, 5]]
assert det2([[1, 2], [3, 4]]) == -2
assert abs(det3(A3) - 47) < 1e-9
assert det3([[1, 2, 3], [2, 4, 6], [1, 1, 1]]) == 0      # singular (baris2 = 2 x baris1)

# ---- Uji Gauss-Jordan: solusi tunggal ----
h = gauss_jordan(A3, [4.3, 3.8, 3.6])
assert h["jenis"] == "tunggal" and h["rank"] == 3
for hitung, harapan in zip(h["solusi"], [0.5, 0.3, 0.2]):
    assert abs(hitung - harapan) < 1e-9
# verifikasi A . w = b
Aw = kali_matriks(A3, [[v] for v in h["solusi"]])
for i, bi in enumerate([4.3, 3.8, 3.6]):
    assert abs(Aw[i][0] - bi) < 1e-9

# ---- Uji butuh pivoting (a11 = 0 -> tanpa tukar baris akan bagi nol) ----
h = gauss_jordan([[0, 1], [1, 1]], [2, 3])
assert h["jenis"] == "tunggal" and abs(h["solusi"][0] - 1) < 1e-9 and abs(h["solusi"][1] - 2) < 1e-9

# ---- Uji kasus batas: singular ----
assert gauss_jordan([[1, 1], [2, 2]], [2, 4])["jenis"] == "tak hingga"   # banyak solusi
assert gauss_jordan([[1, 1], [2, 2]], [2, 5])["jenis"] == "tidak ada"    # kontradiksi
assert gauss_jordan([[1, 2, 3], [2, 4, 6], [1, 1, 1]], [1, 2, 3])["rank"] == 2

# ---- Uji skor F . w (hitung tangan: 0.5*4 + 0.3*5 + 0.2*3 = 4.1) ----
skor = kali_matriks([[4, 5, 3]], [[0.5], [0.3], [0.2]])
assert abs(skor[0][0] - 4.1) < 1e-9
# popularitas: 3 dari 4 pengguna menonton -> 1 + 4*3/4 = 4
Rk = [[5, NAN], [4, 3], [NAN, 2], [1, 5]]
assert abs(popularitas(Rk, 0) - 4.0) < 1e-9
# rating_mirip: rata-rata tetangga; jika tidak ada yang menilai -> rata-rata semua
assert abs(rating_mirip(Rk, [0, 1], 0) - 4.5) < 1e-9
assert abs(rating_mirip(Rk, [2], 0) - (5 + 4 + 1) / 3) < 1e-9

# ---- Uji power iteration: [[2,1],[1,2]] punya eigenvalue 3 dan 1, v ~ (1,1)/akar2 ----
lam, v, _ = power_iteration([[2, 1], [1, 2]])
assert abs(lam - 3) < 1e-6
assert abs(v[0] - v[1]) < 1e-6
_, _, galat = verifikasi_eigen([[2, 1], [1, 2]], lam, v)
assert galat < 1e-6                                   # A.v ~ lambda.v
print("Semua uji lulus")