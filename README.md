# Sistem Rekomendasi Film Berbasis Aljabar Matriks

Proyek Akhir Mata Kuliah Aljabar Matriks, Politeknik Caltex Riau.
Judul laporan: *Implementasi Aljabar Matriks pada Sistem Rekomendasi Film Menggunakan Cosine Similarity*.

## Cara menjalankan

1. Pastikan Python 3.10 atau lebih baru terpasang (`python --version`).
2. Pasang library:
   ```
   pip install -r requirements.txt
   ```
3. Jalankan pengujian fungsi inti (harus tampil `Semua uji lulus`):
   ```
   python test_core.py
   ```
4. Jalankan demo di terminal (opsional):
   ```
   python core.py
   ```
5. Jalankan aplikasi:
   ```
   streamlit run app.py
   ```
   Jika `streamlit` tidak dikenali, gunakan `python -m streamlit run app.py`.
   Browser akan terbuka di `http://localhost:8501`.

## Struktur berkas

| Berkas | Isi |
|---|---|
| `core.py` | Fungsi inti matriks yang ditulis manual (tanpa `numpy.linalg`) |
| `app.py` | Antarmuka Streamlit (4 tab) |
| `test_core.py` | Uji kasus normal, kasus batas (det = 0), dan perbandingan dengan hitungan manual |
| `data/ratings.csv` | Matriks rating pengguna x film (sel kosong = belum menonton) |
| `data/preferensi_genre.csv` | Kesukaan genre tiap pengguna (kolom ke-j = genre film ke-j) |

## Format data

- `ratings.csv`: kolom pertama `pengguna`, kolom berikutnya nama film. Nilai 1 sampai 5. Sel kosong berarti belum menonton dan dibaca sebagai NaN, bukan 0.
- `preferensi_genre.csv`: format sama, nilai 1 sampai 5, urutan kolom sama dengan urutan film.
- Data diperoleh dari kuesioner (Google Form) dengan persetujuan responden. Nama diganti ID anonim (P01, P02, dst.).

## Pemetaan konsep (fitur utama vs modul eksplorasi)

| Materi | Penerapan | Jenis |
|---|---|---|
| Dasar matriks | Matriks rating R, transpose, perkalian matriks | Fitur utama |
| Ruang vektor | Cosine similarity antar pengguna | Fitur utama |
| SPL dan OBE | Mencari bobot kriteria dengan Gauss-Jordan | Fitur utama |
| Transformasi linier | Skor = F·w | Fitur utama |
| Determinan | Memeriksa apakah SPL bobot punya solusi tunggal | Modul eksplorasi |
| Nilai dan vektor eigen | Power iteration pada matriks kemiripan 3x3 | Modul eksplorasi |

Fungsi yang ditulis manual: perkalian matriks, cosine similarity, determinan 3x3, eliminasi Gauss-Jordan dengan pivoting, dan power iteration.

## Keterbatasan

- Bobot w = (0,5; 0,3; 0,2) berasal dari skenario SPL, bukan dipelajari dari data.
- Cosine similarity pada rating yang semuanya positif cenderung bernilai tinggi (mendekati 1).
- Kemiripan dihitung hanya pada film yang sama-sama dirating, sehingga pengguna dengan sedikit film tidak selalu punya tetangga.
- Power iteration hanya mencari eigenvalue terbesar.
- Jumlah responden dan film masih kecil.
