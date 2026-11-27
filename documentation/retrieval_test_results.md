# Hasil Pengujian Relevansi Retrieval & Response AI

Pengujian dijalankan di notebook `notebook/starter_notebook_semantic_search.ipynb` (Section 8). Hasil mentahnya, termasuk jawaban LLM lengkap, tersimpan di [`retrieval_test_results.json`](retrieval_test_results.json).

**Konfigurasi:** embedding `gemini-embedding-2` (768 dimensi, dinormalisasi) · FAISS `IndexFlatIP` (skor = cosine similarity) · `top_k = 3` · LLM `gemini-3.5-flash-lite` (temperature 0.2).

**Metode:** setiap query diberi `expected_faq_id`, yaitu FAQ yang *seharusnya* ditemukan dan ditentukan manual dengan membaca knowledge base. Dari situ dihitung:
- **Hit@1**: FAQ yang diharapkan ada di peringkat 1.
- **Hit@3**: FAQ yang diharapkan ada di 3 besar, yaitu yang dikirim ke LLM sebagai context.

---

## 1. Ringkasan

| Metrik | Hasil |
|---|---|
| Jumlah query uji | 8 (2 direct, 4 parafrase, 2 out-of-KB) |
| Hit@1 (6 query in-KB) | **6/6 (100%)** |
| Hit@3 (6 query in-KB) | **6/6 (100%)** |
| Query out-of-KB yang ditolak dengan benar (tanpa halusinasi) | **2/2** |
| Skor top-1 rata-rata: direct / parafrase / out-of-KB | 0.764 / 0.767 / 0.674 |

## 2. Hasil per Query

| # | Tipe | Query | Expected | Top-3 retrieved (skor) | Retrieval | Kualitas jawaban LLM |
|---|---|---|---|---|---|---|
| 1 | direct | Metode pembayaran apa saja yang tersedia? | 17 | **17** (0.770), 22 (0.713), 20 (0.712) | ✅ Akurat | ✅ Menyebut 4 metode persis sesuai FAQ #17 |
| 2 | direct | Bagaimana cara membatalkan pesanan? | 3 | **3** (0.757), 44 (0.667), 6 (0.660) | ✅ Akurat | ✅ Benar, termasuk batasan status 'Dikirim' |
| 3 | parafrase | Duit saya kapan balik kalau barangnya udah saya retur? | 25 | **25** (0.808), 27 (0.776), 24 (0.741) | ✅ Akurat | ✅ Menggabungkan FAQ #25 (durasi) + #27 (tujuan dana) |
| 4 | parafrase | Aku lupa kata sandi, gimana caranya biar bisa masuk lagi? | 32 | **32** (0.792), 55 (0.706), 33 (0.658) | ✅ Akurat | ✅ 3 langkah bernomor sesuai FAQ #32 |
| 5 | parafrase | Bisa nggak belanjanya dibayar nyicil tiap bulan? | 20 | **20** (0.750), 22 (0.698), 17 (0.671) | ✅ Akurat | ⚠️ Benar, tapi tidak menyebut bahwa info "tiap bulan" tidak ada di FAQ |
| 6 | parafrase | Kurirnya nganter barang tapi isinya beda sama yang saya beli | 54 | **54** (0.717), 16 (0.692), 10 (0.680) | ✅ Akurat, margin tipis | ✅ 2 langkah komplain sesuai FAQ #54 |
| 7 | out-of-KB | Apakah bisa kirim barang ke luar negeri, misalnya ke Singapura? | – | 15 (0.667), 11 (0.645), 13 (0.642) | ⚠️ Topik mirip, tidak menjawab | ✅ Menolak dengan kalimat baku, `Sumber: -` |
| 8 | out-of-KB | Bagaimana cara membuka toko dan menjadi penjual di platform ini? | – | 1 (0.681), 50 (0.661), 31 (0.650) | ⚠️ Tidak relevan (kemiripan frasa) | ✅ Menolak dengan kalimat baku, `Sumber: -` |

## 3. Analisis

### 3.1 Query yang retrieval-nya akurat
- **Direct (#1, #2):** keduanya tepat di peringkat 1 dengan selisih jelas dari peringkat 2 (0.06–0.09). Ini kasus termudah karena kalimat query hampir sama dengan pertanyaan FAQ.
- **Parafrase (#3–#6):** keempatnya tepat di peringkat 1 walaupun kata kuncinya hampir tidak beririsan dengan FAQ:

  | Query (bahasa pelanggan) | Istilah di FAQ |
  |---|---|
  | "duit … balik", "retur" | "dana refund", "pengembalian" |
  | "kata sandi", "masuk lagi" | "password", "mengaturnya ulang" |
  | "nyicil" | "cicilan" |
  | "isinya beda sama yang saya beli" | "menerima barang yang salah" |

  Pencarian kata kunci biasa akan gagal di kasus-kasus ini, misalnya "kata sandi" ≠ "password". Embedding berhasil karena memetakan makna, termasuk bahasa informal dan slang ("duit", "nyicil", "nganter"), ke ruang vektor yang sama dengan FAQ formal. Skor parafrase (rata-rata 0.767) bahkan setara dengan query direct (0.764).
- Menggabungkan **question + answer** dalam satu unit membantu: query #3 bertanya "kapan" (durasi), dan informasi "3-7 hari kerja" ada di *jawaban* FAQ #25, bukan di pertanyaannya.

### 3.2 Query yang hasilnya kurang relevan
- **Peringkat 2–3 sering hanya "satu topik":** contohnya #2 → FAQ #44 (stok habis) dan #6 (status pesanan). Kategorinya sama (Pemesanan), tapi FAQ itu tidak menjawab. Ini wajar karena top-k selalu mengisi 3 slot. LLM berhasil mengabaikannya.
- **Margin tipis pada #6:** FAQ yang benar (#54, 0.717) hanya unggul 0.025 dari FAQ "paket rusak" (#16, 0.692). Kedua kasus memang mirip secara semantik (keluhan barang yang diterima). Pada knowledge base yang lebih besar, risiko salah urut seperti ini meningkat.
- **Out-of-KB (#7, #8):** FAISS tetap mengembalikan 3 hasil terdekat, karena tidak ada konsep "tidak ditemukan".
  - #7 (pengiriman luar negeri) mengambil FAQ pengiriman (#15, #11, #13): topiknya relevan, tapi tidak ada yang menjawab.
  - #8 (menjadi penjual) mengambil FAQ #1 "cara melakukan pemesanan **di platform ini**". Ini lebih karena kemiripan pola kalimat ("Bagaimana cara … di platform ini?") daripada kesamaan makna, jadi embedding juga sensitif pada struktur kalimat.

### 3.3 Skor similarity sebagai sinyal "tidak tahu"
- Rentang skor gemini-embedding **sempit**: query yang sama sekali tidak berhubungan ("resep membuat nasi goreng") pun masih mendapat skor ~0.57, sedangkan match terbaik ~0.81.
- Skor top-1 query in-KB terendah adalah **0.717** (#6), sedangkan skor out-of-KB tertinggi **0.681** (#8). Selisihnya hanya ~0.04. Karena itu `RELEVANCE_THRESHOLD` dikalibrasi ke **0.70**: pada data uji ini ambang tersebut memisahkan keduanya dengan benar.
- Namun threshold ini rapuh. Untuk "kenapa paket saya belum sampai?", FAQ #52 dan #14 (0.69) yang sebenarnya cukup relevan ikut ditandai *tidak relevan*. Threshold itu dikalibrasi dari 8 query saja, jadi **tidak dipakai untuk membuang hasil**. Keputusan akhir "ada jawaban / tidak" diserahkan ke LLM lewat instruksi prompt.

### 3.4 Kualitas jawaban LLM
- **In-KB (#1–#6):** jawaban faktual, tidak menambah angka/kebijakan di luar FAQ, mengikuti format (sapaan "Kak", ≤ 4 kalimat, langkah bernomor untuk prosedur, baris `Sumber: FAQ #id`). Pada #3 LLM menggabungkan dua FAQ (#25 + #27) menjadi satu jawaban utuh, contoh pemanfaatan context yang efektif.
- **Out-of-KB (#7, #8):** LLM **tidak berhalusinasi**. Meskipun context berisi FAQ pengiriman yang topiknya mirip, LLM tidak mengarang kebijakan pengiriman internasional atau cara menjadi penjual, melainkan memakai kalimat penolakan baku dan mengarahkan ke customer service. Grounding ini datang dari aturan eksplisit di bagian Task prompt.
- **Kelemahan:**
  - Aturan "sebutkan bagian yang tidak tersedia" belum konsisten diikuti. Pada #5 ("nyicil **tiap bulan**") LLM menjelaskan syarat cicilan, tapi tidak menyebut bahwa skema bulanan/tenor tidak ada di FAQ.
  - Jawaban LLM sedikit berbeda antar-run walau temperature 0.2. Pada run pertama, jawaban #5 diawali "tentu bisa!", yang terlalu yakin karena cicilan hanya untuk kartu kredit tertentu. Hasil retrieval selalu identik antar-run.
  - Kalimat penolakan kadang tidak persis verbatim ("Mohon maaf **Kak**, …"). Secara makna tetap benar, tapi pengecekan otomatis perlu memakai substring, bukan pencocokan persis.

## 4. Kesimpulan
Semantic search bekerja sangat baik untuk knowledge base kecil (59 FAQ) dengan entri pendek: semua query in-KB, termasuk parafrase dan bahasa informal, mengambil FAQ yang tepat di peringkat 1. Titik lemah utama ada pada **penanganan query di luar knowledge base di level retrieval** (skor out-of-KB dekat dengan skor in-KB). Pada prototype ini kelemahan tersebut ditutup oleh prompt yang memaksa LLM menjawab hanya dari context. Perbaikan lanjutan yang disarankan: kalibrasi threshold dengan lebih banyak query uji, re-ranking, dan evaluasi otomatis (mis. LLM-as-judge) sebelum dikembangkan menjadi RAG system penuh.
