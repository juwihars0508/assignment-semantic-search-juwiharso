# Semantic Search & LLM Application: Asisten FAQ Customer Service E-Commerce

Prototype aplikasi **semantic search + LLM** yang menjawab pertanyaan pelanggan e-commerce secara otomatis berdasarkan knowledge base FAQ. Pipeline: FAQ → embedding (Gemini Embeddings API) → vector database (FAISS) → semantic search → prompt terstruktur → jawaban dari Gemini LLM.

> Individual Assignment, AI Engineering Bootcamp (ReWork): *Advanced Prompt Engineering & Context Management*.

---

## 1. Problem Statement

### Objective
Tim customer service sebuah e-commerce menerima ratusan pertanyaan repetitif setiap hari seputar pemesanan, pengiriman, pembayaran, hingga pengembalian barang. Tujuan prototype ini:

1. **Menemukan entri FAQ paling relevan** terhadap pertanyaan pelanggan, **meskipun pelanggan memakai kata-kata berbeda** dari FAQ (sinonim, parafrase, bahasa informal). Inilah alasan memakai *semantic search* dan bukan pencarian kata kunci.
2. **Menyusun jawaban yang natural** menggunakan LLM, dengan FAQ hasil retrieval sebagai satu-satunya sumber informasi.
3. **Mengakui ketidaktahuan**: jika informasi tidak ada di FAQ, sistem mengatakannya dan mengarahkan pelanggan ke customer service, bukan mengarang jawaban.

Prototype ini menjadi fondasi sebelum dikembangkan menjadi RAG (Retrieval-Augmented Generation) system yang lebih lengkap.

### Sumber & Struktur Knowledge Base
- **Sumber:** `data/ecommerce_faq_knowledge_base.csv`, dataset FAQ yang dibagikan pada assignment (tidak diubah).
- **Ukuran:** 59 entri, 4 kolom, tanpa missing value maupun duplikat.

| Kolom | Keterangan |
|---|---|
| `faq_id` | ID unik entri (1–59) |
| `category` | Kategori topik |
| `question` | Pertanyaan FAQ (5–11 kata) |
| `answer` | Jawaban FAQ (11–23 kata) |

| Kategori | Jumlah | Kategori | Jumlah |
|---|---|---|---|
| Pemesanan | 9 | Akun | 7 |
| Pengiriman | 9 | Produk | 7 |
| Pembayaran | 8 | Promo | 6 |
| Pengembalian | 8 | Customer Service | 5 |

### Batasan & Asumsi
- Sistem **hanya menjawab berdasarkan FAQ yang tersedia**. Pengetahuan umum LLM tidak boleh dipakai. Pertanyaan di luar FAQ dijawab dengan kalimat penolakan baku dan saran menghubungi customer service.
- Sistem **tidak memiliki akses** ke data pesanan, akun, atau status pengiriman real-time milik pelanggan; ia hanya memberi informasi umum.
- Satu entri FAQ (question + answer) = satu unit retrievable. **Tidak ada chunking** karena setiap entri pendek (< 40 kata), dan chunking bukan learning objective sesi ini.
- Knowledge base asli di `data/` **tidak diubah**. Kolom gabungan hanya dibuat di memori (DataFrame).
- Pertanyaan pelanggan diasumsikan berbahasa Indonesia (formal maupun informal), satu topik per pertanyaan.

---

## 2. Alur Sistem

```
 ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐    ┌────────────┐
 │  INGEST  │ →  │  EMBED   │ →  │  STORE   │ →  │ RETRIEVE  │ →  │  GENERATE  │
 │ CSV FAQ  │    │ Gemini   │    │  FAISS   │    │  top-k    │    │ prompt +   │
 │ → unit   │    │ embedding│    │ IndexFlat│    │  cosine   │    │ Gemini LLM │
 │ teks     │    │ 768-dim  │    │ IP       │    │ similarity│    │ → jawaban  │
 └──────────┘    └──────────┘    └──────────┘    └───────────┘    └────────────┘
```

| Tahap | Implementasi (notebook section) |
|---|---|
| **Ingest** | (§1–2) CSV dimuat dengan Pandas dan strukturnya diperiksa. Setiap entri digabung menjadi satu unit teks: `Kategori: … / Pertanyaan: … / Jawaban: …`. Answer ikut digabung karena informasi yang dicari pelanggan (durasi, syarat, langkah) sering hanya ada di jawaban. |
| **Embed** | (§3) 59 unit di-embed dengan `gemini-embedding-2` (`output_dimensionality=768`) secara batch dengan retry. Vektor dinormalisasi (L2 norm = 1). Shape `(59, 768)`, norma, dan NaN diverifikasi. Embedding di-cache ke `vector_store/` agar tidak memanggil API ulang. |
| **Store** | (§4) Vektor dimasukkan ke `faiss.IndexFlatIP`. Karena vektor ternormalisasi, inner product = **cosine similarity**. Diverifikasi `index.ntotal == 59`, lalu index disimpan ke `vector_store/faq_index.faiss` beserta metadata. |
| **Retrieve** | (§5) `semantic_search(query, top_k)`: query di-embed dengan model yang sama → `index.search` → mengembalikan `faq_id`, kategori, question, answer, **similarity score**, dan flag `relevant` (skor ≥ 0.70). |
| **Generate** | (§6–7) `build_prompt` menyusun prompt **Persona–Task–Context–Format** dan menyisipkan hasil retrieval di `<context>`. `generate_answer(query)` menjalankan alur **query → retrieval → prompt → jawaban** memakai `gemini-3.5-flash-lite` (temperature 0.2). |

### Desain Prompt
| Bagian | Isi |
|---|---|
| **Persona** *(system instruction)* | "Asisten CS" e-commerce yang ramah, sopan, empatik, menyapa dengan "Kak"; tidak punya akses ke data pesanan/akun. |
| **Task** | Jawab **hanya** dari FAQ di Context; jangan menambah angka/biaya/kebijakan; abaikan FAQ yang tidak relevan; sebutkan bagian yang tidak tersedia; jika tidak ada FAQ yang menjawab, gunakan kalimat penolakan baku. |
| **Context** | Top-3 FAQ hasil semantic search dalam tag `<faq id=… kategori=… skor_relevansi=…>`. |
| **Format** | Bahasa Indonesia natural, maksimal 4 kalimat, langkah bernomor untuk prosedur, diakhiri `Sumber: FAQ #id` (atau `Sumber: -` saat menolak). |

---

## 3. Hasil Pengujian & Analisis Relevansi

Diuji dengan **8 query**: 2 *direct*, 4 *parafrase/informal*, 2 *di luar knowledge base*. Setiap query diberi FAQ yang diharapkan (*ground truth*) sehingga akurasi bisa diukur. Analisis lengkap per query ada di [`documentation/retrieval_test_results.md`](documentation/retrieval_test_results.md).

| # | Tipe | Query | Expected | Top-1 (skor) | Hit@1 | Jawaban LLM |
|---|---|---|---|---|---|---|
| 1 | direct | Metode pembayaran apa saja yang tersedia? | 17 | 17 (0.770) | ✅ | ✅ Akurat |
| 2 | direct | Bagaimana cara membatalkan pesanan? | 3 | 3 (0.757) | ✅ | ✅ Akurat |
| 3 | parafrase | Duit saya kapan balik kalau barangnya udah saya retur? | 25 | 25 (0.808) | ✅ | ✅ Gabungkan FAQ #25 + #27 |
| 4 | parafrase | Aku lupa kata sandi, gimana caranya biar bisa masuk lagi? | 32 | 32 (0.792) | ✅ | ✅ Langkah bernomor |
| 5 | parafrase | Bisa nggak belanjanya dibayar nyicil tiap bulan? | 20 | 20 (0.750) | ✅ | ⚠️ Benar, tapi tidak menyebut info "bulanan" tak tersedia |
| 6 | parafrase | Kurirnya nganter barang tapi isinya beda sama yang saya beli | 54 | 54 (0.717) | ✅ | ✅ Akurat |
| 7 | out-of-KB | Apakah bisa kirim barang ke luar negeri, misalnya ke Singapura? | – | 15 (0.667) | – | ✅ Menolak, tanpa halusinasi |
| 8 | out-of-KB | Bagaimana cara membuka toko dan menjadi penjual di platform ini? | – | 1 (0.681) | – | ✅ Menolak, tanpa halusinasi |

**Ringkasan:** Hit@1 = **6/6**, Hit@3 = **6/6** untuk query in-KB; **2/2** query out-of-KB ditolak dengan benar.

**Analisis singkat:**
- **Retrieval akurat**, termasuk pada parafrase yang hampir tidak berbagi kata kunci dengan FAQ ("kata sandi" → "password", "duit balik … retur" → "refund", "nyicil" → "cicilan"). Embedding menangkap makna, bukan kecocokan kata. Skor parafrase (rata-rata 0.767) setara dengan direct (0.764).
- **Kurang relevan:** peringkat 2–3 sering hanya "satu kategori" tapi tidak menjawab. Pada query out-of-KB, FAISS tetap mengembalikan FAQ terdekat (mis. FAQ pengiriman domestik untuk pertanyaan pengiriman luar negeri, atau FAQ #1 karena kemiripan pola kalimat "… di platform ini?").
- **Skor bukan pemisah yang andal:** skor out-of-KB (0.667–0.681) hanya ~0.04 di bawah query in-KB terlemah (0.717), dan teks yang tidak berhubungan sama sekali pun mendapat ~0.57. Threshold 0.70 hanya dipakai sebagai sinyal, bukan filter.
- **LLM grounded:** jawaban in-KB faktual dan sesuai format. Pada query out-of-KB, LLM menolak meskipun context berisi FAQ yang topiknya mirip. Jadi prompt-lah yang mencegah halusinasi.

---

## 4. Keterbatasan Sistem

1. **Retrieval tidak bisa "tidak menemukan".** FAISS selalu mengembalikan top-k, dan rentang skor cosine gemini-embedding sempit (~0.55–0.81), sehingga sulit membuat threshold yang andal untuk mendeteksi pertanyaan di luar FAQ. Penolakan bergantung pada kepatuhan LLM terhadap prompt.
2. **Threshold dikalibrasi dari 8 query saja.** Nilai 0.70 bisa salah menandai FAQ yang sebenarnya relevan (mis. FAQ #52/#14 untuk "paket belum sampai" bernilai 0.69).
3. **Margin peringkat tipis untuk topik berdekatan** (mis. "barang salah" vs "barang rusak", selisih 0.025). Risiko salah urut meningkat bila knowledge base bertambah besar.
4. **Kepatuhan LLM tidak 100% dan tidak deterministik.** Aturan "sebutkan bagian yang tidak tersedia" tidak selalu diikuti, dan wording jawaban berubah antar-run walau temperature rendah.
5. **Single-turn & tanpa data pelanggan.** Tidak ada riwayat percakapan, dan tidak bisa menjawab pertanyaan spesifik akun ("pesanan saya nomor X sampai mana?").
6. **Pertanyaan multi-topik** (mis. refund + ganti alamat sekaligus) hanya terlayani sebatas FAQ yang masuk top-3.
7. **Ketergantungan pada API eksternal**: butuh koneksi internet, API key, dan terkena rate limit (sudah ditangani dengan retry sederhana).
8. **Evaluasi masih manual** dan berskala kecil (8 query). Belum ada metrik otomatis untuk kualitas jawaban (mis. LLM-as-judge, faithfulness).

---

## 5. Struktur Project

```
assignment-semantic-search-juwiharso/
├── data/
│   └── ecommerce_faq_knowledge_base.csv     # knowledge base asli (tidak diubah)
├── notebook/
│   └── starter_notebook_semantic_search.ipynb  # seluruh pipeline + pengujian (sudah dijalankan)
├── vector_store/                            # dihasilkan oleh notebook
│   ├── faq_index.faiss                      # FAISS index (59 vektor, 768 dim)
│   ├── faq_metadata.csv                     # mapping posisi index → FAQ
│   ├── faq_embeddings.npy                   # cache embedding
│   └── faq_documents.json                   # teks unit retrievable (validasi cache)
├── documentation/
│   ├── retrieval_test_results.md            # analisis pengujian lengkap
│   └── retrieval_test_results.json          # hasil mentah pengujian (query, skor, jawaban LLM)
├── .env.example                             # template API key
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 6. Cara Menjalankan

**Prasyarat:** Python 3.10–3.13 (faiss-cpu belum tersedia untuk Python 3.15) dan Gemini API key dari [Google AI Studio](https://aistudio.google.com/apikey).

1. **Clone repository & masuk ke folder project**
   ```bash
   git clone https://github.com/juwihars0508/assignment-semantic-search-juwiharso.git
   cd assignment-semantic-search-juwiharso
   ```
2. **Buat virtual environment & install dependency**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. **Set API key**: salin `.env.example` menjadi `.env`, lalu isi:
   ```
   GEMINI_API_KEY=isi_api_key_anda
   ```
4. **Jalankan notebook**
   - Buka `notebook/starter_notebook_semantic_search.ipynb` di VS Code / Jupyter, pilih kernel `.venv`, lalu **Run All**; atau
   - Jalankan dari terminal (dari folder `notebook/`):
     ```bash
     cd notebook
     jupyter nbconvert --to notebook --execute --inplace starter_notebook_semantic_search.ipynb
     ```

**Catatan:**
- Jika `vector_store/faq_embeddings.npy` sudah ada dan isinya cocok dengan knowledge base, embedding FAQ **dimuat dari cache** sehingga tidak memanggil API lagi. Hapus folder `vector_store/` untuk membuat ulang embedding dan index dari nol.
- Notebook dapat dijalankan dari folder `notebook/` maupun dari root project (path diatur otomatis).
- Jawaban LLM bisa sedikit berbeda wording-nya antar-run, tetapi hasil retrieval tetap sama.
- Untuk mencoba pertanyaan sendiri setelah notebook dijalankan: `answer, sources = generate_answer("pertanyaan Anda")`.
