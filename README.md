# Transformers in Action (Manning)

**Reproduksi Kode, Pendalaman Teori Deep Learning & LLM (Bahasa Indonesia), dan Hasil Eksekusi Terverifikasi di Google Colab GPU T4**  
**Referensi Utama:** *Transformers in Action* — Nicole Koenigstein (Manning Publications)

---

## Deskripsi Proyek

Repositori ini berisi reproduksi kode lengkap, penjelasan teori mendalam (disertai rumusan matematis LaTeX), eksperimen pelatihan & evaluasi nyata berbasis **PyTorch dan Hugging Face**, serta **34 grafik visualisasi ter-render** untuk seluruh **10 Bab** buku ***Transformers in Action*** (Manning).

Seluruh **10 notebook (`46/46` sel kode)** telah dieksekusi dan diverifikasi dengan **0 error** menggunakan lingkungan **Google Colab NVIDIA Tesla T4 GPU** (PyTorch `2.14.1+cu130`, Transformers `5.24.1`), sehingga setiap tabel metrik, laporan klasifikasi, dan visualisasi grafik langsung tampil rapi saat dibuka di GitHub maupun dijalankan ulang di Google Colab.

---

## Ringkasan Seluruh Bab & Hasil Eksekusi Aktual (Bab 1–10)

| Bab | Berkas Notebook | Ringkasan Materi & Eksperimen Utama | Hasil Aktual Terverifikasi (Colab T4) |
| :---: | :--- | :--- | :--- |
| **01** | [`01_the_need_for_transformers.ipynb`](./01_the_need_for_transformers.ipynb) | Benchmark latensi **LSTM vs Transformer**, bukti faktor skala $1/\sqrt{d_k}$, visualisasi **4 Multi-Head Attention Heatmaps nyata BERT**, 3 Hugging Face *pipelines* (Sentiment, NER, Zero-Shot), & *Few-Shot In-Context Learning* (FLAN-T5) | **0 error** (`5` grafik) — Prediksi *Few-Shot ICL* tepat (`Shipping`) |
| **02** | [`02_a_deeper_look_into_transformers.ipynb`](./02_a_deeper_look_into_transformers.ipynb) | Bukti **Vanishing & Exploding Gradients + Gradient Clipping**, *LayerNorm*, **Sinusoidal Positional Encoding**, implementasi & training penuh **MiniSeq2SeqTransformer** (668.438 param) + *Cross-Attention Alignment* | **0 error** (`3` grafik) — Rasio gradien RNN `1.97e-09` vs Transformer `0.0156`; Val Token Acc **`74,69%`** (Epoch 35, masih meningkat) |
| **03** | [`03_model_families_and_architecture_variants.ipynb`](./03_model_families_and_architecture_variants.ipynb) | Tokenisasi **BPE** dari nol, blok decoder modern (**RMSNorm, SwiGLU, GQA**), **MLM BERT (80/10/10)**, **MiniLM Dense Embeddings** (PCA 2D + Cosine Heatmap), & training **Sparse MoE (8 Experts, Top-2)** + *Auxiliary Load-Balancing Loss* | **0 error** (`4` grafik) — BPE kompresi **`2,96×`** (`3.420 → 1.155` token); *Load-Balancing Loss* menekan Std Dev beban MoE dari **`2,73% → 0,17%`** |
| **04** | [`04_text_generation_strategies_and_prompting_techniques.ipynb`](./04_text_generation_strategies_and_prompting_techniques.ipynb) | Inspeksi distribusi *next-token* nyata **GPT-2** vs Temperature/Top-$p$, benchmark 6 strategi decoding (**Greedy, Beam Search, Temperature, Top-$k$, Nucleus**) dengan *Distinct-2* & *Perplexity*, serta uji **Zero-Shot vs Few-Shot vs CoT (FLAN-T5-Base)** | **0 error** (`3` grafik) — Beam Search Perplexity terbaik **`4,51`** (*Distinct-2* `0,902`), Top-$k$ *Distinct-2* **`0,985`** vs Greedy *Repetition* `27,3%` |
| **05** | [`05_preference_alignment_and_retrieval_augmented_generation.ipynb`](./05_preference_alignment_and_retrieval_augmented_generation.ipynb) | Kurva **PPO Clipped Objective**, **DPO Training Loop nyata (DistilGPT-2)**, perbandingan IPO/KTO/ORPO, serta **RAG End-to-End** (*Sparse vs Dense vs Hybrid + Cross-Encoder Reranking* + *Grounded Generation* FLAN-T5) | **0 error** (`3` grafik) — **DPO Loss `0,6436 → 0,0000`**, **Reward Margin `+12,80`**, **Implicit Acc `100%`**; **RAG Recall@1 `100%` & MRR `1,00`** |
| **06** | [`06_multimodal_models.ipynb`](./06_multimodal_models.ipynb) | **ViT Patch Embedding**, **Perceiver Resampler**, klasifikasi **Zero-Shot CLIP (`openai/clip-vit-base-patch32`)** nyata, **Video 3D Tubelets (`Conv3d`)**, **Audio STFT Log-Spectrogram 2D**, & **Multimodal RAG** lintas teks–tabel–citra | **0 error** (`4` grafik) — Perceiver kompresi **`3,1×`** token; **CLIP Zero-Shot `100,0%` (4/4)**; Multimodal RAG `50,0%` (mengilustrasikan *CLIP modality gap*) |
| **07** | [`07_efficient_and_specialized_small_language_models.ipynb`](./07_efficient_and_specialized_small_language_models.ipynb) | **Fine-Tuning Nyata SLM (`distilbert-base-uncased`)** pada *Twitter Financial News Sentiment* (*Class-Weighted CrossEntropy + AdamW + Warmup*) + adaptasi **FLAN-T5-Small** untuk nada empatis & terjemahan | **0 error** (`2` grafik) — DistilBERT Finansial **Val Acc `82,50%`**, **Macro F1 `75,28%`** (Epoch 3); Adaptasi FLAN-T5 menurunkan **Perplexity `12,1×`** (`12,15 → 1,01`) |
| **08** | [`08_training_and_evaluating_large_language_models.ipynb`](./08_training_and_evaluating_large_language_models.ipynb) | Benchmark **SGD vs Momentum vs Adam vs AdamW** + *experiment ledger*, **Full FT vs LoRA vs DoRA**, konstruksi **16 Level NF4 (QLoRA)** vs INT4/INT8, implementasi resmi Hugging Face **`peft`**, & evaluasi **ROUGE-1/2/L** | **0 error** (`2` grafik) — **AdamW `85,2%`** vs SGD `69,6%`; **NF4 `29,2%` lebih akurat** dari INT4 Uniform; PEFT LoRA hanya **`1,31%`** param latih; **ROUGE-1/L `0,848`** |
| **09** | [`09_optimizing_and_scaling_large_language_models.ipynb`](./09_optimizing_and_scaling_large_language_models.ipynb) | **L1 Magnitude Pruning** (0%–92% + *recovery FT*), **Knowledge Distillation** (*Teacher 56× → Tiny Student*), sharding VRAM **DDP vs ZeRO-1/2/3**, speedup **KV-Cache**, **FlashAttention (*Tiled Online Softmax*)**, & **RoPE Long-Context** | **0 error** (`3` grafik) — Teacher **`98,00%`**, Tiny Student `95,33%` (kompresi `56,3×`); **FlashAttention Max Abs Error `3,87e-07`** (eksak secara numerik!) |
| **10** | [`10_ethical_and_responsible_large_language_models.ipynb`](./10_ethical_and_responsible_large_language_models.ipynb) | Probing bias profesi nyata **BERT**, audit & mitigasi *Group Fairness* (**DPD, EOD, Disparate Impact**), **XAI Nyata pada DistilBERT (Feature Ablation gaya Captum vs LIME)**, pilar **FMTI**, & **Multi-Layer Security Guardrail** | **0 error** (`3` grafik) — Mitigasi Fairness: **Acc `94,90% → 97,05%`**, **DPD `0,0621 → 0,0062`**, **EOD `0,1130 → 0,0084`**; **Guardrail F1 `100%`** (`16/16` tepat) |

---

## Struktur Repositori

```text
.
├── 01_the_need_for_transformers.ipynb
├── 02_a_deeper_look_into_transformers.ipynb
├── 03_model_families_and_architecture_variants.ipynb
├── 04_text_generation_strategies_and_prompting_techniques.ipynb
├── 05_preference_alignment_and_retrieval_augmented_generation.ipynb
├── 06_multimodal_models.ipynb
├── 07_efficient_and_specialized_small_language_models.ipynb
├── 08_training_and_evaluating_large_language_models.ipynb
├── 09_optimizing_and_scaling_large_language_models.ipynb
├── 10_ethical_and_responsible_large_language_models.ipynb
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan Ulang Notebook

### Opsi 1: Google Colab (Direkomendasikan — GPU T4 Gratis)
1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih **File → Open notebook → GitHub** lalu masukkan URL repositori ini:
   `https://github.com/sebastianvettel1212/Transformers-in-Action-MANNING`
3. Pilih **Runtime → Change runtime type → Hardware accelerator: `T4 GPU` → Save**.
4. Klik **Runtime → Run all** (seluruh pustaka diinstal otomatis di sel pertama dan semua model Hugging Face bersifat terbuka tanpa memerlukan token autentikasi).

### Opsi 2: Lingkungan Lokal
```bash
git clone https://github.com/sebastianvettel1212/Transformers-in-Action-MANNING.git
cd Transformers-in-Action-MANNING

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

---

## Referensi
- **Nicole Koenigstein** — *Transformers in Action* (Manning Publications).
- **Vaswani et al. (2017)** — *Attention Is All You Need*.
- **Hugging Face Documentation** — `transformers`, `datasets`, `peft`, `sentence-transformers`.
