# derma-triage

A privacy-first skin lesion triage classifier that runs **entirely in the browser** via ONNX Runtime Web and includes a **skin-tone fairness audit** across Fitzpatrick I–VI. Photos never leave the user's device.

**Live demo:** [derma.luisv.dev](https://derma.luisv.dev) · **Fairness audit:** [derma.luisv.dev/auditoria](https://derma.luisv.dev/auditoria)

![derma-triage preview](web/public/og-image.png)

> Academic project for *Fundamentals of Artificial Intelligence* at ITESO (presented at Expo DESI 2026). **Not a medical device and not a diagnosis.** Built to measure whether a dermatology classifier performs equitably across skin tones and how to ship ML safely in the browser.

---

## Key engineering & ML highlights

- **In-browser inference (`fp16`, 54 MB):** Runs a fine-tuned **ConvNeXt-T** directly in a Web Worker using **ONNX Runtime Web** (`WebGPU` with `WASM` fallback), caching weights in Cache Storage after the first visit.
- **Explainability & abstention:** Renders a client-side **Grad-CAM** heatmap over the cropped lesion and flags predictions below `0.60` calibrated confidence as uncertain rather than forcing a label.
- **Text-only LLM explanation guardrail:** Optional `/api/explain` endpoint powered by **Claude Haiku** (`@anthropic-ai/sdk` structured `json_schema` + Zod validation). Receives *only* the predicted class and calibrated probabilities—never the image—with Cloudflare Workers rate limiting and an automatic kill switch when no API key is set.
- **Leakage-resistant 5-fold evaluation:** Perceptual-hash near-duplicate removal (`16,577 → 16,352` Fitzpatrick17k images), 5-fold CV stratified by `class × Fitzpatrick tone`, temperature scaling (`ECE = 0.008`), and 1,000-sample paired bootstrap confidence intervals.
- **Fairness-gated quantization:** Compressed variants only ship if macro-F1 drops `≤ 0.01` and malignant recall drops `≤ 0.02` in *every* skin-tone group. Static `int8` collapsed macro-F1 to `0.560` and lost `26.8–39.8` pts of malignant recall, so `fp16` (`54 MB`) shipped instead of `fp32` (`107 MB`).
- **Train/serve parity tests:** TypeScript preprocessing (`web/lib/`) is tested against Python (`ml/preprocess.py`) in `web/tests/parity.test.ts` (`< 1e-4` input tensor diff, `< 1e-3` ONNX probability and Grad-CAM diff, matching top-1 class).

---

## Results

Evaluated on 16,352 de-duplicated clinical photos from **Fitzpatrick17k** using 5-fold cross-validation where every image is predicted once by a model that never saw it (`ml/metrics_report.py`).

### Overall performance (ConvNeXt-T, 5-fold pooled CV)

| Metric | Value [95% CI] |
|---|---|
| Accuracy | 0.863 [0.858, 0.869] |
| Macro-F1 | 0.768 [0.759, 0.776] |
| Malignant recall | 0.710 [0.691, 0.728] |
| AUROC macro (OvR) | 0.911 |
| ECE (15 bins) | 0.008 |

Because **73.0%** of the dataset is `non-neoplastic`, a trivial majority classifier reaches `0.730` accuracy with `0.000` malignant recall. Models are therefore selected on **macro-F1** and evaluated primarily on **malignant recall**.

### Fairness by Fitzpatrick skin tone

| Tone group | Images | Malignant cases | Malignant recall [95% CI] |
|---|---|---|---|
| **I–II** | 7,617 | 1,181 | **71.6%** [69.1, 74.1] |
| **III–IV** | 6,026 | 755 | **72.3%** [69.3, 75.4] |
| **V–VI** | 2,153 | 207 | **63.8%** [56.4, 70.0] |

- **Disparity:** Malignant recall drops **8.5 points** `[2.5, 16.8]` in dark skin tones (`V–VI`) compared to `III–IV`. Across individual folds the gap ranged from `0.019` to `0.202` (`0.092 ± 0.077`), showing that a single train/test split is unreliable for fairness claims.
- **Mitigation test:** Colour augmentation (`configs/convnext_coloraug.yaml`) did not close the gap (paired bootstrap intervals included zero) and slightly lowered overall macro-F1 (`0.759` vs `0.768`).

### Fine-tuned CNN vs zero-shot VLMs (matched false-alarm rate)

Evaluated on a 990-image malignant-enriched test subset at an equal false-positive rate (CNN threshold matched on validation):

| Comparison | VLM recall | CNN recall | Difference [95% CI] |
|---|---|---|---|
| **Claude Opus 5.5** vs ConvNeXt-T | 0.743 | **0.827** | **+0.084** [+0.036, +0.131] |
| **MedGemma 4B** vs ConvNeXt-T | 0.717 | **0.886** | **+0.168** [+0.120, +0.216] |

*(On Fitzpatrick V–VI alone, the subset contains 41 malignant images and per-tone intervals include zero.)*

### Quantization gate

| Variant | Size | Macro-F1 | Malignant recall drop (I–II / III–IV / V–VI) | Gate |
|---|---|---|---|---|
| `fp32` | 107 MB | 0.771 | — | baseline |
| `fp16` | **54 MB** | **0.771** | `0.000 / 0.000 / −0.024` | **pass (deployed)** |
| `int8` (static QDQ, per-channel) | 28 MB | 0.560 | `0.398 / 0.351 / 0.268` | **fail** |

---

## Architecture

```
ml/ (Python, PyTorch + timm)                      web/ (Next.js 16 on Cloudflare Workers)
 data → split → train (5 folds) → evaluate         app/            Analyze view & /auditoria
   → pool folds → compare → export ONNX            lib/inference/  ONNX Runtime Web Worker (WebGPU → WASM)
   → quantize → quant gate ──── model.onnx ──────▶ R2 bucket       Model hosting (fp16, cached locally)
   → aggregate ─────────────── summary.json ─────▶ public/audit/   Audit dashboard data (Zod-validated)
   → make_parity_fixtures ──── expected tensors ─▶ tests/          JS/Python tensor, prob & CAM parity
```

### Repository layout

| Path | Contents |
|---|---|
| `web/` | Next.js App Router frontend, Web Worker inference, Grad-CAM canvas, `/auditoria` dashboard, `/api/explain` route, OpenNext Cloudflare config, Vitest suite |
| `ml/` | Dataset prep, perceptual-hash deduplication, stratified CV splits, training, temperature calibration, bootstrap CIs, ONNX export, quantization gate, Grad-CAM, metrics sheet |
| `ml/vlm/` | Zero-shot evaluation for Claude Opus 5.5 and MedGemma 4B plus equal-FPR operating point matching |
| `configs/` | YAML configs for baseline ConvNeXt-T, EfficientNet, colour augmentation, and tone reweighting |
| `contracts/` | JSON contract example (`audit-summary.example.json`) shared between ML pipeline and web UI |
| `tests/` | Python pytest suite (split leakage check, schema validation, ONNX parity, quantization gate) |
| `docs/superpowers/` | Architecture specs and implementation plans |
| `entregas/` | Academic deliverables in Spanish (technical report PDF, Expo DESI 2026 poster, packaging scripts) |

---

## Running locally

### Web app (`web/`)

```bash
cd web
npm install
npm run dev        # http://localhost:3000 (uses model URL from .env.development)
npm test           # Vitest: JS/Python parity, schema, and CV-group tests
npm run build      # Next.js production build
npm run deploy     # OpenNext build + deploy to Cloudflare Workers
```

### ML pipeline (Python ≥ 3.11)

```bash
uv sync --extra dev                       # or: python -m venv .venv && pip install -e ".[dev]"
pytest                                    # leakage, schema, ONNX parity & quantization gate tests

python -m ml.data.download --out data/raw
python -m ml.data.prepare --raw data/raw --out data/processed
python -m ml.data.split --data data/processed
python -m ml.train --config configs/convnext_base.yaml --fold 0
python -m ml.evaluate --run runs/convnext_base_f0
python -m ml.pool_folds --config convnext_base --runs runs
python -m ml.export --run runs/convnext_base_f0 --out artifacts
python -m ml.quantize --artifacts artifacts --data data/processed
python -m ml.quant_gate --artifacts artifacts --data data/processed --out runs/quant_gate.json
python -m ml.metrics_report
```

Training ran on an RTX 5050 Laptop GPU (8 GB): ~12 minutes per 15-epoch fold, 13 runs total (~2.5 GPU hours); `notebooks/kaggle_train.ipynb` provides a Kaggle launcher. To test the web pipeline without downloading the dataset, `python -m ml.export --dummy --out artifacts` generates a random-weight ONNX model.

<details>
<summary>Academic deliverables &amp; notebook reproduction (Spanish / ITESO)</summary>

| Deliverable | Path |
|---|---|
| Executed Jupyter Notebook (full pipeline) | `reports/resultados.ipynb` |
| Technical Report (PDF + HTML source) | `entregas/informe/informe-tecnico.pdf` (`entregas/informe/build.py`) |
| Expo DESI 2026 Poster | `entregas/poster-final-ExpoDESI-2026.pptx` |
| Problem Definition (Deliverable 1) | `entregas/entregable-1-definicion-del-problema.pdf` |
| Dataset metadata & CV splits | `data/raw/*.csv`, `data/processed/splits.csv` |

The notebook runs end-to-end without a GPU (~1 min) using precomputed fold predictions (`runs/**/*.csv`, `*.json`) and `artifacts/model-fp16.onnx`:

```bash
uv sync --extra dev
.venv/bin/python -m ipykernel install --user --name fia-proyecto
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=fia-proyecto reports/resultados.ipynb
```

</details>

---

## Data & licence

The dataset is [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k). Its licence does not permit redistributing dataset images, so **this repository contains no dataset photos** (parity fixtures in `web/tests/fixtures/parity/` are synthetic) and no figures built from raw images.

## Team

- **Jaime Contreras**
- **Luis Velasco** — [luisv.dev](https://luisv.dev)

Team **Los Tejuinos** · Fundamentals of Artificial Intelligence, ITESO (taught by Fernando Velasco Loera) · Presented at Expo DESI 2026.
