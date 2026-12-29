# PlantCare AI — Plant Disease Detection Using ML & NLP

PlantCare AI is a full-stack university project that screens plant leaf diseases using **two clearly separated real AI pipelines**:

1. **Image Disease Detection (Machine Learning):** A **MobileNetV2** CNN fine-tuned on the **38-class PlantVillage dataset** computes genuine softmax probabilities from uploaded or camera-captured leaf photos.
2. **Symptom Analysis (NLP):** A local, offline **`scikit-learn` TF-IDF + Cosine Similarity** engine analyzes natural-language symptom descriptions with synonym expansion and crop detection — returning clearly labeled *text-based possible matches* (zero API keys required).

Built mobile-first with **React + TypeScript + FastAPI** so it works cleanly on Android phone screens as well as desktops.

---

## Architecture & Workflow

```mermaid
flowchart LR
    U["Android / Web Browser<br/>(React + TypeScript + Vite)"]
    API["FastAPI Backend<br/>(Validation, CORS, Env Config)"]
    ML["ML Vision Pipeline<br/>MobileNetV2 (PyTorch / HF)<br/>38 PlantVillage Classes"]
    NLP["NLP Symptom Engine<br/>TF-IDF + Cosine Similarity<br/>(scikit-learn)"]
    DB["Disease Knowledge Base<br/>data/diseases.json (38 entries)"]
    LLM["Optional External AI API<br/>(Disabled unless key set)"]

    U -- "POST /api/predict/image" --> API
    U -- "POST /api/analyze/symptoms" --> API
    U -- "GET /api/diseases" --> API
    API --> ML --> DB
    API --> NLP --> DB
    NLP -. "Optional if PLANTCARE_LLM_API_KEY set" .-> LLM
```

---

## Project Structure

```text
PlantCare-AI/
├── ml/
│   ├── predict.py            # Real MobileNetV2 inference pipeline (CLI + importable)
│   ├── train.py              # Full PyTorch transfer-learning training script
│   └── download_dataset.py   # PlantVillage Kaggle / Colab setup helper
├── backend/
│   ├── config.py             # Env-based settings (never hardcodes secrets)
│   ├── disease_db.py         # 38-class database loader & search
│   ├── ml_service.py         # Adapts ML predictions + care recommendations
│   ├── nlp_service.py        # Local TF-IDF + Cosine Similarity + optional LLM hook
│   ├── schemas.py            # Pydantic request/response models
│   ├── main.py               # FastAPI server + optional built SPA serving
│   └── tests/
│       └── test_api.py       # Automated pytest suite (DB, NLP, API, real ML)
├── data/
│   └── diseases.json         # Complete 38-class agricultural care database
├── frontend/
│   ├── public/hero-leaf.jpg  # Botanical hero photo
│   └── src/
│       ├── api.ts            # Typed FastAPI client
│       ├── types.ts          # Shared TypeScript interfaces
│       ├── storage.ts        # Browser session history (localStorage)
│       ├── index.css         # Green & white mobile-first design system
│       ├── components/Layout.tsx
│       └── pages/            # Home, Detect, Symptoms, Library, Results, About
├── docs/
│   └── VIVA_QA.md            # Beginner-friendly Viva Q&A (25 questions)
├── .env.example              # Safe environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Machine Learning Details (Honest Summary)

- **Default Model:** `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification` (publicly available MobileNetV2 fine-tuned on the 38-class PlantVillage dataset).
- **Reported Validation Accuracy:** `78.58%` (`eval_loss: 1.0461`, 8 epochs) per the model's `all_results.json` on Hugging Face.
- **Preprocessing:** EXIF orientation fix (important for Android camera photos), RGB conversion, resize shortest edge to `256 px`, center-crop to `224 × 224`, rescale `[0, 1]`, normalize `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`.
- **Output:** Genuine softmax probabilities for top-5 classes, latency in milliseconds, confidence tier (`high` / `moderate` / `low`), and automatic uncertainty warnings when confidence falls below `PLANTCARE_LOW_CONFIDENCE_THRESHOLD` (`0.55`).
- **Training Your Own Checkpoint:** Run `ml/train.py` in free **Google Colab** (works from Chrome on Android!) or on a PC with PlantVillage:
  ```bash
  python -m ml.download_dataset --source kaggle --out ./data/plantvillage
  python -m ml.train --data-dir ./data/plantvillage --epochs 10 --batch-size 32
  export PLANTCARE_MODEL_PATH=ml/checkpoints/mobilenetv2_plantcare
  ```
- **Known Limitation (Domain Shift):** PlantVillage consists mainly of single leaves on plain lab backgrounds. Outdoor farm photos with shadows, multiple objects, or crops outside the 14 supported plants may produce incorrect or uncertain predictions. Always verify serious crop decisions with an agricultural extension specialist.

---

## NLP Symptom Analysis Details (TF-IDF + Google Gemini API)

- **Step 1 — Local Statistical NLP:** Always runs locally with `scikit-learn` (`TfidfVectorizer` with unigrams & bigrams + sublinear TF scaling + `cosine_similarity`) over all 38 disease entries in `data/diseases.json`, including agricultural synonym expansion, auto crop detection, and matched-term explanations.
- **Step 2 — Google Gemini API (Backend Env Var `GEMINI_API_KEY`):** When `GEMINI_API_KEY` is set on the backend, FastAPI calls the official Gemini REST endpoint (`gemini-3.5-flash-lite` by default, configurable via `GEMINI_MODEL`) using the **`x-goog-api-key` HTTP header** (never in the URL, never exposed to the frontend) and structured JSON output (`responseSchema`). Gemini returns:
  - Plain-English `symptom_summary`
  - Ranked `possible_diseases` with likelihood & reasoning
  - Safe, beginner-friendly `plant_care_guidance`
  - `questions_to_narrow_down` and `when_to_seek_expert`
- **Graceful Fallback:** If `GEMINI_API_KEY` is missing, invalid, rate-limited (`429`), or times out, the backend cleanly returns local TF-IDF matches with a safe error notice (and never leaks the API key).
- **No False Claims:** Does not claim to be a custom-trained neural NLP model, and explicitly sets `external_ai_used: true` when Gemini responds.

### Where to Add `GEMINI_API_KEY`

- **Local PC / Termux:** Copy `.env.example` to `.env` (already in `.gitignore`) and set:
  ```env
  GEMINI_API_KEY=your_key_here
  GEMINI_MODEL=gemini-3.5-flash-lite
  ```
- **Google Colab:** Use Colab Secrets (`userdata.get('GEMINI_API_KEY')`) or `%env GEMINI_API_KEY=your_key_here`.
- **Cloud Hosting (Render / Hugging Face Spaces / Railway):** Add `GEMINI_API_KEY` in the dashboard's **Environment Variables / Secrets** panel. Never place it in `frontend/` or commit it to GitHub.

---

## Supported Crops (14 Crops, 38 Classes)

Apple, Bell Pepper, Blueberry, Cherry, Corn (Maize), Grape, Orange (Citrus), Peach, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.

---

## REST API Endpoints

| Method | Endpoint | Purpose |
| ------ | -------- | ------- |
| `GET` | `/api/health` | Backend, ML model, NLP engine, and DB status |
| `GET` | `/api/diseases` | Search/filter diseases (`?q=`, `?crop=`, `?category=`) |
| `GET` | `/api/diseases/stats` | Dataset counts & supported crop list |
| `GET` | `/api/diseases/{id}` | Full record & care recommendations for one class |
| `POST` | `/api/predict/image` | Upload leaf image (`multipart/form-data`) for real ML prediction |
| `POST` | `/api/analyze/symptoms` | Submit symptom text (JSON) for NLP matching |

Interactive Swagger docs are automatically available at `http://localhost:8000/docs`.

---

## How to Run Locally

### 1. Backend (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env               # optional
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

> First image prediction downloads the compact MobileNetV2 weights from Hugging Face and caches them automatically.

### 2. Frontend (Node.js 20+)

```bash
cd frontend
npm install
npm run dev
```

Open the printed URL (default `http://localhost:5173`). Vite automatically proxies `/api` requests to FastAPI on port `8000`.

### 3. Single-Server Production Build

```bash
cd frontend && npm run build && cd ..
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

FastAPI automatically serves `frontend/dist/` from the same port!

### 4. CLI ML Inference (No Server Needed)

```bash
python3 -m ml.predict path/to/leaf.jpg --top-k 5
```

---

## Testing

```bash
# Run automated backend, database, NLP, validation & real ML tests
python3 -m pytest -v backend/tests/test_api.py

# Verify TypeScript compilation & Vite production build
cd frontend && npm run build
```

Verified tests in the cloud environment:
- All **8/8 `pytest` tests** passed (38/38 exact model-to-database label alignment, health, library search/404, NLP Early Blight & Powdery Mildew matching, validation, invalid/corrupt image rejection, and real MobileNetV2 CPU inference).

---

## Documentation for Viva

Read [docs/VIVA_QA.md](docs/VIVA_QA.md) for 25 beginner-friendly viva questions and honest answers covering ML, MobileNetV2, transfer learning, PlantVillage, preprocessing, softmax, domain shift, TF-IDF NLP, FastAPI, React/TypeScript, CORS, security, testing, and future scope.

---

## License & Disclaimer

Built for university educational purposes. Disease care guidance is general agricultural information — always confirm critical treatments with local agricultural extension services.
