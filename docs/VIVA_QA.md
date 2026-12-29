# PlantCare AI — Beginner-Friendly Viva Questions & Answers

> **Tip for your Viva:** Examiners appreciate *honesty and clarity* far more than memorized buzzwords. Never claim you trained something you didn't, and always be ready to explain *why* each technology was chosen.

---

## 1. Project Overview

**Q1. What is PlantCare AI and what problem does it solve?**  
PlantCare AI is a web-based agricultural assistant that helps users screen plant leaf diseases early using two separate methods:
1. **Image Disease Detection (Machine Learning):** Users upload or capture a leaf photo, and a **MobileNetV2** neural network predicts the most likely PlantVillage class with genuine confidence scores.
2. **Symptom Analysis (NLP):** Users type leaf symptoms in plain English, and a **TF-IDF + Cosine Similarity** engine finds matching disease descriptions from a 38-class agricultural database.

It aims to make preliminary disease identification and safe care guidance accessible on mobile phones, especially for students and small growers.

**Q2. Why did you combine ML and NLP instead of using only one?**  
Sometimes a user has a clear leaf photo — then computer vision (MobileNetV2) works best. Other times a photo is blurry, taken at night, or the user only notices symptoms like "yellow curling leaves with whiteflies" — then NLP text matching provides helpful candidate matches. Importantly, our app **clearly separates** ML image predictions from NLP text-based matches so users never confuse them.

**Q3. Is PlantCare AI a replacement for an agricultural expert?**  
No. It is an educational screening tool built on the PlantVillage dataset. Real-world field images can differ from lab photos, and nutrient deficiencies or unseen crops can confuse the model. Always verify critical crop decisions with a local agricultural extension officer.

---

## 2. Machine Learning & Dataset

**Q4. Which dataset is used?**  
The **PlantVillage** dataset, a widely used public agricultural dataset containing 38 classes across 14 crops (Apple, Blueberry, Cherry, Corn/Maize, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato), covering both diseased and healthy leaves.

**Q5. Which ML model did you use and why MobileNetV2?**  
We used **MobileNetV2** (`MobileNetV2ForImageClassification`), a lightweight Convolutional Neural Network (CNN) designed for mobile and CPU devices. It uses **depthwise separable convolutions** and inverted residual blocks to reduce parameters and computation dramatically while remaining accurate. This makes it ideal for a university project, fast CPU inference, and mobile-friendly deployment.

**Q6. What is Transfer Learning?**  
Transfer learning takes a neural network already trained on a huge dataset (like ImageNet, where it learns edges, shapes, and textures) and fine-tunes it on a smaller domain-specific dataset (like PlantVillage plant leaves). It saves huge amounts of time, computing power, and data compared to training from scratch.

**Q7. Did you train the MobileNetV2 model yourself in this repository?**  
By default, the web app loads a publicly available **pretrained PlantVillage MobileNetV2 model** (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`, ~78.6% validation accuracy reported on its model card after 8 epochs). We **also** provide a complete PyTorch transfer-learning script (`ml/train.py`) so anyone with the PlantVillage dataset (for example, in free Google Colab GPU) can fine-tune their own `model.pt` checkpoint and switch the backend to it using `PLANTCARE_MODEL_PATH`.

**Q8. What image preprocessing steps happen before inference?**  
1. Decode image safely and fix **EXIF orientation** (important because Android camera photos are often stored rotated!).
2. Convert to **RGB** color mode (3 channels; handles PNG transparency or grayscale inputs).
3. Resize the shortest edge to **256 px** and **center-crop to 224 × 224 px**.
4. Rescale pixel values from `[0, 255]` to `[0, 1]`.
5. Normalize each RGB channel using the model's expected mean (`[0.5, 0.5, 0.5]`) and std (`[0.5, 0.5, 0.5]`).
   *(When using a torchvision checkpoint from `ml/train.py`, ImageNet mean/std `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` are used automatically.)*

**Q9. What is Softmax and how is confidence calculated?**  
The neural network outputs 38 raw numbers called **logits** (one per disease class). The **Softmax** function converts those logits into probabilities that are all between `0` and `1` and sum to `1` (100%). The highest probability is reported as the confidence percentage for the top prediction, and we show the **top-5** classes honestly.

**Q10. What does a low-confidence warning mean?**  
If the top prediction probability is below a threshold (`PLANTCARE_LOW_CONFIDENCE_THRESHOLD`, default `0.55` / 55%), the backend flags `confidence_level: "low"` and displays an uncertainty warning. This commonly happens if the photo is blurry, shows multiple plants, isn't a leaf, or is a crop outside the 38 PlantVillage classes.

**Q11. Why does the model sometimes struggle on real outdoor photos? (Domain Shift)**  
PlantVillage images were mostly captured in controlled lab conditions with plain backgrounds and single leaves. Real farm photos have shadows, soil, hands, mixed leaves, and variable lighting. This difference between training and test environments is called **domain shift**. Data augmentation (rotation, flipping, color jitter) in `ml/train.py` helps reduce it.

**Q12. What evaluation metrics are tracked in `ml/train.py`?**  
- **Cross-Entropy Loss:** Measures how far predicted probabilities are from the true class.
- **Accuracy:** Percentage of correctly predicted validation images.
- **Macro F1-Score:** Harmonic mean of precision and recall averaged equally across all classes (helpful if some classes have fewer images).
- **Confusion Matrix:** Shows exactly which diseases get confused with one another (e.g., Potato Early Blight vs. Tomato Early Blight).

---

## 3. Natural Language Processing (NLP)

**Q13. How does the NLP Symptom Analysis work?**  
It uses **local statistical NLP** built with `scikit-learn`:
1. Text cleaning, lowercasing, tokenization, and lightweight **agricultural synonym expansion** (e.g., "yellowing" → "chlorosis", "bullseye" → "concentric target rings").
2. **TF-IDF Vectorization** (`ngram_range=(1, 2)`, sublinear TF scaling) converts both the user's text and all 38 disease symptom documents into weighted numeric vectors.
3. **Cosine Similarity** measures the angle between the user vector and each disease vector to rank the closest matches.
4. Optional crop-alignment boosting and **matched-term extraction** explain *why* each disease was suggested.

**Q14. Did you train a deep learning NLP model or use an external AI API?**  
We did NOT train a custom neural NLP model. Instead, we use a **transparent hybrid approach**:
1. Our local, offline **TF-IDF + Cosine Similarity** engine always runs first on the FastAPI server against our 38-class database.
2. When `GEMINI_API_KEY` is configured as a backend environment variable, FastAPI calls the **Google Gemini API** (`gemini-3.5-flash-lite`) via the `x-goog-api-key` HTTP header (never in the frontend or URL) to return structured JSON with a symptom summary, possible diseases, care guidance, and follow-up questions.
The UI explicitly labels Gemini output as an external AI API response and gracefully falls back to local TF-IDF if the key is missing or the API fails.

**Q15. What is TF-IDF in simple terms?**  
**Term Frequency–Inverse Document Frequency** gives higher importance to distinctive words that appear frequently in *one* disease description (like "webbing" for Spider Mites or "bullseye" for Early Blight) and lower importance to generic words that appear everywhere (like "spots" or "leaves").

**Q16. Why use Cosine Similarity instead of simple keyword counting?**  
Simple counting favors long descriptions over short ones and ignores word importance. Cosine similarity measures the *direction* (pattern of weighted terms) regardless of sentence length, producing a clean score between `0` and `1`.

**Q17. What are the limitations of TF-IDF NLP?**  
TF-IDF does not truly "understand" negation (like "no white powder") or deep grammar/context the way large transformers do. That is why we show matched terms transparently, label results as "Text-Based Possible Matches", and offer an optional LLM explanation hook.

---

## 4. Backend, Frontend & Architecture

**Q18. Why did you choose FastAPI for the backend?**  
FastAPI is a modern, fast Python web framework that integrates natively with ML/NLP Python libraries (PyTorch, Transformers, scikit-learn), automatically validates requests/responses with **Pydantic**, supports multipart image uploads cleanly, and auto-generates interactive Swagger docs at `/docs`.

**Q19. What are the main API endpoints?**  
- `GET /api/health` — Returns backend, ML model, NLP engine, and database status.
- `GET /api/diseases` — Lists, searches, and filters all 38 diseases.
- `GET /api/diseases/{id}` — Fetches details and care recommendations for one disease.
- `POST /api/predict/image` — Accepts a leaf photo (`multipart/form-data`) and returns real MobileNetV2 predictions + care plan.
- `POST /api/analyze/symptoms` — Accepts symptom text (JSON) and returns ranked NLP matches + explanations.

**Q20. How are API keys and secrets protected?**  
Through **environment variables** loaded in `backend/config.py` (with `.env.example` committed as a template and `.env` ignored in `.gitignore`). Keys are never hardcoded, never stored in the React frontend, and never returned in API responses.

**Q21. Why React + TypeScript + Vite for the frontend?**  
- **React** builds clean reusable pages and components (Home, Detect, Symptoms, Library, Results, About).
- **TypeScript** catches bugs early with strict types matching the FastAPI Pydantic schemas.
- **Vite** provides super fast development and produces an optimized production bundle (`frontend/dist/`).
- **Responsive CSS** ensures touch-friendly controls, camera/gallery upload (`capture="environment"`), and smooth layout on Android phone screens.

**Q22. What is CORS and why did you configure it?**  
**Cross-Origin Resource Sharing** is a browser security rule. During local development, React runs on port `5173` while FastAPI runs on port `8000` (different origins). `CORSMiddleware` explicitly allows trusted frontend origins configured via `PLANTCARE_ALLOWED_ORIGINS`.

**Q23. How do you handle invalid or bad user inputs?**  
- Empty, non-image, corrupted, or oversized (>10 MB) uploads return clean HTTP `400`/`413` errors with beginner-friendly messages.
- Too-short symptom descriptions return HTTP `422` validation errors.
- If the backend is offline or the ML model fails to load, the React UI shows a clear error banner instead of crashing or showing fake data.

**Q24. How did you test the project?**  
We wrote automated tests using `pytest` and FastAPI `TestClient` (`backend/tests/test_api.py`) covering:
- All 38 database records and 1:1 label alignment with the MobileNetV2 model config.
- `/api/health`, `/api/diseases`, and 404 error handling.
- NLP symptom matching accuracy on representative queries (e.g., Early Blight, Powdery Mildew) and input validation.
- Image validation (rejects `.txt` and corrupt bytes).
- Real MobileNetV2 forward-pass inference verifying genuine sorted probabilities summing to ≤ 1.0.
- Frontend TypeScript type-checking and Vite production build (`npm run build`).

---

## 5. Future Improvements

**Q25. How could PlantCare AI be improved in the future?**  
1. Fine-tune on **real-world field photos** (e.g., PlantDoc) to reduce domain shift.
2. Add an **"Unknown / Not a Plant Leaf"** classifier or out-of-distribution detector before disease prediction.
3. Convert MobileNetV2 to **ONNX / TensorFlow Lite** for offline inference directly on Android devices.
4. Add **Grad-CAM heatmaps** to visually highlight which parts of the leaf triggered the CNN's prediction.
5. Support **Urdu / regional languages** for farmers in Pakistan alongside English.
6. Replace local TF-IDF with a **semantic embedding model** (e.g., sentence-transformers) to understand negation and synonyms even better.
