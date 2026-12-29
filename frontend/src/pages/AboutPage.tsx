import { Cpu, Database, MessageSquareText, Server, ShieldAlert } from 'lucide-react';
import type { HealthResponse } from '../types';

interface AboutPageProps {
  health: HealthResponse | null;
}

export function AboutPage({ health }: AboutPageProps) {
  return (
    <div className="stack">
      <div className="section-header">
        <h1>About PlantCare AI</h1>
        <p className="subtitle">
          A university project combining real Computer Vision (MobileNetV2) and transparent Natural
          Language Processing (TF-IDF + Cosine Similarity) in a mobile-friendly agricultural app.
        </p>
      </div>

      <section className="card stack-sm">
        <h2>System Workflow</h2>
        <div className="flow-grid">
          <div className="flow-step">
            <span className="flow-step-num">1. Input</span>
            <h4>React + TypeScript</h4>
            <p className="subtitle" style={{ fontSize: '0.85rem' }}>
              Android camera/gallery leaf upload or plain-English symptom description.
            </p>
          </div>
          <div className="flow-step">
            <span className="flow-step-num">2. API</span>
            <h4>FastAPI Backend</h4>
            <p className="subtitle" style={{ fontSize: '0.85rem' }}>
              Validates input, routes image vs text requests, and protects secrets via env vars.
            </p>
          </div>
          <div className="flow-step">
            <span className="flow-step-num">3. AI Engines</span>
            <h4>MobileNetV2 / TF-IDF</h4>
            <p className="subtitle" style={{ fontSize: '0.85rem' }}>
              PyTorch CNN outputs softmax probabilities; scikit-learn TF-IDF ranks symptom text.
            </p>
          </div>
          <div className="flow-step">
            <span className="flow-step-num">4. Guidance</span>
            <h4>Disease Database</h4>
            <p className="subtitle" style={{ fontSize: '0.85rem' }}>
              Joins class predictions with pathogen info, organic/conventional care, and prevention.
            </p>
          </div>
        </div>
      </section>

      <section className="grid-2">
        <article className="card stack-sm">
          <h3>
            <Cpu size={18} style={{ verticalAlign: '-3px', marginRight: 6, color: 'var(--green-800)' }} />
            Machine Learning Details
          </h3>
          <ul className="clean-list">
            <li>
              <strong>Architecture:</strong> MobileNetV2 (lightweight CNN using depthwise separable
              convolutions, ideal for CPU and mobile apps).
            </li>
            <li>
              <strong>Dataset:</strong> PlantVillage (38 classes across 14 crops).
            </li>
            <li>
              <strong>Default Pretrained Weights:</strong>{' '}
              <code>linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification</code> (~78.6%
              validation accuracy reported on its model card after 8 epochs).
            </li>
            <li>
              <strong>Reproducible Training:</strong> Full PyTorch transfer-learning script included
              in <code>ml/train.py</code> (supports Google Colab GPU).
            </li>
            <li>
              <strong>Live Status:</strong>{' '}
              {health?.ml_model.loaded ? 'Model loaded in memory' : 'Loads on first image scan'} (
              {health?.ml_model.device ?? 'cpu'})
            </li>
          </ul>
        </article>

        <article className="card stack-sm">
          <h3>
            <MessageSquareText size={18} style={{ verticalAlign: '-3px', marginRight: 6, color: '#1d4ed8' }} />
            NLP Symptom Engine Details
          </h3>
          <ul className="clean-list">
            <li>
              <strong>Method:</strong> Local statistical NLP using <code>scikit-learn</code> TF-IDF
              (unigrams + bigrams) with sublinear TF scaling and Cosine Similarity.
            </li>
            <li>
              <strong>Extras:</strong> Agricultural synonym expansion (e.g. yellowing → chlorosis),
              auto crop detection, and transparent matched-term highlighting.
            </li>
            <li>
              <strong>Google Gemini API:</strong> Runs securely via the backend environment
              variable <code>GEMINI_API_KEY</code> (default model <code>gemini-3.5-flash-lite</code>) to
              return structured symptom summaries, possible diseases, care guidance, and follow-up
              questions. Clearly labeled when active and falls back safely to local TF-IDF on error.
            </li>
            <li>
              <strong>Status:</strong>{' '}
              {health?.nlp_engine.gemini_configured
                ? `Gemini API configured (${health.nlp_engine.gemini_model})`
                : 'Local TF-IDF only (GEMINI_API_KEY not set)'}
            </li>
            <li>
              <strong>No False Claims:</strong> Does not claim to be a custom-trained LLM.
            </li>
          </ul>
        </article>
      </section>

      <section className="grid-2">
        <article className="card stack-sm">
          <h3>
            <Database size={18} style={{ verticalAlign: '-3px', marginRight: 6, color: 'var(--green-800)' }} />
            Disease Database
          </h3>
          <p className="subtitle" style={{ fontSize: '0.9rem' }}>
            Structured JSON knowledge base (<code>data/diseases.json</code>) aligned 1:1 with all
            38 exact MobileNetV2 class labels — covering pathogen names, visual symptoms, causes,
            organic care, conventional options, and prevention.
          </p>
        </article>

        <article className="card stack-sm">
          <h3>
            <Server size={18} style={{ verticalAlign: '-3px', marginRight: 6, color: 'var(--green-800)' }} />
            Backend &amp; Security
          </h3>
          <p className="subtitle" style={{ fontSize: '0.9rem' }}>
            Python FastAPI with Pydantic validation, safe image decoding (EXIF fix + size/MIME
            checks), configurable CORS, and zero hardcoded secrets. Interactive API docs are
            available at <code>/docs</code> when running locally.
          </p>
        </article>
      </section>

      <section className="alert alert-warn">
        <ShieldAlert size={20} />
        <div>
          <strong>Known Limitations:</strong> The PlantVillage dataset consists mostly of single
          leaves photographed in controlled lab conditions. Outdoor farm photos with shadows,
          multiple leaves, or crops outside the 14 supported plants may cause domain shift and
          incorrect predictions. Always verify serious crop diseases with a local agricultural
          extension specialist.
        </div>
      </section>
    </div>
  );
}
