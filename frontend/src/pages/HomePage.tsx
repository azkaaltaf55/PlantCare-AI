import { Link } from 'react-router-dom';
import {
  ArrowRight,
  BookOpen,
  Camera,
  Cpu,
  MessageSquareText,
  ShieldCheck,
} from 'lucide-react';
import type { HealthResponse } from '../types';

interface HomePageProps {
  health: HealthResponse | null;
}

const SUPPORTED_CROPS = [
  'Apple',
  'Bell Pepper',
  'Blueberry',
  'Cherry',
  'Corn (Maize)',
  'Grape',
  'Orange (Citrus)',
  'Peach',
  'Potato',
  'Raspberry',
  'Soybean',
  'Squash',
  'Strawberry',
  'Tomato',
];

export function HomePage({ health }: HomePageProps) {
  return (
    <div className="stack">
      <section className="hero">
        <img
          src="/hero-leaf.jpg"
          alt="Fresh emerald green crop leaves with morning dew"
          className="hero-bg"
        />
        <div className="hero-scrim" />
        <div className="hero-content">
          <h1>Identify plant leaf diseases early.</h1>
          <p>
            Upload a leaf photo for real <strong>MobileNetV2</strong> image classification or
            describe visible symptoms in plain English for local <strong>NLP</strong> similarity
            matching across 38 PlantVillage classes.
          </p>
          <div className="hero-actions">
            <Link id="home-cta-detect" to="/detect" className="btn btn-primary">
              <Camera size={18} />
              Scan Leaf Photo
            </Link>
            <Link id="home-cta-symptoms" to="/symptoms" className="btn btn-secondary">
              <MessageSquareText size={18} />
              Describe Symptoms
            </Link>
          </div>
        </div>
      </section>

      <section className="stats-strip" aria-label="Dataset and model overview">
        <div className="stat-card">
          <div className="stat-value">{health?.database.total_classes ?? 38}</div>
          <div className="stat-label">PlantVillage classes</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">{health?.database.total_crops ?? 14}</div>
          <div className="stat-label">Supported crops</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">MobileNetV2</div>
          <div className="stat-label">CNN image classifier</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">TF-IDF</div>
          <div className="stat-label">Local NLP symptom engine</div>
        </div>
      </section>

      <section className="grid-2">
        <article className="card stack-sm">
          <div className="meta-row">
            <span className="badge badge-ml">
              <Cpu size={13} /> Machine Learning (Vision)
            </span>
          </div>
          <h3>Image Disease Detection</h3>
          <p className="subtitle">
            Photos are EXIF-corrected, resized to 224×224, normalized, and passed through a real
            PyTorch MobileNetV2 network returning genuine softmax top-5 probabilities.
          </p>
          <Link to="/detect" className="btn btn-secondary">
            Open Image Scanner <ArrowRight size={16} />
          </Link>
        </article>

        <article className="card stack-sm">
          <div className="meta-row">
            <span className="badge badge-nlp">
              <MessageSquareText size={13} /> Natural Language Processing
            </span>
          </div>
          <h3>Text Symptom Analysis</h3>
          <p className="subtitle">
            No clear photo? Type what you see (spot color, rings, powder, curling, pests). TF-IDF
            + cosine similarity ranks possible matches clearly separated from ML predictions.
          </p>
          <Link to="/symptoms" className="btn btn-secondary">
            Open Symptom Checker <ArrowRight size={16} />
          </Link>
        </article>
      </section>

      <section className="card stack-sm">
        <div className="meta-row">
          <h2>Supported Crops</h2>
          <Link to="/library" className="btn btn-ghost">
            <BookOpen size={16} />
            Browse Disease Library
          </Link>
        </div>
        <div className="chip-row">
          {SUPPORTED_CROPS.map((crop) => (
            <Link
              key={crop}
              to={`/library?crop=${encodeURIComponent(crop)}`}
              className="chip"
            >
              {crop}
            </Link>
          ))}
        </div>
      </section>

      <section className="alert alert-success">
        <ShieldCheck size={19} />
        <div>
          <strong>Honest Screening Notice:</strong> PlantCare AI never generates fake or random
          predictions. Low-confidence images trigger an uncertainty warning, and NLP results are
          explicitly labeled as text-based possible matches rather than image diagnoses.
        </div>
      </section>
    </div>
  );
}
