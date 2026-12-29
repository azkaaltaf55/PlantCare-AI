import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  Info,
  MessageSquareText,
  Sparkles,
} from 'lucide-react';
import { analyzeSymptoms } from '../api';
import type { StoredResult } from '../types';

interface SymptomsPageProps {
  onNewResult: (entry: StoredResult) => void;
}

const CROP_OPTIONS = [
  'All',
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

const EXAMPLE_QUERIES = [
  {
    label: 'Tomato bullseye spots',
    crop: 'Tomato',
    text: 'Lower tomato leaves have dark brown spots with concentric bullseye rings and yellow halos around them.',
  },
  {
    label: 'White powder on squash',
    crop: 'Squash',
    text: 'My squash leaves are covered with white powdery dust and older leaves are curling and drying out.',
  },
  {
    label: 'Curling yellow tomato',
    crop: 'Tomato',
    text: 'Young tomato leaves are curling upward, turning yellow along edges, and the plant looks stunted with whiteflies.',
  },
  {
    label: 'Orange rust on corn',
    crop: 'Corn (Maize)',
    text: 'Maize leaves have raised cinnamon-brown rust pustules on both sides that rub off orange dust.',
  },
];

export function SymptomsPage({ onNewResult }: SymptomsPageProps) {
  const navigate = useNavigate();
  const [symptoms, setSymptoms] = useState('');
  const [crop, setCrop] = useState('All');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleExample = (ex: (typeof EXAMPLE_QUERIES)[number]) => {
    setSymptoms(ex.text);
    setCrop(ex.crop);
    setError(null);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const cleaned = symptoms.trim();
    if (cleaned.length < 4) {
      setError('Please enter at least a few words describing the plant symptoms.');
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const response = await analyzeSymptoms({
        symptoms: cleaned,
        crop: crop === 'All' ? undefined : crop,
        top_k: 5,
      });
      const entry: StoredResult = {
        id: `nlp-${Date.now()}`,
        createdAt: new Date().toISOString(),
        kind: 'symptom',
        data: response,
      };
      onNewResult(entry);
      navigate('/results');
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not reach the NLP backend. Ensure FastAPI is running.'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="stack">
      <div className="section-header">
        <span className="badge badge-nlp" style={{ marginBottom: 8 }}>
          Local NLP • TF-IDF + Cosine Similarity
        </span>
        <h1>Symptom Analysis</h1>
        <p className="subtitle">
          Describe what you notice on the leaves, stems, or fruit. Our NLP engine matches your
          words against the 38-class PlantVillage symptom corpus.
        </p>
      </div>

      <div className="alert alert-nlp">
        <Info size={18} />
        <div>
          <strong>Separate from ML Image Detection:</strong> Results from this page are{' '}
          <strong>text-based possible matches</strong> ranked by statistical similarity — not an
          image classification diagnosis. No external API key is needed.
        </div>
      </div>

      <form className="card stack" onSubmit={handleSubmit}>
        <div className="field">
          <label htmlFor="symptom-crop-select">Crop Type (optional)</label>
          <select
            id="symptom-crop-select"
            className="select"
            value={crop}
            onChange={(e) => setCrop(e.target.value)}
          >
            {CROP_OPTIONS.map((c) => (
              <option key={c} value={c}>
                {c === 'All' ? 'Auto-detect / Any supported crop' : c}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="symptom-textarea">Describe the symptoms</label>
          <textarea
            id="symptom-textarea"
            className="textarea"
            value={symptoms}
            onChange={(e) => setSymptoms(e.target.value)}
            placeholder="Example: Lower leaves have dark brown circular spots with yellow halos, and some leaves are drying out..."
            maxLength={1500}
          />
          <div className="meta-row" style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
            <span>Tip: mention color, spot shape, leaf undersides, weather, or insects.</span>
            <span>{symptoms.length}/1500</span>
          </div>
        </div>

        <div className="field">
          <label>Quick example descriptions</label>
          <div className="chip-row">
            {EXAMPLE_QUERIES.map((ex) => (
              <button
                key={ex.label}
                type="button"
                className="chip"
                onClick={() => handleExample(ex)}
              >
                {ex.label}
              </button>
            ))}
          </div>
        </div>

        {error && (
          <div className="alert alert-error" role="alert">
            <AlertCircle size={18} />
            <div>{error}</div>
          </div>
        )}

        <button
          id="btn-analyze-symptoms"
          type="submit"
          className="btn btn-nlp btn-block"
          disabled={loading || symptoms.trim().length < 4}
        >
          {loading ? (
            <>
              <span className="spinner" />
              Analyzing symptom text...
            </>
          ) : (
            <>
              <MessageSquareText size={18} />
              Find Possible Matches (NLP)
              <ArrowRight size={16} />
            </>
          )}
        </button>
      </form>

      <section className="card card-tight stack-sm">
        <h3>
          <Sparkles size={16} style={{ verticalAlign: '-2px', marginRight: 6 }} />
          How the NLP Engine Works
        </h3>
        <ul className="clean-list">
          <li>Normalizes text and expands everyday terms (e.g., &ldquo;yellowing&rdquo; → chlorosis).</li>
          <li>Computes unigram &amp; bigram <strong>TF-IDF vectors</strong> with <code>scikit-learn</code>.</li>
          <li>Ranks diseases using <strong>cosine similarity</strong> and highlights matched terms.</li>
          <li>
            Optional external AI summaries are disabled by default and only run when{' '}
            <code>PLANTCARE_LLM_API_KEY</code> is set in the backend environment.
          </li>
        </ul>
      </section>
    </div>
  );
}
