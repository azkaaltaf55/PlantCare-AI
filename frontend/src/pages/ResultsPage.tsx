import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Cpu,
  History,
  MessageSquareText,
  Trash2,
} from 'lucide-react';
import type { DiseaseRecord, StoredResult } from '../types';

interface ResultsPageProps {
  current: StoredResult | null;
  history: StoredResult[];
  onSelect: (entry: StoredResult) => void;
  onClearHistory: () => void;
}

function CarePlanCard({ disease }: { disease: DiseaseRecord }) {
  return (
    <section className="card stack-sm">
      <div className="meta-row">
        <h3>Recommended Care Plan</h3>
        <span className="badge" style={{ background: 'var(--surface-muted)' }}>
          Severity: {disease.severity}
        </span>
      </div>
      <p style={{ fontSize: '0.88rem', color: 'var(--text-muted)' }}>
        <strong>Pathogen:</strong> <em>{disease.pathogen}</em> • <strong>Category:</strong>{' '}
        {disease.category}
      </p>
      <p className="subtitle" style={{ fontSize: '0.92rem' }}>
        {disease.summary}
      </p>
      <hr className="divider" />

      <div className="grid-2">
        <div>
          <h4 style={{ marginBottom: 6 }}>Organic &amp; Cultural Care</h4>
          <ul className="clean-list">
            {disease.organic_treatment.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
        <div>
          <h4 style={{ marginBottom: 6 }}>Prevention</h4>
          <ul className="clean-list">
            {disease.prevention.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>

      <div>
        <h4 style={{ marginBottom: 6 }}>Conventional Options</h4>
        <ul className="clean-list">
          {disease.conventional_treatment.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>

      <div className="alert alert-success">
        <CheckCircle2 size={18} />
        <div>{disease.recovery_note}</div>
      </div>
    </section>
  );
}

export function ResultsPage({
  current,
  history,
  onSelect,
  onClearHistory,
}: ResultsPageProps) {
  return (
    <div className="stack">
      <div className="section-header">
        <h1>Results</h1>
        <p className="subtitle">
          ML image classifications and NLP symptom-based matches are displayed separately with
          genuine model scores and uncertainty notes.
        </p>
      </div>

      {!current ? (
        <section className="card stack-sm" style={{ textAlign: 'center', padding: '36px 20px' }}>
          <h3>No active analysis yet</h3>
          <p className="subtitle">
            Run an image scan or describe symptoms to view detailed results here.
          </p>
          <div className="hero-actions" style={{ justifyContent: 'center' }}>
            <Link to="/detect" className="btn btn-primary">
              <Camera size={17} /> Scan Leaf Photo
            </Link>
            <Link to="/symptoms" className="btn btn-secondary">
              <MessageSquareText size={17} /> Analyze Symptoms
            </Link>
          </div>
        </section>
      ) : current.kind === 'image' ? (
        <div className="stack">
          {/* ML Image Classification View */}
          <section className="card stack">
            <div className="meta-row">
              <span className="badge badge-ml">
                <Cpu size={13} /> ML Image Classification (MobileNetV2)
              </span>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                {current.data.inference_time_ms.toFixed(1)} ms • {current.data.model_info.device.toUpperCase()}
              </span>
            </div>

            <div className="grid-2" style={{ alignItems: 'start' }}>
              {current.previewUrl && (
                <div className="preview-box" style={{ maxHeight: 260 }}>
                  <img src={current.previewUrl} alt="Analyzed leaf" style={{ maxHeight: 260 }} />
                </div>
              )}
              <div className="stack-sm">
                <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                  TOP PREDICTION
                </p>
                <h2>{current.data.top_prediction.display_name}</h2>
                <div className="meta-row">
                  <span style={{ fontSize: '1.3rem', fontWeight: 800, color: 'var(--green-800)' }}>
                    {current.data.top_prediction.confidence_percent.toFixed(2)}% confidence
                  </span>
                  <span className="badge" style={{ background: 'var(--surface-muted)' }}>
                    {current.data.confidence_level.toUpperCase()}
                  </span>
                </div>
                <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Crop: <strong>{current.data.top_prediction.crop ?? 'Unknown'}</strong> • Raw class:{' '}
                  <code>{current.data.top_prediction.label}</code>
                </p>
              </div>
            </div>

            {current.data.uncertainty_warning && (
              <div className="alert alert-warn">
                <AlertTriangle size={18} />
                <div>
                  <strong>Confidence Warning:</strong> {current.data.uncertainty_warning}
                </div>
              </div>
            )}

            <hr className="divider" />

            <div className="stack-sm">
              <h3>Top-5 Softmax Probabilities</h3>
              {current.data.top_k_predictions.map((pred) => (
                <div className="bar-row" key={pred.label}>
                  <div className="bar-meta">
                    <span>
                      <strong>#{pred.rank}</strong> {pred.display_name}
                    </span>
                    <span style={{ fontWeight: 700 }}>
                      {pred.confidence_percent.toFixed(2)}%
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className={`bar-fill${current.data.confidence_level === 'low' && pred.rank === 1 ? ' warn' : ''}`}
                      style={{ width: `${Math.max(2, pred.confidence_percent)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Model: <code>{current.data.model_info.model_name}</code> • {current.data.disclaimer}
            </p>
          </section>

          {current.data.disease_details && (
            <CarePlanCard disease={current.data.disease_details} />
          )}
        </div>
      ) : (
        <div className="stack">
          {/* NLP Text-Based Possible Matches View */}
          <section className="card stack">
            <div className="meta-row">
              <span className="badge badge-nlp">
                <MessageSquareText size={13} /> NLP Text-Based Possible Matches
              </span>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                {current.data.external_ai_used ? 'Local NLP + External AI API' : 'Local Offline NLP'}
              </span>
            </div>

            <div className="alert alert-nlp">
              <div>{current.data.notice}</div>
            </div>

            <div>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                YOUR DESCRIPTION
              </p>
              <p style={{ marginTop: 4, fontStyle: 'italic' }}>&ldquo;{current.data.query}&rdquo;</p>
              <div className="chip-row" style={{ marginTop: 10 }}>
                {current.data.detected_crop && (
                  <span className="badge badge-healthy">Crop: {current.data.detected_crop}</span>
                )}
                {current.data.extracted_keywords.map((kw) => (
                  <span key={kw} className="badge" style={{ background: 'var(--surface-muted)' }}>
                    {kw}
                  </span>
                ))}
              </div>
            </div>

            {current.data.external_ai_error && (
              <div className="alert alert-warn" role="alert">
                <AlertTriangle size={18} />
                <div>
                  <strong>Gemini AI unavailable:</strong> {current.data.external_ai_error}
                </div>
              </div>
            )}

            {current.data.gemini_analysis ? (
              <section
                className="card card-tight stack-sm"
                style={{ background: '#f8fafc', borderColor: '#bfdbfe' }}
              >
                <div className="meta-row">
                  <h3 style={{ color: '#1e3a8a' }}>
                    {current.data.external_ai_provider ?? 'Google Gemini'} Analysis
                  </h3>
                  <span className="badge badge-nlp">External AI API</span>
                </div>
                <p className="subtitle" style={{ fontSize: '0.92rem' }}>
                  {current.data.gemini_analysis.symptom_summary}
                </p>

                {current.data.gemini_analysis.possible_diseases.length > 0 && (
                  <div className="stack-sm">
                    <h4>Possible Conditions Suggested by Gemini</h4>
                    {current.data.gemini_analysis.possible_diseases.map((d) => (
                      <div
                        key={d.name}
                        className="card card-tight"
                        style={{ padding: 12, background: '#fff' }}
                      >
                        <div className="meta-row">
                          <strong>{d.name}</strong>
                          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                            <span className="badge badge-nlp">{d.likelihood} likelihood</span>
                            {d.in_plantvillage_library && (
                              <span className="badge badge-ml">In PlantVillage</span>
                            )}
                          </div>
                        </div>
                        <p className="subtitle" style={{ fontSize: '0.86rem', marginTop: 4 }}>
                          {d.reasoning}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {current.data.gemini_analysis.plant_care_guidance.length > 0 && (
                  <div>
                    <h4 style={{ marginBottom: 6 }}>Plant Care Guidance</h4>
                    <ul className="clean-list">
                      {current.data.gemini_analysis.plant_care_guidance.map((tip) => (
                        <li key={tip}>{tip}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {current.data.gemini_analysis.questions_to_narrow_down.length > 0 && (
                  <div>
                    <h4 style={{ marginBottom: 6 }}>Questions to Check Next</h4>
                    <ul className="clean-list">
                      {current.data.gemini_analysis.questions_to_narrow_down.map((q) => (
                        <li key={q}>{q}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="alert alert-warn">
                  <AlertTriangle size={16} />
                  <div style={{ fontSize: '0.86rem' }}>
                    <strong>When to seek expert help:</strong>{' '}
                    {current.data.gemini_analysis.when_to_seek_expert}
                  </div>
                </div>
              </section>
            ) : (
              current.data.external_ai_summary && (
                <div className="alert alert-success">
                  <div>
                    <strong>External AI Explanation ({current.data.external_ai_provider}):</strong>{' '}
                    {current.data.external_ai_summary}
                  </div>
                </div>
              )
            )}

            {current.data.no_strong_match_warning && (
              <div className="alert alert-warn">
                <AlertTriangle size={18} />
                <div>{current.data.no_strong_match_warning}</div>
              </div>
            )}

            <hr className="divider" />

            <div className="stack-sm">
              <h3>Local PlantVillage Database Matches (TF-IDF)</h3>
              {current.data.matches.map((m) => (
                <article key={m.disease.id} className="card card-tight stack-sm">
                  <div className="bar-meta">
                    <span style={{ fontWeight: 700, fontSize: '1rem' }}>
                      #{m.rank} {m.disease.display_name}
                    </span>
                    <span style={{ fontWeight: 700, color: '#1d4ed8' }}>
                      {m.similarity_percent.toFixed(1)}% match score
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill nlp"
                      style={{ width: `${Math.max(4, m.similarity_percent)}%` }}
                    />
                  </div>
                  <p className="subtitle" style={{ fontSize: '0.88rem' }}>
                    {m.explanation}
                  </p>
                  {m.matched_terms.length > 0 && (
                    <div className="chip-row">
                      {m.matched_terms.map((t) => (
                        <span
                          key={t}
                          className="badge"
                          style={{ background: 'var(--nlp-bg)', color: 'var(--nlp-text)' }}
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              ))}
            </div>

            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Method: {current.data.method}
            </p>
          </section>

          {current.data.matches[0] && (
            <CarePlanCard disease={current.data.matches[0].disease} />
          )}
        </div>
      )}

      {history.length > 0 && (
        <section className="card stack-sm">
          <div className="meta-row">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <History size={18} /> Recent Session History
            </h3>
            <button type="button" className="btn btn-ghost" onClick={onClearHistory}>
              <Trash2 size={15} /> Clear
            </button>
          </div>
          <div className="stack-sm">
            {history.map((entry) => {
              const title =
                entry.kind === 'image'
                  ? entry.data.top_prediction.display_name
                  : entry.data.matches[0]?.disease.display_name ?? 'Symptom Query';
              const score =
                entry.kind === 'image'
                  ? `${entry.data.top_prediction.confidence_percent.toFixed(1)}% conf`
                  : `${entry.data.matches[0]?.similarity_percent.toFixed(1) ?? 0}% match`;
              return (
                <button
                  key={entry.id}
                  type="button"
                  className="card card-tight"
                  style={{
                    textAlign: 'left',
                    cursor: 'pointer',
                    borderColor: current?.id === entry.id ? 'var(--green-700)' : 'var(--border)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 10,
                    background: current?.id === entry.id ? 'var(--green-50)' : 'var(--surface)',
                  }}
                  onClick={() => onSelect(entry)}
                >
                  <div>
                    <span
                      className={`badge ${entry.kind === 'image' ? 'badge-ml' : 'badge-nlp'}`}
                      style={{ marginRight: 8 }}
                    >
                      {entry.kind === 'image' ? 'ML' : 'NLP'}
                    </span>
                    <strong>{title}</strong>
                  </div>
                  <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                    {score}
                  </span>
                </button>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
