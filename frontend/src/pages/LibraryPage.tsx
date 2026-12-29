import { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { AlertCircle, BookOpen, Search, X } from 'lucide-react';
import { fetchDiseases } from '../api';
import type { DiseaseRecord } from '../types';

function categoryBadgeClass(category: string): string {
  const c = category.toLowerCase();
  if (c === 'healthy') return 'badge badge-healthy';
  if (c === 'fungal') return 'badge badge-fungal';
  if (c === 'bacterial') return 'badge badge-bacterial';
  if (c === 'viral') return 'badge badge-viral';
  if (c === 'pest') return 'badge badge-pest';
  return 'badge';
}

export function LibraryPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [diseases, setDiseases] = useState<DiseaseRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<DiseaseRecord | null>(null);

  const [query, setQuery] = useState(searchParams.get('q') ?? '');
  const [cropFilter, setCropFilter] = useState(searchParams.get('crop') ?? 'All');
  const [categoryFilter, setCategoryFilter] = useState(searchParams.get('category') ?? 'All');

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchDiseases()
      .then((list) => {
        if (!active) return;
        setDiseases(list);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load disease library.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const crops = useMemo(
    () => ['All', ...Array.from(new Set(diseases.map((d) => d.crop))).sort()],
    [diseases]
  );

  const categories = ['All', 'Fungal', 'Bacterial', 'Viral', 'Pest', 'Healthy'];

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return diseases.filter((d) => {
      if (cropFilter !== 'All' && d.crop !== cropFilter) return false;
      if (categoryFilter !== 'All' && d.category !== categoryFilter) return false;
      if (!q) return true;
      const hay = [
        d.display_name,
        d.crop,
        d.category,
        d.pathogen,
        d.summary,
        ...d.symptoms,
        ...d.symptom_keywords,
      ]
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [diseases, query, cropFilter, categoryFilter]);

  const updateCrop = (value: string) => {
    setCropFilter(value);
    const next = new URLSearchParams(searchParams);
    if (value === 'All') next.delete('crop');
    else next.set('crop', value);
    setSearchParams(next, { replace: true });
  };

  return (
    <div className="stack">
      <div className="section-header">
        <span className="badge badge-ml" style={{ marginBottom: 8 }}>
          <BookOpen size={13} /> Reference Database
        </span>
        <h1>Disease Library</h1>
        <p className="subtitle">
          Browse all 38 PlantVillage classes across 14 crops, including symptoms, pathogens,
          organic &amp; conventional treatments, and prevention tips.
        </p>
      </div>

      <section className="card stack-sm">
        <div className="grid-2">
          <div className="field">
            <label htmlFor="library-search">Search diseases or symptoms</label>
            <div style={{ position: 'relative' }}>
              <Search
                size={16}
                color="#65786c"
                style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)' }}
              />
              <input
                id="library-search"
                type="search"
                className="input"
                style={{ paddingLeft: 36 }}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g., blight, powdery, whitefly, apple..."
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="library-crop">Filter by crop</label>
            <select
              id="library-crop"
              className="select"
              value={cropFilter}
              onChange={(e) => updateCrop(e.target.value)}
            >
              {crops.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="chip-row">
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              className={`chip${categoryFilter === cat ? ' active' : ''}`}
              onClick={() => setCategoryFilter(cat)}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="subtitle" style={{ fontSize: '0.84rem' }}>
          Showing <strong>{filtered.length}</strong> of {diseases.length || 38} entries
        </div>
      </section>

      {loading && (
        <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="spinner dark" />
          <span>Loading PlantVillage disease library...</span>
        </div>
      )}

      {error && (
        <div className="alert alert-error" role="alert">
          <AlertCircle size={18} />
          <div>{error}</div>
        </div>
      )}

      {!loading && !error && filtered.length === 0 && (
        <div className="card">
          <p className="subtitle">No diseases matched your search filters. Try clearing your query.</p>
        </div>
      )}

      {!loading && !error && filtered.length > 0 && (
        <section className="grid-3">
          {filtered.map((item) => (
            <article
              key={item.id}
              className="card card-tight disease-card"
              onClick={() => setSelected(item)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') setSelected(item);
              }}
            >
              <div className="meta-row">
                <span className={categoryBadgeClass(item.category)}>{item.category}</span>
                <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  {item.crop}
                </span>
              </div>
              <h3 style={{ fontSize: '1.02rem' }}>{item.display_name}</h3>
              <p className="subtitle" style={{ fontSize: '0.85rem' }}>
                {item.summary.length > 110 ? `${item.summary.slice(0, 110)}...` : item.summary}
              </p>
              <div
                style={{
                  marginTop: 'auto',
                  fontSize: '0.8rem',
                  color: 'var(--green-800)',
                  fontWeight: 600,
                }}
              >
                Severity: {item.severity} • Tap for care plan
              </div>
            </article>
          ))}
        </section>
      )}

      {selected && (
        <div
          className="modal-backdrop"
          onClick={() => setSelected(null)}
          role="dialog"
          aria-modal="true"
          aria-labelledby="modal-disease-title"
        >
          <div className="modal-panel stack-sm" onClick={(e) => e.stopPropagation()}>
            <div className="meta-row">
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <span className={categoryBadgeClass(selected.category)}>{selected.category}</span>
                <span className="badge" style={{ background: 'var(--surface-muted)' }}>
                  {selected.crop}
                </span>
                <span className="badge" style={{ background: 'var(--surface-muted)' }}>
                  Severity: {selected.severity}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => setSelected(null)}
                aria-label="Close details"
              >
                <X size={20} />
              </button>
            </div>

            <h2 id="modal-disease-title">{selected.display_name}</h2>
            <p style={{ fontSize: '0.86rem', color: 'var(--text-muted)' }}>
              <strong>Pathogen:</strong> <em>{selected.pathogen}</em> • <strong>Model class:</strong>{' '}
              <code>{selected.label}</code>
            </p>
            <p className="subtitle">{selected.summary}</p>
            <hr className="divider" />

            <div>
              <h4 style={{ marginBottom: 6 }}>Key Symptoms</h4>
              <ul className="clean-list">
                {selected.symptoms.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            </div>

            <div>
              <h4 style={{ marginBottom: 4 }}>Causes &amp; Spread</h4>
              <p className="subtitle" style={{ fontSize: '0.9rem' }}>
                {selected.causes}
              </p>
            </div>

            <div>
              <h4 style={{ marginBottom: 6 }}>Organic &amp; Cultural Care</h4>
              <ul className="clean-list">
                {selected.organic_treatment.map((t) => (
                  <li key={t}>{t}</li>
                ))}
              </ul>
            </div>

            <div>
              <h4 style={{ marginBottom: 6 }}>Conventional Options</h4>
              <ul className="clean-list">
                {selected.conventional_treatment.map((t) => (
                  <li key={t}>{t}</li>
                ))}
              </ul>
            </div>

            <div>
              <h4 style={{ marginBottom: 6 }}>Prevention</h4>
              <ul className="clean-list">
                {selected.prevention.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </div>

            <div className="alert alert-success">
              <div>
                <strong>Note:</strong> {selected.recovery_note}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
