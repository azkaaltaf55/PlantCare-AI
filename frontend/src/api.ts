import type {
  DiseaseRecord,
  HealthResponse,
  ImagePredictionResponse,
  SymptomAnalysisResponse,
} from './types';

// Empty string uses same-origin or Vite dev proxy (`/api/*`).
// Set `VITE_API_BASE_URL` when hosting frontend and backend separately.
const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body?.detail === 'string') {
        message = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        message = body.detail[0].msg;
      }
    } catch {
      // Keep fallback message
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleResponse<HealthResponse>(res);
}

export async function fetchDiseases(params?: {
  q?: string;
  crop?: string;
  category?: string;
}): Promise<DiseaseRecord[]> {
  const sp = new URLSearchParams();
  if (params?.q) sp.set('q', params.q);
  if (params?.crop && params.crop !== 'All') sp.set('crop', params.crop);
  if (params?.category && params.category !== 'All') sp.set('category', params.category);
  const qs = sp.toString();
  const res = await fetch(`${API_BASE}/api/diseases${qs ? `?${qs}` : ''}`);
  return handleResponse<DiseaseRecord[]>(res);
}

export async function fetchDiseaseById(id: string): Promise<DiseaseRecord> {
  const res = await fetch(`${API_BASE}/api/diseases/${encodeURIComponent(id)}`);
  return handleResponse<DiseaseRecord>(res);
}

export async function predictLeafImage(
  file: File,
  topK = 5
): Promise<ImagePredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/api/predict/image?top_k=${topK}`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse<ImagePredictionResponse>(res);
}

export async function analyzeSymptoms(payload: {
  symptoms: string;
  crop?: string;
  top_k?: number;
}): Promise<SymptomAnalysisResponse> {
  const res = await fetch(`${API_BASE}/api/analyze/symptoms`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      symptoms: payload.symptoms,
      crop: payload.crop && payload.crop !== 'All' ? payload.crop : undefined,
      top_k: payload.top_k ?? 5,
    }),
  });
  return handleResponse<SymptomAnalysisResponse>(res);
}
