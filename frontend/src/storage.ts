import type { StoredResult } from './types';

const STORAGE_KEY = 'plantcare_ai_history_v1';
const MAX_ITEMS = 10;

export function loadHistory(): StoredResult[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveResult(entry: StoredResult): StoredResult[] {
  const current = loadHistory();
  // Avoid storing giant base64 image URLs permanently in localStorage
  const safeEntry: StoredResult =
    entry.kind === 'image' ? { ...entry, previewUrl: undefined } : entry;
  const updated = [safeEntry, ...current.filter((i) => i.id !== entry.id)].slice(0, MAX_ITEMS);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore quota errors on mobile browsers
  }
  return updated;
}

export function clearHistory(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore
  }
}
