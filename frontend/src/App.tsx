import { useCallback, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { HomePage } from './pages/HomePage';
import { DetectPage } from './pages/DetectPage';
import { SymptomsPage } from './pages/SymptomsPage';
import { LibraryPage } from './pages/LibraryPage';
import { ResultsPage } from './pages/ResultsPage';
import { AboutPage } from './pages/AboutPage';
import { clearHistory, loadHistory, saveResult } from './storage';
import type { HealthResponse, StoredResult } from './types';

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [history, setHistory] = useState<StoredResult[]>(() => loadHistory());
  const [currentResult, setCurrentResult] = useState<StoredResult | null>(() => {
    const initial = loadHistory();
    return initial[0] ?? null;
  });

  const handleHealthUpdate = useCallback((h: HealthResponse | null) => {
    setHealth(h);
  }, []);

  const handleNewResult = useCallback((entry: StoredResult) => {
    setCurrentResult(entry);
    setHistory(saveResult(entry));
  }, []);

  const handleClearHistory = useCallback(() => {
    clearHistory();
    setHistory([]);
    setCurrentResult(null);
  }, []);

  return (
    <BrowserRouter>
      <Layout onHealthUpdate={handleHealthUpdate}>
        <Routes>
          <Route path="/" element={<HomePage health={health} />} />
          <Route path="/detect" element={<DetectPage onNewResult={handleNewResult} />} />
          <Route
            path="/symptoms"
            element={<SymptomsPage health={health} onNewResult={handleNewResult} />}
          />
          <Route path="/library" element={<LibraryPage />} />
          <Route
            path="/results"
            element={
              <ResultsPage
                current={currentResult}
                history={history}
                onSelect={setCurrentResult}
                onClearHistory={handleClearHistory}
              />
            }
          />
          <Route path="/about" element={<AboutPage health={health} />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}
