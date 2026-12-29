import { useEffect, useState, type ReactNode } from 'react';
import { NavLink } from 'react-router-dom';
import {
  BookOpen,
  Camera,
  ClipboardList,
  Home,
  Info,
  Leaf,
  MessageSquareText,
} from 'lucide-react';
import { fetchHealth } from '../api';
import type { HealthResponse } from '../types';

const NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home, end: true },
  { to: '/detect', label: 'Detect', icon: Camera },
  { to: '/symptoms', label: 'Symptoms', icon: MessageSquareText },
  { to: '/library', label: 'Library', icon: BookOpen },
  { to: '/results', label: 'Results', icon: ClipboardList },
  { to: '/about', label: 'About', icon: Info },
];

interface LayoutProps {
  children: ReactNode;
  onHealthUpdate?: (health: HealthResponse | null) => void;
}

export function Layout({ children, onHealthUpdate }: LayoutProps) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (!active) return;
        setHealth(data);
        setChecked(true);
        onHealthUpdate?.(data);
      })
      .catch(() => {
        if (!active) return;
        setHealth(null);
        setChecked(true);
        onHealthUpdate?.(null);
      });
    return () => {
      active = false;
    };
  }, [onHealthUpdate]);

  const apiOnline = Boolean(health && health.status === 'ok');

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <NavLink to="/" className="brand" aria-label="PlantCare AI Home">
            <span className="brand-mark">
              <Leaf size={19} strokeWidth={2.4} />
            </span>
            <span>PlantCare AI</span>
          </NavLink>

          <nav className="desktop-nav" aria-label="Primary navigation">
            {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
              >
                <Icon size={16} />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>

          <span
            className={`status-pill ${!checked ? '' : apiOnline ? 'online' : 'offline'}`}
            title={
              apiOnline
                ? `Backend online — ML loaded: ${health?.ml_model.loaded ? 'Yes' : 'On first scan'}`
                : 'Backend API offline or unreachable'
            }
          >
            <span className="status-dot" />
            {!checked ? 'Checking API' : apiOnline ? 'API Ready' : 'API Offline'}
          </span>
        </div>
      </header>

      <main className="main-content">{children}</main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span>
            <strong>PlantCare AI</strong> — University ML + NLP Project (PlantVillage 38 classes)
          </span>
          <span>Educational screening tool • Not a substitute for an agricultural specialist</span>
        </div>
      </footer>

      <nav className="mobile-bottom-nav" aria-label="Mobile navigation">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) => `mobile-tab${isActive ? ' active' : ''}`}
          >
            <Icon size={20} strokeWidth={2} />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  );
}
