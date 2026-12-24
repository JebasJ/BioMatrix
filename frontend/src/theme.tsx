import { createContext, useContext, useLayoutEffect, useState, type ReactNode } from 'react';
import { Monitor, Moon, Sun } from 'lucide-react';

const icons = { light: Sun, dark: Moon, auto: Monitor };
type Mode = keyof typeof icons;
type Theme = Exclude<Mode, 'auto'>;
const system = window.matchMedia('(prefers-color-scheme: dark)');
const root = document.documentElement;
const ThemeContext = createContext<{ mode: Mode; resolved: Theme; select: (mode: Mode) => void } | null>(null);
export const useTheme = () => useContext(ThemeContext)!;

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState(root.dataset.themeMode as Mode);
  const [dark, setDark] = useState(system.matches);
  const resolved = mode === 'auto' ? (dark ? 'dark' : 'light') : mode;

  useLayoutEffect(() => {
    if (mode !== 'auto') return;
    const sync = () => setDark(system.matches);
    sync();
    system.addEventListener('change', sync);
    return () => system.removeEventListener('change', sync);
  }, [mode]);

  useLayoutEffect(() => {
    root.dataset.themeMode = mode;
    root.dataset.theme = resolved;
    root.style.removeProperty('background-color');
    root.style.colorScheme = resolved;
    document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')!.content =
      getComputedStyle(root).getPropertyValue('--canvas').trim();
  }, [mode, resolved]);

  function select(next: Mode) {
    setMode(next);
    try { localStorage.setItem('biomatrix-theme', next); } catch { /* Storage may be disabled. */ }
  }

  return <ThemeContext.Provider value={{ mode, resolved, select }}>{children}</ThemeContext.Provider>;
}

export function ThemeSwitcher() {
  const { mode, select } = useTheme();
  return <div className="theme-switch glass" role="group" aria-label="Theme">
    {(Object.keys(icons) as Mode[]).map(key => {
      const Icon = icons[key];
      const label = key[0].toUpperCase() + key.slice(1);
      return <button key={key} type="button" title={label} aria-label={label}
        aria-pressed={mode === key} onClick={() => select(key)}><Icon size={16} aria-hidden /></button>;
    })}
  </div>;
}
