import { useEffect, useState } from "react";
import { REPOSITORY } from "../routes";
import Logo from "./Logo";

const navigation = [["/", "Discover"], ["/guides", "Guides"], ["/how-it-works", "How it works"], ["/about", "About"]];
const legal = [["/contact", "Contact"], ["/privacy", "Privacy"], ["/terms", "Terms"]];

function NavLinks({ path, onNavigate, links = navigation }) {
  return links.map(([href, text]) => (
    <a key={href} href={href} aria-current={path === href ? "page" : undefined} onClick={onNavigate}>{text}</a>
  ));
}

export default function SiteLayout({ path, onNavigate, children }) {
  const [theme, setTheme] = useState(null);

  useEffect(() => {
    const choice = theme ?? document.documentElement.dataset.theme ?? "dark";
    const root = document.documentElement;
    root.dataset.theme = choice;
    const pageColor = getComputedStyle(root).getPropertyValue("--page").trim();
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", pageColor);
    if (theme) {
      try {
        localStorage.setItem("duallens-theme", theme);
      } catch {
        // The theme still works when browser storage is unavailable.
      }
    }
  }, [theme]);

  function toggleTheme() {
    setTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light");
  }

  function closeMenu(event) {
    const menu = event.currentTarget.closest("details");
    menu.open = false;
    onNavigate(event);
  }

  return (
    <>
      <a className="skip-link" href="#main-content">Skip to content</a>
      <header className="site-header">
        <div className="wrap header-inner">
          <a className="brand-link" href="/" onClick={onNavigate}><Logo size={34} title="" /><span>DualLens</span></a>
          <nav className="header-nav" aria-label="Primary"><NavLinks path={path} onNavigate={onNavigate} /></nav>
          <div className="header-actions">
            <a className="header-github" href={REPOSITORY} target="_blank" rel="noopener noreferrer">GitHub <span aria-hidden="true">↗</span></a>
            <button type="button" className="icon-button theme-button" onClick={toggleTheme}>
              <span className="sr-only theme-sun">Switch to light theme</span>
              <span className="sr-only theme-moon">Switch to dark theme</span>
              <span className="theme-sun" aria-hidden="true">☀</span>
              <span className="theme-moon" aria-hidden="true">☾</span>
            </button>
            <details className="mobile-menu" onKeyDown={(event) => {
              if (event.key === "Escape" && event.currentTarget.open) {
                event.currentTarget.open = false;
                event.currentTarget.querySelector("summary").focus();
              }
            }}>
              <summary className="icon-button" aria-label="Navigation menu"><span aria-hidden="true">☰</span></summary>
              <nav aria-label="Mobile navigation">
                <NavLinks path={path} onNavigate={closeMenu} />
                <a href={REPOSITORY} target="_blank" rel="noopener noreferrer">GitHub</a>
              </nav>
            </details>
          </div>
        </div>
      </header>
      {children}
      <footer className="site-footer">
        <div className="wrap footer-inner">
          <div>
            <a className="brand-link" href="/" onClick={onNavigate}><Logo size={26} title="" /><span>DualLens</span></a>
            <p>© 2026 DualLens. All rights reserved.</p>
          </div>
          <nav aria-label="Footer">
            <NavLinks path={path} onNavigate={onNavigate} links={[...navigation.slice(1), ...legal]} />
            <a href={REPOSITORY} target="_blank" rel="noopener noreferrer">GitHub</a>
            <a href="https://github.com/sponsors/Nuwantha97" target="_blank" rel="noopener noreferrer">Sponsor</a>
          </nav>
        </div>
      </footer>
    </>
  );
}
