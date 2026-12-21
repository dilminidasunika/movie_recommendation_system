import { lazy, Suspense, useEffect, useRef, useState } from "react";
import SiteLayout from "./components/SiteLayout";
import HeroBanner from "./components/HeroBanner";
import QueryPanel from "./components/QueryPanel";
import Results from "./components/Results";
import Modal from "./components/Modal";
import PublicPage, { DiscoveryGuide } from "./components/PublicPages";
import { addSelection, INITIAL_QUERY, SELECTION_LIMITS } from "./query";
import { adsAllowed, getMetadata, resolveRoute, STRUCTURED_DATA } from "./routes";
import useDiscovery, { cachedMovie, movieId } from "./useDiscovery";

const MovieDetail = lazy(() => import("./components/MovieDetail"));

function currentRoute() {
  const { pathname, hash } = window.location;
  return resolveRoute(pathname, hash);
}

function updateMetadata(path) {
  const meta = getMetadata(path);
  document.title = meta.title;
  const values = {
    'meta[name="description"]': meta.description,
    'meta[name="robots"]': meta.robots,
    'meta[property="og:title"]': meta.title,
    'meta[property="og:description"]': meta.description,
    'meta[property="og:url"]': meta.canonical,
    'meta[name="twitter:title"]': meta.title,
    'meta[name="twitter:description"]': meta.description,
  };
  for (const [selector, content] of Object.entries(values)) {
    const existing = document.head.querySelector(selector);
    if (content === null) {
      existing?.remove();
    } else {
      const element = existing ?? document.createElement("meta");
      const [, attribute, value] = selector.match(/\[(\w+)="([^"]+)"\]/);
      element.setAttribute(attribute, value);
      element.content = content;
      if (!existing) document.head.append(element);
    }
  }
  const canonical = document.querySelector('link[rel="canonical"]');
  canonical?.remove();
  if (meta.canonical) {
    const link = document.createElement("link");
    link.rel = "canonical";
    link.href = meta.canonical;
    document.head.append(link);
  }
  const schema = document.getElementById("duallens-schema");
  if (path !== "/") schema?.remove();
  else if (!schema) {
    const script = document.createElement("script");
    script.id = "duallens-schema";
    script.type = "application/ld+json";
    script.textContent = JSON.stringify(STRUCTURED_DATA);
    document.head.append(script);
  }
}

function plainClick(event) {
  return !event.defaultPrevented && event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
}

function moveFocus(target) {
  if (!target) return;
  target.focus({ preventScroll: true });
  target.scrollIntoView({
    block: "start",
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
  });
}

function editSearch() {
  const movies = document.getElementById("movie-search");
  moveFocus(movies?.disabled ? document.getElementById("plot-text") : movies);
}

export default function App({ initialPath = "/" }) {
  const [route, setRoute] = useState({ path: initialPath });
  const discovery = useDiscovery();
  const { state, query, setQuery, run, goToPage, clearResults, backendErrors, clearBackendError } = discovery;
  const resultsRef = useRef(null);
  const focusSearchAfterClear = useRef(false);
  const focusSearchAfterClose = useRef(false);
  const isDiscovery = route.path === "/" || route.path === "/movie";

  useEffect(() => {
    function sync() {
      setRoute(currentRoute());
    }
    const frame = requestAnimationFrame(sync);
    window.addEventListener("popstate", sync);
    window.addEventListener("hashchange", sync);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("popstate", sync);
      window.removeEventListener("hashchange", sync);
    };
  }, []);

  useEffect(() => {
    updateMetadata(route.path);
  }, [route.path]);

  useEffect(() => {
    if (route.path !== "/" || !focusSearchAfterClose.current) return;
    focusSearchAfterClose.current = false;
    editSearch();
  }, [route.path]);

  useEffect(() => {
    if (state.status !== "idle" || !focusSearchAfterClear.current) return;
    focusSearchAfterClear.current = false;
    moveFocus(document.getElementById("search-title"));
  }, [state.status]);

  function navigate(event) {
    if (!plainClick(event)) return;
    const url = new URL(event.currentTarget.href);
    // Ad scripts load only with article pages, so crossing between pages with and
    // without ads uses a full page load instead of client-side navigation.
    if (adsAllowed(resolveRoute(url.pathname).path) !== adsAllowed(route.path)) return;
    event.preventDefault();
    if (url.pathname === window.location.pathname && !window.location.hash) return;
    window.history.pushState(null, "", url.pathname);
    setRoute(currentRoute());
    requestAnimationFrame(() => {
      document.getElementById("main-content")?.focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: "instant" });
    });
  }

  function openMovie(event, id) {
    if (!plainClick(event)) return;
    event.preventDefault();
    window.history.pushState({ fromDiscovery: true }, "", event.currentTarget.href);
    setRoute({ path: "/movie", movieId: String(id) });
  }

  function closeMovie() {
    if (window.history.state?.fromDiscovery) {
      window.history.back();
    } else {
      window.history.replaceState(null, "", "/");
      setRoute({ path: "/" });
    }
  }

  function seedMovie(movie) {
    setQuery((current) => current.movies.some((item) => String(item.id) === String(movie.id))
      ? current
      : addSelection(current, "movies", { ...movie, id: Number(movie.id) }));
    focusSearchAfterClose.current = true;
    closeMovie();
  }

  function startSearch() {
    void run();
    requestAnimationFrame(() => moveFocus(resultsRef.current));
  }

  function clearAll() {
    setQuery(INITIAL_QUERY);
    clearBackendError();
  }

  function dismissResults() {
    focusSearchAfterClear.current = true;
    clearResults();
  }

  function clearStrictFilters() {
    setQuery((current) => ({ ...current, languages: [], genres: [], dateFrom: "", dateTo: "" }));
    dismissResults();
  }

  const selectedMovie = route.movieId
    ? Object.values(state.pages).flat().find((item) => String(movieId(item)) === route.movieId) ?? cachedMovie(route.movieId)
    : null;

  return (
    <SiteLayout path={isDiscovery ? "/" : route.path} onNavigate={navigate}>
      {isDiscovery ? (
        <main id="main-content" className="wrap discovery-page" tabIndex={-1}>
          <HeroBanner />
          <Results state={state} sectionRef={resultsRef} onEdit={editSearch}
            onRetry={() => run(state.body, state.submittedQuery)} onClearResults={dismissResults}
            onClearStrictFilters={clearStrictFilters} onSelectMovie={openMovie} onPageChange={(page) => {
              void goToPage(page);
              moveFocus(resultsRef.current);
            }} />
          <QueryPanel query={query} setQuery={setQuery} loading={state.status === "loading"} movieOpen={!!route.movieId}
            backendErrors={backendErrors} onClearBackendError={clearBackendError}
            onSubmit={startSearch} onClearAll={clearAll} />
          <DiscoveryGuide onNavigate={navigate} />
          {route.movieId && (
            <Modal className="movie-sheet" label="Movie details" onClose={closeMovie}>
              <div className="movie-sheet-nav">
                <button type="button" className="secondary" onClick={closeMovie} data-dialog-focus><span aria-hidden="true">←</span> Back to recommendations</button>
              </div>
              <Suspense fallback={<p role="status" className="notice">Loading movie details…</p>}>
                <MovieDetail key={route.movieId} movieId={route.movieId} initialMovie={selectedMovie}
                  onSeedMovie={seedMovie}
                  seedDisabled={query.movies.length >= SELECTION_LIMITS.movies} />
              </Suspense>
            </Modal>
          )}
        </main>
      ) : <PublicPage key={route.path} path={route.path} onNavigate={navigate} />}
    </SiteLayout>
  );
}
