import { REPOSITORY } from "../routes";
import { findGuide, GUIDES } from "../guides/index.js";
import { GuideArticle, GuideLinks, GuidesIndex } from "./Guides";

const LICENSE = REPOSITORY + "/blob/main/LICENSE";
const TMDB = "https://www.themoviedb.org";
const POLICY_EMAIL = "duallens564@gmail.com";

function SignalCards() {
  return (
    <div className="signal-grid">
      <article className="signal-card plot">
        <span className="signal-mark" aria-hidden="true">◈</span>
        <h3>Plot similarity</h3>
        <p>Describe a story or pick a favorite film. DualLens compares the meaning of plot descriptions to find related stories.</p>
      </article>
      <article className="signal-card tag">
        <span className="signal-mark" aria-hidden="true">#</span>
        <h3>Thematic tags</h3>
        <p>Find connections through genres, keywords, cast, and directors. Choose the tags you want to carry into your next pick.</p>
      </article>
    </div>
  );
}

export function DiscoveryGuide({ onNavigate }) {
  return (
    <section className="discovery-guide" aria-labelledby="guide-title">
      <h2 id="guide-title">How DualLens recommendations work</h2>
      <SignalCards />
      <a className="text-link" href="/how-it-works" onClick={onNavigate}>Explore the recommendation engine <span aria-hidden="true">→</span></a>
      <h2>Guides to better searches</h2>
      <GuideLinks guides={GUIDES.slice(0, 3)} onNavigate={onNavigate} />
      <a className="text-link" href="/guides" onClick={onNavigate}>Read all guides <span aria-hidden="true">→</span></a>
      <h2>Frequently asked questions</h2>
      <details><summary>Can I find movies by plot alone?</summary><p>Yes. Enter a plot description of at least 30 characters. You can also start with a favorite movie and add tags to refine either kind of search.</p></details>
      <details><summary>How do I narrow the results?</summary><p>Open Filters and choose original languages, genres, or release dates. Multiple genres or languages match any selected value within that filter.</p></details>
      <details><summary>What does the match score mean?</summary><p>It combines the available plot and tag similarities for your search. Higher scores indicate a closer match on those signals.</p></details>
    </section>
  );
}

function PublicIntro({ title, children, onNavigate }) {
  return (
    <header className="public-intro">
      <h1>{title}</h1>
      <p className="page-lead">{children}</p>
      <a className="button primary" href="/" onClick={onNavigate}>
        Start discovering <span aria-hidden="true">→</span>
      </a>
    </header>
  );
}

function About({ onNavigate }) {
  return (
    <>
      <PublicIntro title="About DualLens" onNavigate={onNavigate}>
        Find your next movie from a film you love or a story you want to see. Add tags to refine your results by theme, cast, or director.
      </PublicIntro>

      <section className="public-section" aria-labelledby="about-signals">
        <h2 id="about-signals">Two ways to find a connection</h2>
        <SignalCards />
        <a className="text-link" href="/how-it-works" onClick={onNavigate}>See how recommendations work <span aria-hidden="true">→</span></a>
      </section>

      <section className="public-section" aria-labelledby="team-title">
        <h2 id="team-title">Who runs DualLens</h2>
        <p>DualLens is an independent project built and maintained by two developers. We started it because the recommendations we kept getting elsewhere were the same famous films, and we wanted a way to find the obscure, older and regional titles that never make a top-ten list.</p>
        <p>We designed the recommendation engine, cleaned and processed the catalog, and write the <a href="/guides" onClick={onNavigate}>guides</a> on this site from what we learned along the way. DualLens has no accounts and does not rank by popularity. Questions, corrections and bug reports are welcome on the <a href="/contact" onClick={onNavigate}>contact page</a>.</p>
      </section>

      <section className="public-section" aria-labelledby="credits-title">
        <h2 id="credits-title">Project and data credits</h2>
        <div className="public-card-grid">
          <section className="public-card">
            <h3>DualLens project</h3>
            <p>Find the source code, documentation, and contributors in the <a href={REPOSITORY}>DualLens GitHub repository</a>. The <a href={LICENSE}>MIT License</a> covers the project code.</p>
          </section>
          <section className="public-card">
            <h3>Movie catalog and posters</h3>
            <a className="tmdb-credit" href={TMDB}>
              <img src="/tmdb-logo.svg" alt="The Movie Database (TMDB)" width="84" height="11" />
            </a>
            <p>The catalog combines a TMDB movie-data snapshot with other movie datasets sourced through Kaggle. DualLens uses TMDB’s image service to fetch movie posters.</p>
            <p>This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
          </section>
        </div>
      </section>
    </>
  );
}

function Method({ onNavigate }) {
  return (
    <>
      <PublicIntro title="How DualLens works" onNavigate={onNavigate}>
        Start with a favorite movie, a plot description, or both. Add tags to emphasize the qualities you want to find.
      </PublicIntro>

      <div className="method-layout">
        <section className="public-section" aria-labelledby="example-title">
          <h2 id="example-title">An example search</h2>
          <ol className="method-flow">
            <li>
              <div>
                <h3>Choose a movie or describe a plot</h3>
                <p>Add <em>Inception</em> (2010), then describe a heist that takes place inside several layers of dreams. DualLens compares the meaning of the story with movie plots in the catalog.</p>
              </div>
            </li>
            <li>
              <div>
                <h3>Add a tag</h3>
                <p>Add Christopher Nolan as a director tag. This influences the tag similarity score. Films by other directors can still appear.</p>
              </div>
            </li>
            <li>
              <div>
                <h3>Set filters</h3>
                <p>Set original language to English, genre to Science Fiction, and the starting release date to January 1, 2000. Only films satisfying those filters are eligible.</p>
              </div>
            </li>
            <li>
              <div>
                <h3>Choose a signal balance</h3>
                <p>Try <strong className="plot-text">70% plot</strong> and <strong className="tag-text">30% tags</strong> to put more weight on the story as DualLens ranks eligible films.</p>
              </div>
            </li>
          </ol>
        </section>

        <section className="public-section" aria-labelledby="results-guide-title">
          <h2 id="results-guide-title">Read the results</h2>
          <div className="public-card">
            <h3>Match scores</h3>
            <p>The combined score ranges from 0 to 1. It reflects weighted plot and tag similarity. A missing component can be shown as unavailable, and the score cannot predict how much you’ll enjoy a film.</p>
            <h3>Tags and filters</h3>
            <p>Tags help rank the results after you add a movie or a plot description. Within genre or language, any selected value can match. Each filter group must match, and a release date filter excludes films with no known date.</p>
            <h3>Generated explanations</h3>
            <p>Google Gemini can write a short explanation after DualLens has ranked the movies. Explanations can be incomplete or inaccurate.</p>
          </div>
        </section>
      </div>
    </>
  );
}

function PolicyDocument({ title, summary, sections }) {
  return (
    <>
      <header className="policy-heading">
        <h1>{title}</h1>
        <p className="page-lead">{summary}</p>
        <p className="policy-date">Effective <time dateTime="2026-11-22">November 22, 2026</time></p>
      </header>
      <nav className="policy-contents" aria-label="On this page">
        <h2>On this page</h2>
        <ul>
          {sections.map(({ id, title }) => <li key={id}><a href={`#${id}`}>{title}</a></li>)}
          <li><a href="#policy-contact">Contact</a></li>
        </ul>
      </nav>
      {sections.map(({ id, title, content }) => (
        <section className="policy-section" key={id} aria-labelledby={id}>
          <h2 id={id} tabIndex={-1}>{title}</h2>
          {content}
        </section>
      ))}
      <section className="policy-section" aria-labelledby="policy-contact">
        <h2 id="policy-contact" tabIndex={-1}>Contact</h2>
        <p>The <a href={REPOSITORY}>DualLens project team on GitHub</a> maintains this site. For privacy requests and questions about DualLens, email <a href={`mailto:${POLICY_EMAIL}`}>{POLICY_EMAIL}</a>.</p>
      </section>
    </>
  );
}

function Privacy() {
  return (
    <PolicyDocument title="Privacy policy"
      summary="How DualLens handles your searches, browser storage, and information shared with service providers."
      sections={[
        {
          id: "search-data",
          title: "Search data and service operation",
          content: (
            <>
              <p>You can use DualLens without creating an account. DualLens sends your movie, language, and tag lookups to its API. When you request recommendations, the API also receives your selected movies, submitted plot description, tags, filters, and signal balance so it can return ranked results.</p>
              <p>Cloudflare serves the website and AWS hosts the API and catalog. The API uses IP addresses to limit repeated requests. The API server’s access logs can include the client address, requested path, lookup search terms in the URL, and response status. Keep personal or sensitive information out of plot descriptions and search boxes.</p>
            </>
          ),
        },
        {
          id: "storage-and-retention",
          title: "Storage and retention",
          content: (
            <dl className="policy-data">
              <div>
                <dt>Theme preference</dt>
                <dd>Your browser stores your dark or light theme preference so it can be used on a later visit.</dd>
              </div>
              <div>
                <dt>Search and movie details</dt>
                <dd>The app stores recent recommendations, search settings, and movie details in tab session storage. This can include a submitted plot. <strong>Clear results</strong> removes the saved recommendation session. You can remove cached movie details and the theme preference by clearing DualLens site data in your browser.</dd>
              </div>
              <div>
                <dt>Recommendation cache</dt>
                <dd>The API keeps a bounded in-memory cache of rankings and explanations. Entries expire 15 minutes after their last access and may be evicted sooner.</dd>
              </div>
              <div>
                <dt>Operational logs</dt>
                <dd>The production configuration rotates API and proxy container logs by size. It sets a 10 MB file limit and keeps up to three files per container. Hosting providers may retain separate logs.</dd>
              </div>
            </dl>
          ),
        },
        {
          id: "service-providers",
          title: "Posters and generated explanations",
          content: (
            <>
              <p>Your browser requests movie posters from TMDB’s image service. See the <a href={TMDB + "/privacy-policy"}>TMDB privacy policy</a> for information about its service.</p>
              <p>When a page of ranked results needs explanations, DualLens automatically requests them from Google Gemini. The request includes any plot description you submit and the tags you select. It can also include titles, genres, and synopsis excerpts for movies you selected, plus IDs, titles, synopsis excerpts, plot and tag scores, and overlapping tags for recommended movies. The <a href="https://ai.google.dev/gemini-api/terms">Gemini API terms</a> explain how Google may use submitted data.</p>
            </>
          ),
        },
        {
          id: "advertising",
          title: "Advertising and your choices",
          content: (
            <>
              <p>DualLens loads the Google AdSense script. The site is under AdSense review and ad serving is pending. Personalized ads are enabled in the AdSense settings.</p>
              <p>If ad serving starts, Google and its advertising partners may use cookies, web beacons, IP addresses, or other identifiers to serve and measure ads. Personalized ads can be based on visits to this or other sites. See <a href="https://policies.google.com/technologies/partner-sites">how Google uses data from partner sites</a>.</p>
              <p>You can manage Google ad personalization in <a href="https://myadcenter.google.com/">My Ad Center</a> and manage cookies and site storage in your browser settings.</p>
            </>
          ),
        },
      ]} />
  );
}

function Terms({ onNavigate }) {
  return (
    <PolicyDocument title="Terms of use"
      summary="What DualLens provides and how to use the movie discovery service."
      sections={[
        {
          id: "using-duallens",
          title: "Using DualLens",
          content: (
            <>
              <p>DualLens helps you discover movies and view catalog information. Visit the relevant provider for viewing availability in your region. DualLens does not offer movie playback.</p>
              <p>Use the service lawfully and respect its technical limits. Avoid interfering with the service, bypassing rate limits, or submitting content you do not have the right to share.</p>
            </>
          ),
        },
        {
          id: "recommendations-and-catalog",
          title: "Recommendations and catalog information",
          content: (
            <p>Similarity scores describe how movies match your search. Catalog information can be incomplete, and generated explanations can contain errors. Check important details and availability with the relevant provider.</p>
          ),
        },
        {
          id: "third-party-materials",
          title: "Source code and third-party materials",
          content: (
            <p>The project code is available under the <a href={LICENSE}>MIT License</a>. Third-party catalog data and posters are subject to their respective providers’ rights and terms. See <a href="/about" onClick={onNavigate}>About DualLens</a> for catalog and poster credits.</p>
          ),
        },
        {
          id: "privacy",
          title: "Privacy",
          content: (
            <p>The <a href="/privacy" onClick={onNavigate}>Privacy policy</a> describes how DualLens handles search requests, browser storage, generated explanations, and advertising.</p>
          ),
        },
      ]} />
  );
}

function Contact({ onNavigate }) {
  return (
    <>
      <header className="policy-heading">
        <h1>Contact DualLens</h1>
        <p className="page-lead">DualLens is run by a small independent team. Here is how to reach us and what to include so we can help.</p>
      </header>
      <section className="policy-section" aria-labelledby="contact-email">
        <h2 id="contact-email">Email</h2>
        <p>For general questions, privacy requests, catalog corrections and partnership enquiries, email <a href={`mailto:${POLICY_EMAIL}`}>{POLICY_EMAIL}</a>. We read every message and usually reply within a few days.</p>
      </section>
      <section className="policy-section" aria-labelledby="contact-bugs">
        <h2 id="contact-bugs">Bug reports and feature ideas</h2>
        <p>If something on the site is broken, or you have an idea for improving recommendations, open an issue in the <a href={REPOSITORY + "/issues"}>DualLens GitHub repository</a>. Please include the search you ran, what you expected, and what you saw instead. A screenshot helps.</p>
      </section>
      <section className="policy-section" aria-labelledby="contact-catalog">
        <h2 id="contact-catalog">Wrong or missing movie details</h2>
        <p>Movie details come from third-party catalog data. If a plot, cast list or date looks wrong, tell us the movie title and release year and what should change. Corrections to the source data, such as <a href="https://www.themoviedb.org">TMDB</a>, also reach DualLens when the catalog is next refreshed.</p>
      </section>
      <section className="policy-section" aria-labelledby="contact-privacy">
        <h2 id="contact-privacy">Privacy</h2>
        <p>Read the <a href="/privacy" onClick={onNavigate}>Privacy policy</a> for how DualLens handles searches, browser storage and advertising. Please do not send passwords or other sensitive personal information by email.</p>
      </section>
    </>
  );
}

export default function PublicPage({ path, onNavigate }) {
  const guide = findGuide(path);
  const Content = { "/about": About, "/how-it-works": Method, "/guides": GuidesIndex, "/contact": Contact, "/privacy": Privacy, "/terms": Terms }[path];
  const isPolicy = path === "/privacy" || path === "/terms" || path === "/contact" || !!guide;

  return (
    <main id="main-content" tabIndex={-1} className="wrap public-page route-enter">
      <article className={isPolicy ? "policy-document" : "public-document"}>
        {guide ? <GuideArticle guide={guide} onNavigate={onNavigate} /> : Content ? <Content onNavigate={onNavigate} /> : (
          <>
            <h1>Page not found</h1>
            <p>The page may have moved or the address may have changed.</p>
            <a className="button primary" href="/" onClick={onNavigate}>Back to Discover</a>
          </>
        )}
      </article>
    </main>
  );
}
