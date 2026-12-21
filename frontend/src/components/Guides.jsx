import { GUIDES, guidePath, guideWords } from "../guides/index.js";

const DATE_FORMAT = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" });

function formatDate(iso) {
  return DATE_FORMAT.format(new Date(`${iso}T00:00:00Z`));
}

function readingMinutes(guide) {
  return Math.max(1, Math.round(guideWords(guide) / 220));
}

function GuideMeta({ guide }) {
  return (
    <p className="guide-meta">
      By the DualLens team · <time dateTime={guide.published}>{formatDate(guide.published)}</time> · {readingMinutes(guide)} min read
    </p>
  );
}

export function GuideLinks({ guides = GUIDES, onNavigate }) {
  return (
    <ul className="guide-list">
      {guides.map((guide) => (
        <li key={guide.slug} className="public-card">
          <h3><a href={guidePath(guide)} onClick={onNavigate}>{guide.title}</a></h3>
          <p>{guide.description}</p>
        </li>
      ))}
    </ul>
  );
}

export function GuidesIndex({ onNavigate }) {
  return (
    <>
      <header className="public-intro">
        <h1>Movie discovery guides</h1>
        <p className="page-lead">
          Practical guides to finding films you would not find on a top-ten list: how plot and tag similarity work, how to write a plot search, when to filter, and what we learned building a recommender for more than a million movies.
        </p>
        <a className="button primary" href="/" onClick={onNavigate}>Start discovering <span aria-hidden="true">→</span></a>
      </header>
      <section className="public-section" aria-labelledby="all-guides">
        <h2 id="all-guides">All guides</h2>
        <GuideLinks onNavigate={onNavigate} />
      </section>
    </>
  );
}

export function GuideArticle({ guide, onNavigate }) {
  const index = GUIDES.indexOf(guide);
  const related = [1, 2, 3].map((step) => GUIDES[(index + step) % GUIDES.length]);
  return (
    <>
      <header className="policy-heading">
        <p className="guide-breadcrumb"><a href="/guides" onClick={onNavigate}>Guides</a></p>
        <h1>{guide.title}</h1>
        <GuideMeta guide={guide} />
      </header>
      {guide.intro.map((text) => <p key={text} className="guide-lead">{text}</p>)}
      {guide.sections.map((section, i) => (
        <section className="policy-section" key={section.heading || i}>
          {section.heading && <h2>{section.heading}</h2>}
          {section.paragraphs?.map((text) => <p key={text}>{text}</p>)}
          {section.list && <ul>{section.list.map((text) => <li key={text}>{text}</li>)}</ul>}
        </section>
      ))}
      <aside className="guide-cta public-card">
        <h2>Try it yourself</h2>
        <p>Pick a film you love or describe a story, then compare the plot and tag scores on what comes back.</p>
        <a className="button primary" href="/" onClick={onNavigate}>Open DualLens <span aria-hidden="true">→</span></a>
      </aside>
      <section className="public-section guide-related" aria-labelledby="related-guides">
        <h2 id="related-guides">Related guides</h2>
        <GuideLinks guides={related} onNavigate={onNavigate} />
      </section>
    </>
  );
}
