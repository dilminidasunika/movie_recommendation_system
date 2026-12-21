import { GUIDES, guidePath } from "./guides/index.js";

export const ORIGIN = "https://duallens-movies.app";
export const REPOSITORY = "https://github.com/dilminidasunika/movie_recommendation_system";

export const PUBLIC_PAGES = {
  "/": {
    title: "DualLens – Find Similar Movies & Movie Recommendations",
    description: "Find similar movies with DualLens. Start with a favorite movie or a plot description, then refine your search with genres and keywords.",
  },
  "/about": {
    title: "About DualLens | Movie Discovery",
    description: "Learn why DualLens compares movie plots and thematic tags, explore the project, and find credits for its catalog and posters.",
  },
  "/how-it-works": {
    title: "How DualLens Movie Recommendations Work",
    description: "See how movie anchors, a plot description, tags, filters, and signal weights shape your DualLens recommendations.",
  },
  "/guides": {
    title: "Movie Discovery Guides | DualLens",
    description: "Guides to finding better movie recommendations: plot vs tag similarity, writing plot searches, filters, and how DualLens surfaces long-tail films.",
  },
  ...Object.fromEntries(GUIDES.map((guide) => [guidePath(guide), {
    title: `${guide.title} | DualLens`,
    description: guide.description,
  }])),
  "/contact": {
    title: "Contact DualLens",
    description: "Contact the people behind DualLens about the site, catalog corrections, privacy requests, or bug reports.",
  },
  "/privacy": {
    title: "Privacy Policy | DualLens",
    description: "Read how DualLens handles discovery requests, browser storage, service providers, and advertising.",
  },
  "/terms": {
    title: "Terms of Use | DualLens",
    description: "Read the DualLens terms for movie discovery, generated recommendations, and third-party materials.",
  },
};

// Google-served ads appear only on article pages with substantial publisher content,
// never on the discovery tool, movie details, navigation, policy or error screens.
export function adsAllowed(path) {
  return GUIDES.some((guide) => guidePath(guide) === path);
}

const MOVIE_META = {
  title: "Movie Details | DualLens",
  description: "Explore a movie’s plot, credits, and available recommendation details on DualLens.",
};
const NOT_FOUND_META = {
  title: "Page Not Found | DualLens",
  description: "This page could not be found. Return to DualLens movie discovery.",
};

export function resolveRoute(pathname, hash = "") {
  const movie = hash.match(/^#\/?movie\/([^/?#]+)/) || pathname.match(/^\/movie\/([^/?#]+)\/?$/);
  if (movie) return { path: "/movie", movieId: movie[1] };
  const normalized = pathname.replace(/\/+$/, "") || "/";
  if (Object.hasOwn(PUBLIC_PAGES, normalized)) return { path: normalized };
  return { path: "/404" };
}

export function getMetadata(path) {
  const page = PUBLIC_PAGES[path];
  return {
    ...(page ?? (path === "/movie" ? MOVIE_META : NOT_FOUND_META)),
    canonical: page ? ORIGIN + path : null,
    robots: page ? "index, follow" : "noindex, follow",
  };
}

// Article and breadcrumb markup for a guide page, built from the guide's own metadata.
export function guideStructuredData(guide) {
  const url = ORIGIN + guidePath(guide);
  const team = { "@type": "Organization", name: "DualLens team", url: ORIGIN + "/about" };
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Article",
        headline: guide.title,
        description: guide.description,
        datePublished: guide.published,
        dateModified: guide.published,
        author: team,
        publisher: { "@type": "Organization", name: "DualLens", url: ORIGIN + "/", logo: ORIGIN + "/logo.png" },
        image: ORIGIN + "/logo.png",
        inLanguage: "en",
        mainEntityOfPage: url,
      },
      {
        "@type": "BreadcrumbList",
        itemListElement: [
          { "@type": "ListItem", position: 1, name: "DualLens", item: ORIGIN + "/" },
          { "@type": "ListItem", position: 2, name: "Guides", item: ORIGIN + "/guides" },
          { "@type": "ListItem", position: 3, name: guide.title, item: url },
        ],
      },
    ],
  };
}

export const STRUCTURED_DATA = {
  "@context": "https://schema.org",
  "@graph": [
    { "@type": "WebSite", name: "DualLens", url: ORIGIN + "/" },
    {
      "@type": "WebApplication",
      name: "DualLens",
      url: ORIGIN + "/",
      description: PUBLIC_PAGES["/"].description,
      applicationCategory: "EntertainmentApplication",
      operatingSystem: "Any",
      image: ORIGIN + "/logo.png",
    },
  ],
};
