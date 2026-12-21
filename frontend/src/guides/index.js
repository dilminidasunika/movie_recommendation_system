import popularity from "./popularity-free-recommendations.js";
import plotVsTags from "./plot-vs-tag-similarity.js";
import plotDescriptions from "./writing-plot-descriptions.js";
import balance from "./signal-balance-slider.js";
import anchors from "./combining-favourite-movies.js";
import boilerplate from "./boilerplate-plot-descriptions.js";
import tagSignal from "./inside-the-tag-signal.js";
import filters from "./filters-vs-tags.js";

export const GUIDES = [popularity, plotVsTags, plotDescriptions, balance, anchors, filters, tagSignal, boilerplate];

export const guidePath = (guide) => `/guides/${guide.slug}`;

export function findGuide(path) {
  return GUIDES.find((guide) => guidePath(guide) === path) ?? null;
}

export function guideWords(guide) {
  const text = [guide.title, ...guide.intro, ...guide.sections.flatMap((s) => [s.heading, ...(s.paragraphs ?? []), ...(s.list ?? [])])];
  return text.join(" ").split(/\s+/).filter(Boolean).length;
}
