import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  addSelection, buildRequest, canSubmit, INITIAL_QUERY, SELECTION_LIMITS,
} from "../src/query.js";
import { adsAllowed, getMetadata, ORIGIN, PUBLIC_PAGES, resolveRoute } from "../src/routes.js";
import { GUIDES, guidePath, guideWords } from "../src/guides/index.js";

const plot = "A detective follows a trail of clues into a city built beneath the sea.";

test("the homepage sends the established recommendation payloads", () => {
  const director = [{ tag_type: "director", name: "Christopher Nolan" }];
  const movies = [{ id: 16254 }];
  assert.deepEqual(buildRequest({ ...INITIAL_QUERY, movies }), { tag_weight: 0.5, top_n: 20, movie_ids: [16254] });
  assert.deepEqual(buildRequest({ ...INITIAL_QUERY, plotText: plot }), { tag_weight: 0.5, top_n: 20, plot_text: plot });
  assert.deepEqual(buildRequest({ ...INITIAL_QUERY, movies, tags: director, tagWeight: 1 }), {
    tag_weight: 1, top_n: 20, movie_ids: [16254], tags: director,
  });
  assert.deepEqual(buildRequest({ ...INITIAL_QUERY, plotText: plot, genres: ["Science Fiction"] }), {
    tag_weight: 0.5, top_n: 20, plot_text: plot,
    genres: ["Science Fiction"], tags: [{ tag_type: "genres", name: "Science Fiction" }],
  });
  const combined = {
    ...INITIAL_QUERY, movies, plotText: '   ' + plot.replace('a trail', 'a     trail') + '  ',
    tags: director, tagWeight: 0, genres: ["Drama", "Mystery"], languages: ["en"],
    dateFrom: "2020-01-01", dateTo: "2020-01-01",
  };
  assert.equal(canSubmit(combined), true);
  assert.deepEqual(buildRequest(combined), {
    tag_weight: 0, top_n: 20, movie_ids: [16254], plot_text: plot,
    tags: [...director, { tag_type: "genres", name: "Drama" }, { tag_type: "genres", name: "Mystery" }],
    genres: ["Drama", "Mystery"], original_language: ["en"], date_from: "2020-01-01", date_to: "2020-01-01",
  });
  assert.equal(buildRequest({ ...combined, tagWeight: 1 }).tag_weight, 1);
});

test("plot bounds, dates, eligible inputs and all four selection limits are preserved", () => {
  assert.equal(canSubmit(INITIAL_QUERY), false);
  assert.equal(canSubmit({ ...INITIAL_QUERY, languages: ["en"] }), false);
  const tags = [{ tag_type: "keywords", name: "dream" }];
  assert.equal(canSubmit({ ...INITIAL_QUERY, tags }), false);
  assert.equal(canSubmit({ ...INITIAL_QUERY, tags, plotText: "   " }), false);
  assert.equal(canSubmit({ ...INITIAL_QUERY, genres: ["Science Fiction"] }), false);
  assert.equal(canSubmit({ ...INITIAL_QUERY, tags, movies: [{ id: 16254 }] }), true);
  assert.equal(canSubmit({ ...INITIAL_QUERY, tags, plotText: plot }), true);
  assert.equal(canSubmit({ ...INITIAL_QUERY, plotText: "x".repeat(29) }), false);
  assert.equal(canSubmit({ ...INITIAL_QUERY, plotText: "x".repeat(30) }), true);
  assert.equal(canSubmit({ ...INITIAL_QUERY, plotText: "x".repeat(1000) }), true);
  assert.equal(canSubmit({ ...INITIAL_QUERY, plotText: "x".repeat(1001) }), false);
  assert.equal(canSubmit({ ...INITIAL_QUERY, plotText: plot, dateFrom: "2000-02-29", dateTo: "2000-01-01" }), false);
  for (const [field, limit] of Object.entries(SELECTION_LIMITS)) {
    const full = { ...INITIAL_QUERY, plotText: plot, [field]: Array.from({ length: limit }, (_, i) => i) };
    assert.equal(canSubmit(full), true);
    assert.equal(addSelection(full, field, "extra"), full);
    assert.equal(canSubmit({ ...full, [field]: [...full[field], "extra"] }), false);
  }
});

test("routes resolve both legacy movie links and all canonical public paths", () => {
  assert.deepEqual(resolveRoute("/movie/123"), { path: "/movie", movieId: "123" });
  assert.deepEqual(resolveRoute("/", "#/movie/123"), { path: "/movie", movieId: "123" });
  assert.deepEqual(resolveRoute("/", "#movie/123"), { path: "/movie", movieId: "123" });
  assert.equal(resolveRoute("/movie/missing/extra").path, "/404");
  assert.equal(resolveRoute("/missing").path, "/404");
  for (const route of Object.keys(PUBLIC_PAGES)) {
    assert.equal(resolveRoute(route + "/").path, route);
    assert.equal(getMetadata(route).canonical, ORIGIN + route);
  }
});

test("production artifacts expose only canonical public pages to crawlers", async () => {
  const dist = new URL("../dist/", import.meta.url);
  const read = (file) => readFile(new URL(file, dist), "utf8");
  const sitemap = await read("sitemap.xml");
  const titles = new Set();
  const indexable = Object.keys(PUBLIC_PAGES).map((path) => ORIGIN + path);
  assert.deepEqual([...sitemap.matchAll(/<loc>(.*?)<\/loc>/g)].map((entry) => entry[1]), indexable);
  for (const path of Object.keys(PUBLIC_PAGES)) {
    const html = await read(path === "/" ? "index.html" : path.slice(1) + ".html");
    titles.add(html.match(/<title>(.*?)<\/title>/)[1]);
    assert.ok(html.includes(`rel="canonical" href="${ORIGIN + path}"`));
    assert.match(html, /name="robots" content="index, follow"/);
    assert.doesNotMatch(html, /Draft for owner review|Items for owner review/);
    assert.match(html, /<main id="main-content"/);
    assert.equal([...html.matchAll(/<h1[ >]/g)].length, 1);
    assert.match(html, /name="description"/);
    assert.match(html, /property="og:title"/);
    assert.match(html, /name="twitter:card"/);
    assert.match(html, /name="google-adsense-account" content="ca-pub-6607775061175830"/);
    const adScript = /googlesyndication\.com\/pagead\/js\/adsbygoogle\.js/;
    if (adsAllowed(path)) assert.match(html, adScript);
    else assert.doesNotMatch(html, adScript, `${path} must not load Google-served ads`);
    assert.doesNotMatch(html, /boot-loader/);
  }
  assert.equal(titles.size, Object.keys(PUBLIC_PAGES).length);
  for (const file of ["privacy.html", "terms.html"]) {
    const html = await read(file);
    assert.match(html, /<time datetime="2026-11-22">November 22, 2026<\/time>/i);
    assert.match(html, /href="mailto:[^"]+"/);
    assert.match(html, /DualLens project team on GitHub/);
  }
  for (const file of ["404.html", "movie-shell.html"]) {
    const html = await read(file);
    assert.doesNotMatch(html, /adsbygoogle\.js/);
    assert.match(html, /name="robots" content="noindex, follow"/);
    assert.doesNotMatch(html, /rel="canonical"/);
  }
  const movieRedirects = (await read("_redirects")).trim().split(/\r?\n/).filter((rule) => rule.startsWith("/movie/"));
  assert.deepEqual(movieRedirects, ["/movie/:id/ /movie/:id 301", "/movie/:id /movie-shell 200"]);
  const html = await read("index.html");
  const schema = JSON.parse(html.match(/<script id="duallens-schema" type="application\/ld\+json">(.*?)<\/script>/)[1]);
  assert.deepEqual(schema["@graph"].map((item) => item["@type"]), ["WebSite", "WebApplication"]);
  for (const guide of GUIDES) {
    const url = ORIGIN + guidePath(guide);
    const page = await read(guidePath(guide).slice(1) + ".html");
    const data = JSON.parse(page.match(/<script id="duallens-article" type="application\/ld\+json">(.*?)<\/script>/)[1]);
    const [article, breadcrumbs] = data["@graph"];
    assert.equal(article["@type"], "Article");
    assert.equal(article.headline, guide.title);
    assert.equal(article.datePublished, guide.published);
    assert.equal(article.mainEntityOfPage, url);
    assert.deepEqual(breadcrumbs.itemListElement.map((item) => item.item), [ORIGIN + "/", ORIGIN + "/guides", url]);
    assert.ok(sitemap.includes(`<loc>${url}</loc><lastmod>${guide.published}</lastmod>`), `${guide.slug} lastmod`);
  }
  for (const file of ["index.html", "guides.html", "about.html", "movie-shell.html", "404.html"]) {
    assert.doesNotMatch(await read(file), /duallens-article/, `${file} must not carry Article markup`);
  }
  assert.match(await read("robots.txt"), /Sitemap: https:\/\/duallens-movies\.app\/sitemap\.xml/);
  assert.equal(await read("ads.txt"), await readFile(new URL("../public/ads.txt", import.meta.url), "utf8"));
});

test("ads are limited to substantial original guide articles", () => {
  assert.ok(GUIDES.length >= 8);
  assert.equal(new Set(GUIDES.map((guide) => guide.slug)).size, GUIDES.length);
  for (const guide of GUIDES) {
    assert.ok(guideWords(guide) >= 800, `${guide.slug} has only ${guideWords(guide)} words`);
    assert.ok(Object.hasOwn(PUBLIC_PAGES, guidePath(guide)));
    assert.equal(adsAllowed(guidePath(guide)), true);
  }
  for (const path of ["/", "/movie", "/404", "/guides", "/about", "/how-it-works", "/contact", "/privacy", "/terms"]) {
    assert.equal(adsAllowed(path), false, path);
  }
});
