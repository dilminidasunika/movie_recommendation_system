export default {
  slug: "boilerplate-plot-descriptions",
  title: "When plot descriptions say nothing: boilerplate in a million-movie catalog",
  description: "What we found when copy-pasted and empty plot descriptions started dominating recommendations, and how DualLens now detects and excludes them.",
  published: "2026-12-20",
  intro: [
    "A plot-similarity recommender is only as good as the plot descriptions it compares. In a catalog of a few thousand well-known films, almost every overview is written by someone who watched the film. In a catalog of more than a million records, that assumption breaks down. This is the story of one data problem we hit while building DualLens, and what we changed to fix it.",
  ],
  sections: [
    {
      heading: "The symptom",
      paragraphs: [
        "While testing recommendations for some little-known films, we noticed that a few searches returned strangely uniform results. The top ten were not just similar to the anchor. They were similar to each other in an unnatural way: one top-ten list after another filled with films whose overview was essentially the phrase “Mexican feature film” and little else.",
        "The plot scores for these results were extremely high, close to perfect. On paper the system was working. In practice, it was recommending films that had nothing in common except a missing description.",
      ],
    },
    {
      heading: "The cause",
      paragraphs: [
        "Many records in large open movie datasets were added in bulk. When nobody has written a proper overview, the field is often left empty, filled with a placeholder, or given a generic line that describes the record rather than the story: a country, a format, a year. The same short sentence can appear on dozens or hundreds of unrelated films.",
        "A sentence-embedding model has no way to know that text is a placeholder. It embeds “Mexican feature film” as faithfully as it embeds a detailed synopsis. Every film with that exact text gets exactly the same vector, so they all have perfect plot similarity to each other. If your anchor happens to be one of them, or your query lands near that phrase, those films take over the results.",
        "Empty overviews are a related but separate problem. Roughly one in seven records in the catalog has no overview at all. Those films never had a plot vector to begin with, so they can only be found through tags.",
      ],
    },
    {
      heading: "Why not just delete those films?",
      paragraphs: [
        "The easy fix would be to drop every film with a weak overview. We decided against it. Films with missing or boilerplate descriptions skew heavily toward exactly the titles DualLens was built to surface: older films, regional productions and obscure releases. Deleting them would quietly undo the point of a popularity-free recommender.",
        "Many of those films also have useful tags: a cast list, a director, genres, production country. They deserve to be found through the signal that works for them, even if the plot signal does not.",
      ],
    },
    {
      heading: "The fix: suppress the plot, keep the film",
      paragraphs: [
        "DualLens now builds a suppression list for plot embeddings offline, whenever the catalog is processed. A film’s plot is marked unusable if either of two conditions holds.",
      ],
      list: [
        "Its overview is flagged as thin in the database: present, but too short to describe a story.",
        "Its plot vector is identical to the vectors of at least 19 other films. Identical vectors only happen when the text is identical, and twenty or more films sharing exactly the same overview is a reliable sign of boilerplate rather than coincidence.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "At search time, a suppressed plot is treated as unavailable. It contributes nothing to the plot score, and if a suppressed film is one of your anchors, its plot is left out of the plot centroid. The film itself stays in the catalog, keeps its tags, and can still appear in results through tag similarity.",
        "After the change, the problem searches that had been dominated by boilerplate returned varied, plausible neighbours instead. We kept a test that checks those specific searches so the problem cannot silently return when the catalog or model changes.",
      ],
    },
    {
      heading: "What this means when you search",
      list: [
        "Some films show their plot score as unavailable. That usually means the overview was missing, too short, or boilerplate. Their ranking depends only on tags.",
        "If your anchor’s own overview is missing or only a line long, its plot is probably suppressed. Add a second anchor or a plot description of your own to give the plot signal something to work with.",
        "If a free-text search returns films with near-identical overviews, your wording may sit close to a common generic phrase. Add specific nouns, such as a place, a profession or an event, to move away from it.",
      ],
    },
    {
      heading: "Lessons for anyone building on open movie data",
      paragraphs: [
        "Three lessons from this generalise beyond DualLens.",
      ],
      list: [
        "High similarity is not the same as relevance. Near-perfect scores are a reason to inspect data, not to celebrate. Real films almost never have identical descriptions.",
        "Check for duplicate text before embedding. Counting identical overviews, or identical vectors after embedding, is cheap and catches the worst cases quickly.",
        "Prefer suppressing a signal over deleting a record. Missing data in one field does not make a film worthless. A system with more than one signal can route around a weak field instead of discarding the film.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "Data quality work is rarely visible in a finished product. Nobody sees the hundreds of results that no longer say “Mexican feature film”. But it is often the difference between a recommender that technically works and one that is actually useful, especially in the long tail, where data is thinnest and good recommendations matter most.",
      ],
    },
  ],
};
