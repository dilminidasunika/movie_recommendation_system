export default {
  slug: "signal-balance-slider",
  title: "Choosing the plot and tag balance: settings that work",
  description: "What the DualLens signal balance slider actually changes, how match scores are calculated, and recommended settings for common kinds of search.",
  published: "2026-12-21",
  intro: [
    "Every DualLens search has a slider that sets how much the final ranking depends on plot similarity versus tag similarity. The default is an even split. Moving it is the single fastest way to change what kind of results you get, so it is worth understanding exactly what it does.",
  ],
  sections: [
    {
      heading: "How the combined score is calculated",
      paragraphs: [
        "For every candidate film, DualLens computes two numbers. The tag score is the cosine similarity between your tag query and the film’s tag vector. The plot score is the cosine similarity between your plot query and the film’s overview embedding. Each is kept between 0 and 1. If a film has no usable tags or no usable plot, that score counts as 0 and is shown as unavailable.",
        "The combined score is a weighted average: tag weight times the tag score, plus plot weight times the plot score. The two weights always add up to 100%. At 70% plot and 30% tags, a film with a plot score of 0.8 and a tag score of 0.4 gets 0.7 × 0.8 + 0.3 × 0.4 = 0.68.",
        "Results are sorted by that combined score. When two films tie, the one with the higher plot score comes first. Films you selected as anchors are always left out of the results.",
      ],
    },
    {
      heading: "What the slider does not do",
      paragraphs: [
        "The slider changes ranking, not eligibility. Filters for language, genre and release date decide which films can appear at all. The slider only decides the order among them. Moving it all the way to one side does not remove films that lack the other signal. It just stops rewarding that signal.",
        "The slider also does not change how either score is computed. A film’s plot score is the same at 10% plot as at 90% plot. Only its contribution to the final number changes. That is why you can move the slider and compare results without the search becoming slower or less precise.",
      ],
    },
    {
      heading: "Why the two scores are not on the same scale",
      paragraphs: [
        "In practice, tag scores and plot scores behave differently. Plot embeddings from a sentence model are fairly dense, so many unrelated overviews still have a moderate similarity, and the top plot scores in a search often sit close together. Tag vectors are sparse, so most films share nothing with your query and score near 0, while a few share several tokens and score much higher.",
        "This means a 50/50 split does not always feel balanced. With a well-tagged anchor, a handful of films with strong tag overlap can dominate the top of the list. If results look too similar in cast or crew and not enough in story, nudge the slider toward plot rather than assuming the plot signal is weak.",
      ],
    },
    {
      heading: "Recommended settings",
      paragraphs: [
        "These are starting points, not rules. Run the search, look at the scores on the top results, and adjust.",
      ],
      list: [
        "“More like this story” (anchor movie, no tags): 70–80% plot. You want films that share the premise, not necessarily the people.",
        "Following a director, writer or actor (tag chips, optionally an anchor): 70–90% tags. Plot still breaks ties between their films and collaborators’ films.",
        "Free-text plot search with no anchor and no tags: the balance has little effect, because there is no tag query. Leave it at the default.",
        "Free-text plot plus a genre or keyword chip: 60–70% plot. The chip nudges results toward the theme without overriding the story.",
        "Exploring a film’s wider family (anchor movie, looking for anything related): 50%. This is what the default is for.",
        "Anchor with a weak or missing overview: 70–100% tags. If the anchor’s overview is missing or boilerplate, only tags can find its neighbours.",
      ],
    },
    {
      heading: "Using the extremes",
      paragraphs: [
        "The ends of the slider are useful diagnostic tools. Set it to 100% plot and you see what the plot signal alone thinks is closest. Set it to 100% tags and you see the tag signal’s view. If the two lists look completely different, your search has two distinct interpretations, and you can choose the one you meant.",
        "Running both extremes on the same anchor is also a good way to learn about a film. The pure-tag list shows its creative neighbourhood: same people, same keywords, same genres. The pure-plot list shows its story neighbourhood, which often crosses languages and decades.",
        "Here is what that looked like when we tried it with Interstellar as the anchor in December 2026. At 100% plot, Prometheus (2012) came first. At 100% tags, Singularity (2016) did, and the two top-ten lists shared no films. At the default 50%, Passage to Mars (2016), a documentary about a NASA Arctic expedition, came first. It was not top on either signal, but it did reasonably well on both, with a tag score of about 0.23 and a plot score of about 0.58. Prometheus dropped to fifth, and Under the Rainbow (1999), about space explorers born in space returning to Earth, rose from eighth on the tag list to second. That is the job of the middle setting: it rewards films that are good on both counts rather than best on one.",
      ],
    },
    {
      heading: "How explanations relate to the balance",
      paragraphs: [
        "When DualLens generates explanations, it sends the explanation model only structured facts: which tags overlap with your search, the tag and plot scores, and plot excerpts. The model is instructed to use only those facts and not to invent plot details. So if a result was ranked mainly on tags, its explanation will talk about shared tags. If it was ranked on plot, the explanation will hedge about thematic similarity rather than claim specific shared scenes.",
        "Explanations are generated text and can still be wrong. Treat them as a summary of the scores, not as a review of the film.",
      ],
    },
    {
      heading: "A quick routine",
      list: [
        "Start at the default and run the search.",
        "Look at the top five results and their two scores.",
        "If they share people but not stories, move toward plot. If they share stories but feel unrelated in style or origin, move toward tags or add a tag chip.",
        "When a result looks perfect, open it and consider adding it as a second anchor. Then search again at the same balance.",
      ],
    },
  ],
};
