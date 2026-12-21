export default {
  slug: "plot-vs-tag-similarity",
  title: "Plot similarity vs tag similarity: two ways movies can be alike",
  description: "Two films can be alike because they tell the same kind of story or because they share people, genres and themes. Learn how DualLens measures each and when to trust which.",
  published: "2026-12-21",
  intro: [
    "Ask two friends why two movies are similar and you may get two different answers. One says both are about a heist that goes wrong. The other says both star the same actor and come from the same director. Both are right. They are just measuring different things.",
    "DualLens measures both, separately, and lets you decide how much each one matters. This guide explains what each signal actually compares, where each one is strong, and where each one fails.",
  ],
  sections: [
    {
      heading: "Plot similarity: comparing what happens",
      paragraphs: [
        "The plot signal works on the written overview of each film, the short paragraph that describes its premise. DualLens passes every overview through a sentence-embedding model, all-MiniLM-L6-v2, which turns a piece of text into a list of 384 numbers. Texts that mean similar things end up with similar lists, even when they use different words. “A thief who steals secrets from dreams” and “a con artist breaks into people’s subconscious” share almost no vocabulary, but the model places them close together.",
        "To compare two films, DualLens measures the angle between their vectors, a measure called cosine similarity. A small angle means the overviews describe related situations, conflicts or settings.",
        "When you describe a plot in your own words instead of choosing a movie, your description goes through the same model. That is why a free-text search can find films that share your idea without sharing any of your words.",
      ],
    },
    {
      heading: "Where plot similarity is strong",
      list: [
        "Premise and situation. Stories about a small town hiding a secret, a long sea voyage, or siblings reuniting after a death cluster well together.",
        "Cross-genre discoveries. A science-fiction film and a period drama can both be about isolation and memory. Plot similarity can connect them where genre tags would not.",
        "Free-text search. If you cannot name a film but can describe the story you want, plot similarity is the only signal that helps.",
      ],
    },
    {
      heading: "Where plot similarity fails",
      list: [
        "Short or generic overviews. A one-line description such as “A family drama” carries almost no information. Its vector ends up near thousands of other vague descriptions.",
        "Boilerplate text. Some catalog records share copy-pasted descriptions that say nothing about the actual film. DualLens detects and excludes many of these, as explained in our guide on boilerplate plot descriptions.",
        "Tone and style. An overview describes events, not how they feel. A grim thriller and a broad comedy about the same kidnapping can look similar on paper.",
      ],
    },
    {
      heading: "Tag similarity: comparing who and what",
      paragraphs: [
        "The tag signal ignores the story text. It looks at structured facts: genres, cast members, director, writers, producers, music composer, production countries, spoken languages and keywords. Each value becomes a token, so “Christopher Nolan” in the director field becomes one token and “Science Fiction” in the genre field becomes another. Genres and keywords are processed in separate groups, so a keyword that happens to match a genre name is not confused with the genre itself.",
        "Each film becomes a long, mostly empty vector with a count for every token it has. DualLens compares these vectors with cosine similarity as well. Films that share many tokens score highly. Every shared token counts the same, but broad ones such as the genre “Drama”, which hundreds of thousands of films have, lift so many films at once that they barely change the order. Specific shared tokens, such as a niche keyword or a regular collaborator, are what separate a few close matches from the rest.",
      ],
    },
    {
      heading: "Where tag similarity is strong",
      list: [
        "Following people. Add a director, writer, composer or actor as a tag chip and DualLens will surface their other work and the work of frequent collaborators, even for people with only a few credits. From an anchor movie alone, only people credited on enough films to be in the tag vocabulary carry over, so add the people you care about as chips.",
        "Precise themes. Keywords such as “time loop”, “heist” or “based on novel” are often more exact than a plot summary.",
        "Films with weak overviews. A film with a missing or one-line description can still have a full cast list and good keywords.",
      ],
    },
    {
      heading: "Where tag similarity fails",
      list: [
        "Sparse records. Around one in nine films in the catalog has no usable tags at all, and many more have only a genre or two. Those films rely on the plot signal.",
        "Shared people, different stories. An actor’s filmography can range from family comedy to war film. A high tag score from shared cast says nothing about tone or subject.",
        "Inconsistent keywords. Keywords are added by many contributors over many years. Two near-identical films may use different keywords for the same idea.",
      ],
    },
    {
      heading: "Why the two scores are kept separate",
      paragraphs: [
        "It would be simpler to combine plot text and tags into one big description and compare that. We deliberately did not. The two signals describe different kinds of similarity, and blending them before scoring hides which one is driving a match.",
        "Keeping them apart has three benefits. You can see both scores on every result, so you know why a film was suggested. You can change the balance between them with the slider without the system having to rebuild anything. And when one signal is missing for a film, the other can still carry it rather than both being diluted.",
      ],
    },
    {
      heading: "Reading the scores on a result",
      paragraphs: [
        "Each result shows a tag score and a plot score, each between 0 and 1. The combined score is the weighted average you set with the slider. A few patterns are worth knowing.",
      ],
      list: [
        "High tag, low plot: the film shares people, genres or keywords with your search but tells a different kind of story. Good for exploring a filmmaker’s range.",
        "Low tag, high plot: a similar story told by different people, often from a different country or decade. This is where many long-tail discoveries come from.",
        "Both high: a close match on every dimension. These are often sequels, remakes or films from the same creative team.",
        "One score unavailable: the film is missing that kind of data. Judge it on the score it has.",
      ],
    },
    {
      heading: "An example: Interstellar both ways",
      paragraphs: [
        "To see how different the two signals are, we searched DualLens with Interstellar as the only anchor in December 2026, once with the slider at 100% plot and once at 100% tags.",
        "The plot-only list was all about space travel and wormholes. Prometheus (2012) came first. Further down were The Beyond (2018), about astronauts sent through a newly discovered wormhole, and Space Chimps (2008), an animated film whose chimpanzee astronauts are launched into a wormhole. Plot scores ran from about 0.60 to 0.68, but tag scores were mostly between 0.07 and 0.16, because these films share few people or keywords with Interstellar.",
        "The tag-only list looked quite different. Singularity (2016), about an astrophysicist and his daughter travelling to an anomaly at the edge of the solar system, came first. Second was Inside ‘Interstellar’ (2015), a documentary about the making of the film, which shares many of its people. The rest were mostly small science-fiction dramas about time travel and space missions. Tag scores here were about 0.29 to 0.35.",
        "Not one film appeared in both top-ten lists. Each signal had a sensible but different idea of what “like Interstellar” means.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "Neither score predicts whether you will enjoy a film. They measure resemblance, and resemblance is only useful when you know which kind you are looking for. The next time a result surprises you, check which score put it there. That usually tells you more about the film than the combined number does.",
      ],
    },
  ],
};
