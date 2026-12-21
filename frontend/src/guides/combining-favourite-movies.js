export default {
  slug: "combining-favourite-movies",
  title: "Searching with several favourite movies at once",
  description: "How DualLens combines multiple anchor movies into one search, when that produces great results, and when it quietly goes wrong.",
  published: "2026-12-21",
  intro: [
    "One anchor movie gives DualLens a clear target. Several anchors give it a richer picture of your taste, but only if the films have something in common. This guide explains how multiple anchors are combined and how to choose them so the combination helps rather than hurts.",
  ],
  sections: [
    {
      heading: "How anchors are combined",
      paragraphs: [
        "When you add more than one movie, DualLens builds a single query for each signal by averaging.",
        "For the plot signal, it takes each anchor’s overview embedding and computes their average, then rescales the result to unit length. That average is called a centroid: a point in the middle of your anchors. Films whose overviews sit near that middle point score highest.",
        "For the tag signal, it takes each anchor’s tag vector, scales each one to the same length so a film with a huge cast does not outweigh one with a short cast list, and averages them. Tokens that several anchors share end up with more weight than tokens only one anchor has. If you also add tag chips, they are combined with this average as a separate part of the tag query.",
        "If you add a free-text plot description too, DualLens blends it half and half with the anchors’ plot centroid.",
      ],
    },
    {
      heading: "Why averaging works when anchors agree",
      paragraphs: [
        "Suppose you add three slow-burning detective stories set in small towns. Their overview vectors will already sit near each other. The centroid lands in the same region and is, if anything, a cleaner description of that region than any single film, because the quirks of each individual overview partly cancel out. Results tend to be films that share the common thread: an investigation, a small community, a hidden past.",
        "The tag side behaves similarly. Shared genres and keywords are reinforced, while one-off details such as a particular actor matter less. You get results that reflect what the anchors have in common, which is usually what you meant by adding them together.",
      ],
    },
    {
      heading: "Why averaging fails when anchors disagree",
      paragraphs: [
        "Now suppose you add a space adventure, a romantic comedy and a war documentary because you like all three. Their vectors point in very different directions. The average of very different directions is a point that is not especially close to any of them. It can sit in a bland middle region of the space where generic overviews live.",
        "The results in this case are often disappointing in a specific way: they are not like any of your anchors, and their plot scores are low across the board. The system did exactly what you asked. It found films that sit between your favourites. There just is not much there.",
        "A rule of thumb: if you would not describe your anchors with one sentence, do not search with them together. Run one search per anchor instead, or group anchors by what they share.",
      ],
    },
    {
      heading: "Both cases on the real catalog",
      paragraphs: [
        "We tried both kinds of anchor set on DualLens in December 2026, with the slider at the default 50%.",
        "For an agreeing set we used three investigations of serial killers: Zodiac (2007), Memories of Murder (2003) and Prisoners (2013). The top result was The Zodiac (2005), a smaller film about the same real case. Below it were Black Dove (2026), Mud Flat Murders (2021) and The Boston Strangler (2006). Most of the top ten were about a detective hunting a killer, and plot scores ran from about 0.57 to 0.74.",
        "For a disagreeing set we used Interstellar (2014), Notting Hill (1999) and the First World War documentary They Shall Not Grow Old (2018). The top ten was mostly documentaries and essay films: a short about exploring the old mines of Cornwall (The Lost Boys of Carbis Bay, 2025), a film about everyday life around Auschwitz today (After, 2012), and a 1945 documentary about Britain returning to normal life after the war. None of them is much like any of the three anchors, and plot scores were lower, about 0.47 to 0.56. That is the bland middle region in practice.",
      ],
    },
    {
      heading: "Choosing good anchor sets",
      list: [
        "Pick anchors that share the quality you care about. If you like the tone of three films, choose three with that tone, even if their genres differ.",
        "Two or three anchors is usually enough. More anchors make the centroid more stable, but also blur it if they are not tightly related.",
        "Mix famous and obscure anchors. A famous film with a detailed overview gives the centroid a strong direction. An obscure film you love pulls it toward the corner of the catalog you want to explore.",
        "Check each anchor has data. Open the anchor’s detail panel: if it has no overview, or only a one-line one, it will not contribute to the plot side of the query. If it lists no cast, crew or keywords, it will not contribute to the tag side.",
      ],
    },
    {
      heading: "Anchors with missing or boilerplate plots",
      paragraphs: [
        "Some catalog records have overviews that are empty, extremely short, or copied across many unrelated films. DualLens marks those plots as unusable and leaves them out of the plot centroid. If all your anchors are in that situation, the search runs on tags alone. If only some are, the plot centroid is built from the rest.",
        "This protects your results from a common failure: one anchor with a generic description dragging the whole centroid toward thousands of films that share that same generic text.",
      ],
    },
    {
      heading: "Using tags to steer a multi-anchor search",
      paragraphs: [
        "Tag chips are a good way to sharpen a set of anchors without adding another film. If your anchors are three heist films and you particularly want the ones set in Europe, add a production country chip. If you want the ones with a strong score, add a composer you like. The chip becomes part of the tag query and pulls results toward films that have it.",
        "Chips can also rescue a disagreeing set. If you really do want something between a space adventure and a romantic comedy, add a keyword like “love” or “space” and move the slider toward tags. The tag query then has something concrete to match even when the plot centroid is vague.",
      ],
    },
    {
      heading: "An iterative way to search",
      list: [
        "Start with the single film that best represents what you want.",
        "Scan the results and open any that look right.",
        "Add the best one as a second anchor and search again. The centroid now sits between two films you know you like.",
        "Repeat once more if the results keep improving. Stop when new anchors stop changing the list.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "This builds an anchor set that is coherent by construction, because each new anchor was already close to the previous ones. It is the most reliable way to get from one favourite film to a list of genuinely related ones, especially in the long tail where you cannot rely on name recognition to judge results.",
      ],
    },
  ],
};
