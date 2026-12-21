export default {
  slug: "writing-plot-descriptions",
  title: "How to write a plot description that finds the right movies",
  description: "Practical rules for writing a free-text plot search in DualLens: what to include, what to leave out, and examples of weak and strong descriptions.",
  published: "2026-12-21",
  intro: [
    "DualLens lets you search by describing a story in your own words instead of naming a film. It is the most flexible way to search, and also the easiest to get wrong. A vague description returns vague results. A description written the way movie overviews are written returns results that feel uncannily close.",
    "This guide explains how the plot search reads your text and gives concrete rules for writing descriptions that work.",
  ],
  sections: [
    {
      heading: "What happens to your description",
      paragraphs: [
        "Your text, between 30 and 1,000 characters, is turned into a 384-number vector by the same sentence-embedding model that processed every overview in the catalog. DualLens then looks for films whose overview vectors point in the most similar direction.",
        "Two consequences follow. First, the model compares meaning rather than exact words, so you do not need to guess the vocabulary of the original overview. Second, your description is compared against overviews, which are short, factual summaries of a premise. The closer your text is to that style, the better the comparison works.",
        "If you also add an anchor movie, DualLens blends your description and the anchor’s plot half and half into one plot query. Your description then steers the search away from or toward particular parts of the anchor’s story.",
      ],
    },
    {
      heading: "Rule 1: describe events, not opinions",
      paragraphs: [
        "Overviews describe who does what and why. They rarely say whether the film is good, slow, beautiful or underrated. Words like “masterpiece”, “mind-blowing” or “boring” add almost nothing to the vector, because few overviews contain them.",
        "Weak: “A really emotional and beautifully shot film that will make you cry.”",
        "Stronger: “After her mother’s death, a young woman returns to her fishing village and discovers letters revealing a secret second family.”",
      ],
    },
    {
      heading: "Rule 2: name a protagonist, a goal and an obstacle",
      paragraphs: [
        "Most good overviews contain three things: someone, something they want, and something in the way. If your description has all three, it will land among films with a comparable dramatic shape.",
      ],
      list: [
        "Protagonist: “a retired detective”, “two estranged brothers”, “a village schoolteacher”.",
        "Goal: “to find a missing girl”, “to win back the family farm”, “to escape the city before the border closes”.",
        "Obstacle: “a corrupt police chief”, “a drought”, “her own failing memory”.",
      ],
    },
    {
      heading: "Rule 3: setting is a strong signal",
      paragraphs: [
        "Place and period shift the results more than most people expect. “A con man in 1930s Shanghai” and “a con man in present-day Las Vegas” will return different films even though the protagonist is the same. Add a setting when it matters to you, and leave it out when it does not, so you do not narrow the search by accident.",
      ],
    },
    {
      heading: "Rule 4: one story per search",
      paragraphs: [
        "It is tempting to describe everything you are in the mood for in one go: “a heist movie, or maybe a road trip, with some romance and a twist ending.” The model will average those ideas into a single point that sits between several kinds of film and close to none of them. If you want two different things, run two searches.",
      ],
    },
    {
      heading: "Rule 5: use tags for names, plot for story",
      paragraphs: [
        "Writing “a film by Akira Kurosawa starring Toshiro Mifune” in the plot box works poorly, because overviews rarely mention directors and the model is not built to match names. Add the director and actor as tag chips instead, and keep the plot box for the story. That way each signal does the job it is good at, and you can balance them with the slider.",
        "The same goes for genre. Instead of writing “a horror movie about…”, add Horror as a genre filter or tag and describe only the premise.",
      ],
    },
    {
      heading: "Rule 6: length helps, up to a point",
      paragraphs: [
        "A single sentence of 10 to 15 words is often too thin. Two or three sentences of concrete detail, around 200 to 400 characters, usually work best. Beyond that, extra detail can drift into sub-plots that pull the vector away from the core premise. If your description is getting long, ask which sentence matters most and lead with it.",
      ],
    },
    {
      heading: "Worked examples",
      paragraphs: [
        "Here is how a vague request can be rewritten into something the plot search can use.",
        "Vague: “Something like a survival movie in the snow.”",
        "Rewritten: “After their small plane crashes in a remote mountain range, a group of strangers must ration food and decide whether to wait for rescue or attempt a dangerous trek through the snow.”",
        "Vague: “A sad movie about a family drifting apart.”",
        "Rewritten: “An elderly father travels across the country to visit his adult children, only to find that each of them is too busy to spend time with him.”",
        "Vague: “A clever crime film with a twist.”",
        "Rewritten: “A small-time thief is hired to steal a painting from a private collector, but during the job he realises he is being set up to take the blame for a murder.”",
        "In each case the rewrite names people, a goal and a complication, and drops judgement words. The results move from a scattered mix of genres to films that share a recognisable premise.",
      ],
    },
    {
      heading: "What the snow example actually returned",
      paragraphs: [
        "We ran the first pair on DualLens in December 2026. The vague version, “Something like a survival movie in the snow”, returned films whose overviews are one-line notes about snow: a 1969 German documentary about skiing (Happening in Weiß), a 1918 short about children playing in the snow, a snowboarding film and a Daffy Duck cartoon. None of them is a survival story.",
        "The rewritten version put The Mountain Between Us (2017), in which two strangers are stranded on a snowy mountain after a plane crash, at the top. Broken Journey (1948), about survivors of a crash on an Alpine glacier deciding whether to wait for help, came third. Further down were The Wolves (2022), about a plane crash in the Siberian ice fields, and Family Flight (1972), about a family forced to cooperate after their plane crash-lands in the wilderness. Almost every film in the top ten was a crash or stranding story.",
        "One detail surprised us. The vague search had the higher plot scores, around 0.68 to 0.74, against 0.54 to 0.66 for the rewritten one. A short, vague description is very close to other short, vague overviews, so it can score highly while matching nothing useful. That is why the plot score alone is not a good measure of whether your description worked.",
      ],
    },
    {
      heading: "When results still look wrong",
      list: [
        "Read the overviews, not just the scores. If the top results have one-line overviews that share a single word with your description, it is probably too general, even when the plot scores look high. Add one concrete detail and search again.",
        "Look for repeated wording. If many results seem unrelated but have near-identical overviews, you may have matched boilerplate catalog text. Rephrase with more specific nouns.",
        "Add an anchor movie. If you can think of even one film that is close to what you want, add it. The blended query is often more stable than text alone.",
        "Move the slider toward plot. If you have added tags as well, a tag-heavy balance can push plot-similar films down the list.",
      ],
    },
    {
      heading: "A note on privacy",
      paragraphs: [
        "Your description is sent to the DualLens API so it can be embedded and compared, and it may be passed to the explanation model when you request explanations. Keep personal or sensitive information out of it. A plot search never needs real names, addresses or anything about you.",
      ],
    },
  ],
};
