export default {
  slug: "inside-the-tag-signal",
  title: "Inside the tag signal: cast, crew, keywords and why specific tags matter",
  description: "How DualLens turns genres, cast, crew and keywords into a searchable tag signal, why specific tags change results more than broad ones, and how to pick tag chips that improve results.",
  published: "2026-12-21",
  intro: [
    "The tag signal is the half of DualLens that ignores the story and looks at facts: who made a film, who is in it, where it was produced, what language it is in, and which keywords describe it. It sounds simple. Building it for more than a million films turned out to involve some careful choices, and knowing them helps you pick better tags when you search.",
  ],
  sections: [
    {
      heading: "From names to tokens",
      paragraphs: [
        "Each film’s tags are turned into tokens. Names are lowercased and stripped of spaces and punctuation, so “Clint Eastwood” becomes a single token rather than two separate words. That matters: without it, every actor named Clint and every actor named Eastwood would partly match.",
        "Tokens are also kept apart by field group, described below. Action as a genre and action as a keyword fall in different groups, so they are treated as different things, and so are a person credited as director and the same person credited as a writer. Fields inside the same group share one vocabulary, though. Someone credited as a writer on one film and as a producer on another still counts as a shared tag between those films.",
      ],
    },
    {
      heading: "Nine fields in three groups",
      paragraphs: [
        "DualLens uses nine tag fields, processed in three groups.",
      ],
      list: [
        "Cast members, genres, spoken languages and production countries.",
        "Producers, writers and music composers.",
        "Directors and keywords.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "The grouping exists because the fields are wildly different in size. There are only 19 genres in the catalog, but around two million distinct cast tokens. A single vocabulary rule for all of them does not work. If you only keep tokens that appear in many films, most actors, writers and keywords vanish, and obscure films end up with empty tag vectors. If you keep everything, the vocabulary is dominated by actors who appear in exactly one film, which adds size without adding matches. Each group has its own rule for how many films a token must appear in to be kept, so the vocabulary holds the names and keywords that recur often enough to connect films. Names below that bar are left out of the tag model, but you can still use them as tag chips, as explained below.",
      ],
    },
    {
      heading: "Why specific tags change results more than broad ones",
      paragraphs: [
        "Each film becomes a long vector with one position per token. Comparing two films with cosine similarity rewards shared tokens and normalises for how many tokens each film has, so a film with a cast of 80 does not automatically outscore one with a cast of five.",
        "DualLens does not give rare tokens extra weight. Every shared token counts the same. What differs is how many films share it. Hundreds of thousands of films have the Drama genre, so matching it lifts all of them by a similar amount and barely changes their order. A specific keyword, a regular collaborator or a distinctive composer is shared by far fewer films, so matching it moves those films ahead of the rest. When you add tag chips, the specific ones will change your results far more than the broad ones.",
      ],
    },
    {
      heading: "What happens to tags you add",
      paragraphs: [
        "Tag chips you add are converted into tokens in exactly the same way as the catalog’s tags. They form their own part of the tag query, which is combined with the tags of any anchor movies you selected.",
        "Many names are not in the tag model’s vocabulary at all, because it only keeps names that appear in enough films to connect them. That leaves out many actors, writers, directors and keywords with only a handful of credits. When you add one of those as a chip, DualLens does not ignore it. It looks the chip up directly in the catalog and gives films that have it an exact-match boost on the tag score. So adding an obscure name as a chip still works, even though the main tag model has never seen it.",
        "That lookup only happens for chips. When a name reaches the search only through an anchor movie, it counts only if it is in the vocabulary. If a particular person or keyword matters to you, add it as a chip rather than relying on the anchor to carry it.",
        "You can see this with The Babadook, whose director, Jennifer Kent, has only a few credits in the catalog. When we searched in December 2026 with The Babadook as the anchor and the slider at 100% tags, none of her other films appeared in the top ten. All ten results had exactly the same tag score, 0.40, a sign that they matched on the same few broad tags rather than on anything specific to the film. Adding Jennifer Kent as a director chip put two of her films at the top: Monster (2005), her short about a mother and a son who fears a monster in the closet, and The Nightingale (2018). Both scored above 0.6, and the rest of the list was unchanged below them.",
        "If you pick genres in the filter panel, they are also added as genre tags. The filter decides which films are eligible, and the tag nudges ranking toward films where that genre is part of a closer overall match.",
      ],
    },
    {
      heading: "Films with few or no tags",
      paragraphs: [
        "About one in nine films in the catalog ends up with no usable tag tokens at all after processing, and many more have only a genre or two. These are mostly older and more obscure titles. Their tag score is shown as unavailable, and their ranking depends on the plot signal alone.",
        "If you search mainly with tags and the slider set heavily toward tags, these films will rarely appear. That is the main reason to keep some weight on plot even in tag-driven searches: it gives sparsely tagged films a way in.",
      ],
    },
    {
      heading: "Choosing good tag chips",
      list: [
        "Prefer specific over broad. A keyword like “lighthouse” or “boarding school” does more than a genre. Use the genre filter for broad categories instead.",
        "Use crew, not just cast. Writers, composers and producers often define a film’s feel as much as its stars, and they are less likely to appear across unrelated genres.",
        "Combine one person with one theme. A director plus a keyword finds films in that director’s orbit that also share the theme, which is often more interesting than either alone.",
        "Watch the field. If a name appears as both writer and director, choose the role you care about from the suggestions.",
        "Do not stack many broad chips. Five common genres or keywords mostly add noise and dilute the specific tags in the query.",
      ],
    },
    {
      heading: "Language and country tags",
      paragraphs: [
        "Spoken language and production country are tags, and original language is a filter. They do different jobs. The original-language filter strictly limits results to films originally made in that language. A spoken-language or production-country chip only rewards films that have it, so co-productions and multilingual films can still rank well. Use the filter when you only want one language, and the chip when you want to lean toward it.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "The tag signal is the more literal of the two DualLens signals. It will not discover that two films feel alike, but it is precise and predictable. When you know exactly which people or themes you want, it is the fastest route to them.",
      ],
    },
  ],
};
