export default {
  slug: "filters-vs-tags",
  title: "Filters vs tags: narrowing a search without losing good films",
  description: "DualLens filters remove films, while tags only reorder them. Learn when to use language, genre and date filters, when to use tags, and how to avoid empty results.",
  published: "2026-12-21",
  intro: [
    "DualLens gives you two ways to shape a search beyond choosing a movie or writing a plot: filters and tags. They look similar in the interface, and both can mention genres or languages, but they work in opposite ways. Filters decide which films are allowed to appear. Tags only change the order of the films that are allowed. Mixing them up is the most common reason for searches that return too little or the wrong thing.",
  ],
  sections: [
    {
      heading: "Filters are hard rules",
      paragraphs: [
        "DualLens has three filters: original language, genre and release date. Any film that fails a filter is removed before scoring. It cannot appear in the results however similar it is to your search.",
      ],
      list: [
        "Original language: choose one or more languages. A film must have been originally made in one of them.",
        "Genre: choose one or more genres. A film must have at least one of the selected genres.",
        "Release date: set a start date, an end date or both. Films with no known release date are excluded whenever a date filter is set.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "Within one filter, any selected value can match. Across filters, every filter must match. Selecting English and French with genres Thriller and Mystery means: originally English or French, and Thriller or Mystery.",
      ],
    },
    {
      heading: "Tags are soft preferences",
      paragraphs: [
        "Tag chips, such as a cast member, director, writer, keyword or production country, never remove a film. They become part of the tag query, and films that share them get a higher tag score. Films without them can still appear if their plot score, or other tags, carry them.",
        "That makes tags the safer tool when you are not sure. If you add a director as a tag, you will see that director’s films near the top, but also films by others who work in a similar way. If you could filter by director, you would only ever see that one person’s films, and nothing new.",
      ],
    },
    {
      heading: "How filtering changes what gets scored",
      paragraphs: [
        "Filters also change how DualLens finds candidates. When filters leave up to about 300,000 eligible films, DualLens scores every one of them exactly. Nothing that passes your filters is skipped. When the eligible set is larger, DualLens first gathers shortlists of the best tag and plot matches among the eligible films, then scores the shortlist exactly.",
        "For very narrow but large filters, the plot shortlist can come back too thin after filtering. In that case DualLens widens its search, and if there are still too few candidates it falls back to scoring all eligible films when that is feasible. You do not need to manage this. It is there so that a tight filter does not silently hide the best matches.",
      ],
    },
    {
      heading: "When to filter",
      list: [
        "You only watch films in certain languages. Use the original-language filter. A spoken-language tag would still let other languages through.",
        "You want a specific era. Use the date filter, for example 1960 to 1979 for a particular decade. Remember that films with unknown dates drop out.",
        "You are certain about genre. If you only want horror tonight, filter for Horror. Otherwise, consider leaving genre unfiltered and letting plot similarity find stories you would not have labelled that way.",
      ],
    },
    {
      heading: "When to use tags instead",
      list: [
        "You want to lean toward something, not require it. A production-country chip favours films from that country without excluding co-productions.",
        "You are following people. Cast and crew are only available as tags, by design, so results can include their collaborators.",
        "You are exploring. Tags keep the door open for good matches that miss one of your preferences.",
      ],
    },
    {
      heading: "Avoiding empty or tiny result sets",
      paragraphs: [
        "Because filters combine with “and”, each extra filter can shrink the eligible set sharply. A Tamil-language science-fiction film released before 1970 may simply not exist in the catalog. When a search returns nothing, DualLens offers to clear the strict filters so you can see what the rest of the search finds.",
      ],
      list: [
        "Add filters one at a time, and search after each.",
        "If results thin out, remove the narrowest filter first: usually a short date range or a rare language.",
        "Replace a genre filter with a genre tag. You keep the preference without losing films that are tagged differently.",
        "Widen the date range by a decade. Release dates for older films are often approximate or missing.",
      ],
    },
    {
      heading: "A worked example",
      paragraphs: [
        "Say you want Korean films with a strong revenge story. We tried two approaches on DualLens in December 2026, both with the same plot description: “A man seeks revenge on the people who murdered his family and destroyed his life.”",
        "The strict approach set original language to Korean, genre to Crime, and left the slider at 50%. Choosing a genre filter also adds that genre as a tag, so every Crime film got the same tag boost, and that boost did most of the ranking. The top five, led by Female Tazza (2021) and Hit Man (2022), all had a tag score of about 0.71 but plot scores of only 0.33 to 0.40. The list was a mix of Korean crime stories about gambling, phishing rings and kidnapping. Some involved revenge, but many did not.",
        "The flexible approach kept the Korean language filter, dropped the genre filter, added a revenge keyword chip and set the slider to 70% plot. Nearly every overview in the top ten was about revenge, including Sympathy for Mr. Vengeance (2002), Oldboy (2003) and 26 Years (2012), along with older films such as The Golden Belt (1976). Many of these are tagged Action, Thriller or Drama rather than Crime, so the genre filter had shut them out. The two top-ten lists did not share a single film.",
      ],
    },
    {
      heading: "",
      paragraphs: [
        "As a rule: filter for what you will not compromise on, tag for what you would like, and let the plot and tag scores sort out the rest.",
      ],
    },
  ],
};
