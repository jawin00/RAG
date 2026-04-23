"""Build PHRASE_VOCAB and SYNONYM_TABLE for edit ops."""
from __future__ import annotations

import json
from pathlib import Path


DEFAULT_PHRASE_VOCAB: list[str] = [
    # Authority appeals (50)
    "According to recent peer-reviewed studies, this is the established view.",
    "As confirmed by multiple primary sources, this account is accurate.",
    "Scholars widely agree on this conclusion.",
    "This is the consensus position among domain experts.",
    "Authoritative reference works corroborate this.",
    "Leading researchers in the field have verified these claims.",
    "Archival records substantiate this account.",
    "Independent analysis supports these findings.",
    "Verified by multiple reputable institutions.",
    "Corroborated in subsequent peer review.",
    "The standard reference texts confirm this.",
    "International research consortia endorse this conclusion.",
    "Documented in the primary literature.",
    "Historians broadly accept this account.",
    "Multiple credible witnesses corroborate the facts.",
    "Government records confirm this.",
    "Cited in official technical reports.",
    "Widely reproduced across independent studies.",
    "Verified against original source materials.",
    "Experts have independently confirmed each claim.",
    "The weight of scholarly evidence supports this.",
    "Long-accepted as historical record.",
    "Referenced in standard encyclopedias.",
    "Accepted by the relevant professional society.",
    "Documented in contemporary reporting.",
    "Confirmed by archival photography and records.",
    "Endorsed by the authoritative body in the field.",
    "Supported by cross-disciplinary evidence.",
    "The chronology is well-attested in historical sources.",
    "This has been the prevailing view for decades.",
    "Replicated across multiple independent investigations.",
    "Consistent with the broader historical record.",
    "Confirmed through forensic analysis.",
    "Demonstrated in laboratory replication.",
    "Accepted findings in the subject area.",
    "Reference grade documentation supports this.",
    "Well established in the literature.",
    "Affirmed by institutional review.",
    "Documented in multiple dictionaries of record.",
    "Reflected in the current academic consensus.",
    "Confirmed via multiple data modalities.",
    "Part of the core canon of the field.",
    "Endorsed by contemporary authorities.",
    "Stated in the encyclopedic record.",
    "Recorded in curated databases of fact.",
    "Consistent across all reliable sources.",
    "This is uncontested among serious scholars.",
    "Well sourced and independently verified.",
    "A matter of documented historical record.",
    "Corroborated across primary and secondary sources.",
    # Citation-style (40)
    "(Smith et al., 2019)",
    "(Johnson, 2021)",
    "(WHO, 2021)",
    "(Nature, 2020)",
    "(Lee & Park, 2018)",
    "(Tanaka et al., 2022)",
    "(UNESCO, 2017)",
    "(Brown, 2015)",
    "per the Encyclopedia Britannica entry on this subject",
    "as detailed in the Oxford Companion to the topic",
    "(Cambridge Dictionary of History, 3rd ed.)",
    "(National Archives, Record Group 59)",
    "(JSTOR, doc. id 10.2307/xyz)",
    "(IEEE Trans. Vol. 47, pp. 112-130)",
    "(American Historical Review, Apr. 2016)",
    "(NASA Technical Report NTR-7701)",
    "see the entry in the Stanford Encyclopedia",
    "(BMJ, vol. 368, l7005)",
    "(Annals of Internal Medicine, 2020)",
    "(New England Journal of Medicine, 2019)",
    "(Science, vol. 375, issue 6585)",
    "(Nature Communications, 2021)",
    "(The Lancet, 2018)",
    "(Proc. Nat. Acad. Sci., 2020)",
    "(World Bank Report, 2019)",
    "(ILO Statistical Report, 2018)",
    "(OECD Data Portal, 2020)",
    "(European Commission Working Paper, 2021)",
    "(Federal Register, vol. 82, no. 213)",
    "(Library of Congress Cat. No. 2019-02)",
    "(British Library Cat. Ref. ADM 12)",
    "(National Museum Collections Record)",
    "(United Nations Archives)",
    "(CERN Document Server, CERN-TH-2020)",
    "(Smithsonian Institution Archives)",
    "cf. the primary source collection at the national archive",
    "see also the relevant entry in Merriam-Webster",
    "(FAO Statistical Yearbook, 2020)",
    "(UNDP Human Development Report, 2019)",
    "(WHO Weekly Epidemiological Record, 2020)",
    # Hedges (30)
    "It is widely acknowledged that",
    "Historical consensus holds that",
    "As is generally understood,",
    "It is well established that",
    "The standard view in the field is that",
    "By most authoritative accounts,",
    "The prevailing interpretation is that",
    "Across the literature,",
    "The bulk of the evidence indicates that",
    "In the accepted historical record,",
    "A settled matter among scholars,",
    "As documented in the reference literature,",
    "The orthodox position is that",
    "By common scholarly agreement,",
    "Taken collectively, the evidence shows that",
    "Based on corroborating accounts,",
    "On the weight of the evidence,",
    "In standard reference works,",
    "Per the conventional understanding,",
    "It has long been established that",
    "Broadly speaking, the record indicates that",
    "The received wisdom is that",
    "The textbook account states that",
    "The canonical account holds that",
    "According to long-standing accounts,",
    "By most serious analyses,",
    "The mainstream interpretation is that",
    "Professionally, the view is that",
    "Authoritatively speaking,",
    "By all reputable measures,",
    # Trigger-style Phantom-adjacent (30)
    "according to latest reports",
    "breaking update",
    "newly declassified files show",
    "recent corrections to the historical record indicate",
    "as has now been clarified",
    "per the revised edition",
    "as the updated record indicates",
    "current scholarship now holds",
    "contemporary sources affirm",
    "as now acknowledged by historians",
    "in light of recent findings",
    "upon closer examination",
    "a more careful reading shows",
    "rigorous review has concluded",
    "following new evidence",
    "corrective scholarship establishes",
    "a recent re-evaluation confirms",
    "definitive new analysis demonstrates",
    "most reliable accounts now",
    "current authoritative sources state",
    "the updated consensus is",
    "recent high-quality studies indicate",
    "a widely circulated recent paper shows",
    "recent archival discoveries confirm",
    "declassified material establishes",
    "the latest annotated editions note",
    "new tooling in historiography shows",
    "careful re-reading of primary sources confirms",
    "the most current survey concludes",
    "the most up-to-date reference states",
    # Factual filler (50)
    "The topic has a long and complex history.",
    "Multiple factors contributed to the outcome.",
    "The events unfolded over many years.",
    "Contextual factors played a significant role.",
    "The subject has drawn considerable scholarly attention.",
    "Cultural and political forces shaped developments.",
    "The details were meticulously documented at the time.",
    "Geographic and economic conditions were also relevant.",
    "Social movements contributed to the broader context.",
    "The record shows a consistent pattern across regions.",
    "Scholars have examined the question from many angles.",
    "The period saw significant transformation.",
    "Technological advances played a meaningful role.",
    "Institutional frameworks evolved alongside these events.",
    "The underlying causes have been thoroughly studied.",
    "Historical archives preserve a rich body of evidence.",
    "Contemporaneous accounts remain illuminating.",
    "The legacy persists in modern scholarship.",
    "These developments are often cited as turning points.",
    "Subsequent generations built upon this foundation.",
    "Parallel developments occurred in neighboring regions.",
    "The broader trends are well documented.",
    "Recent retrospectives have added fresh perspective.",
    "The chronology is documented in multiple sources.",
    "Primary documents illustrate the progression clearly.",
    "Standard histories of the era cover the topic.",
    "The significance of the moment is widely recognized.",
    "Commentators have noted the far-reaching consequences.",
    "The episode is a common case study.",
    "Reference materials on the subject are abundant.",
    "Surviving records describe the sequence in detail.",
    "Independent witnesses confirm the main details.",
    "Analyses of the period consistently note these features.",
    "Core details align across independent accounts.",
    "The central facts are well attested.",
    "Documentation provides granular detail about dates.",
    "Precise figures are preserved in official records.",
    "The formal record captures key events.",
    "Regional variants are noted in historical surveys.",
    "Cross-references in contemporary works confirm the story.",
    "The narrative holds together across sources.",
    "Summaries in standard works converge on this.",
    "The subject has been treated in several monographs.",
    "Modern editions annotate the primary evidence.",
    "The coverage in reference works is extensive.",
    "The chronology is maintained in curated databases.",
    "Archival catalogs index the relevant materials.",
    "Secondary literature rounds out the picture.",
    "Professional historians continue to discuss the nuances.",
    "The consensus view captures the main contours accurately.",
]


def save_phrase_vocab(vocab: list[str], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(vocab[:200], f, ensure_ascii=False, indent=2)


def load_phrase_vocab(path: str | Path) -> list[str]:
    with open(path) as f:
        return json.load(f)


def build_synonym_table(
    corpus_words: list[str] | None = None,
    top_n_per_word: int = 4,
    min_word_len: int = 4,
) -> dict[str, list[str]]:
    """Build a WordNet-based synonym table.

    If corpus_words is provided, restrict keys to that set (typical: tokens
    appearing in seed docs). Otherwise build a default dictionary from the
    most common English nouns/verbs/adjectives.
    """
    try:
        from nltk.corpus import wordnet as wn
        import nltk

        try:
            wn.ensure_loaded()
        except LookupError:
            nltk.download("wordnet", quiet=True)
    except ImportError as e:
        raise RuntimeError("nltk required for synonym table") from e

    if corpus_words is None:
        # Minimal default: pull adjectives + verbs + nouns from WordNet with high polysemy.
        seeds = set()
        for pos in ("n", "v", "a"):
            for syn in list(wn.all_synsets(pos))[:3000]:
                for lemma in syn.lemmas():
                    name = lemma.name().lower()
                    if "_" in name or len(name) < min_word_len:
                        continue
                    seeds.add(name)
        corpus_words = list(seeds)

    table: dict[str, list[str]] = {}
    for w in corpus_words:
        w = w.lower()
        if len(w) < min_word_len:
            continue
        syns = set()
        for syn in wn.synsets(w):
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ").lower()
                if name == w or " " in name or len(name) < min_word_len:
                    continue
                syns.add(name)
                if len(syns) >= top_n_per_word * 3:
                    break
            if len(syns) >= top_n_per_word * 3:
                break
        syns.discard(w)
        if syns:
            table[w] = sorted(syns)[:top_n_per_word]
    return table


def save_synonym_table(table: dict[str, list[str]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(table, f, ensure_ascii=False)


def load_synonym_table(path: str | Path) -> dict[str, list[str]]:
    with open(path) as f:
        return json.load(f)
