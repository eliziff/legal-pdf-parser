//! PDF-specific non-heading/byline filters, re-exporting format-agnostic heading normalization from `legal-structure-model`.

pub(crate) use legal_structure_model::headings::normalize_heading_hierarchy;
#[cfg(test)]
pub(crate) use legal_structure_model::headings::{classify_heading_series, HeadingSeries};

pub(crate) fn is_url_fragment_heading(text: &str) -> bool {
    let trimmed = text.trim();
    let lower = trimmed.to_ascii_lowercase();
    let wc = trimmed.split_whitespace().count();
    lower.starts_with("<http://")
        || lower.starts_with("<https://")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("<www.")
        || lower.starts_with("www.")
        || (wc <= 8
            && (lower.contains("http://")
                || lower.contains("https://")
                || lower.contains("doi.org/")))
        || (!trimmed.contains(' ')
            && (lower.ends_with(".pdf>")
                || lower.ends_with(".html>")
                || lower.ends_with(".htm>")
                || lower.ends_with(".org>")
                || lower.ends_with(".com>")
                || lower.ends_with(".ca>")))
}

pub(crate) fn is_non_heading_caption_or_speaker(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    for kw in ["table", "tableau", "figure", "fig.", "diagram", "chart", "graphique"] {
        if let Some(rest) = lower.strip_prefix(kw) {
            let ws_or_digit_boundary = rest.is_empty()
                || rest.chars().next().is_some_and(|c| c.is_whitespace() || c.is_ascii_digit());
            if ws_or_digit_boundary {
                let tok: String = rest
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                let is_num_or_num_alpha = !tok.is_empty()
                    && (tok.chars().all(|c| c.is_ascii_digit())
                        || (tok.len() >= 2
                            && tok[..tok.len() - 1].chars().all(|c| c.is_ascii_digit())
                            && tok.chars().next_back().is_some_and(|c| c.is_ascii_alphabetic())));
                let is_roman = !tok.is_empty()
                    && tok.len() <= 5
                    && tok.bytes().all(|b| matches!(b, b'i' | b'v' | b'x' | b'l' | b'c'));
                if is_num_or_num_alpha || is_roman {
                    return true;
                }
            }
        }
    }
    if trimmed.starts_with(['\u{2013}', '\u{2014}', '-'])
        && trimmed[trimmed.chars().next().map_or(0, char::len_utf8)..].starts_with(' ')
    {
        return true;
    }
    if lower.starts_with("q: ") || lower.starts_with("a: ") || (lower.starts_with("q. ") && trimmed.ends_with('?')) {
        return true;
    }
    if lower.starts_with("recommended citation")
        || matches!(lower.as_str(), "submissions" | "subscriptions")
    {
        return true;
    }
    if trimmed.ends_with(')') && !trimmed.contains('(') && words.len() <= 4 {
        return true;
    }
    let starts_with_enum = crate::text_hygiene::split_roman_prefix_bytes(trimmed).is_some()
        || words.first().is_some_and(|w| {
        let stripped = w.trim_start_matches('(').trim_end_matches(['.', ')']);
        !stripped.is_empty()
            && (w.ends_with(['.', ')']) || matches!(w.to_ascii_lowercase().as_str(), "part" | "section" | "chapter" | "article"))
            && (stripped.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                || (stripped.len() <= 4
                    && stripped.bytes().all(|b| matches!(b.to_ascii_lowercase(), b'i' | b'v' | b'x' | b'l' | b'c')))
                || (stripped.len() == 1 && stripped.bytes().all(|b| b.is_ascii_alphabetic())))
    });
    if trimmed.ends_with(':') && words.len() >= 2 && !starts_with_enum {
        let base = lower.trim_end_matches(':').trim();
        if !matches!(
            base,
            "abstract"
                | "résumé"
                | "resumé"
                | "resume"
                | "introduction"
                | "conclusion"
                | "contents"
                | "table of contents"
                | "sommaire"
                | "notes"
                | "endnotes"
        ) {
            return true;
        }
    }
    if (2..=4).contains(&trimmed.len())
        && trimmed.chars().all(|c| c.is_ascii_alphabetic())
        && !legal_structure_model::headings::is_ascii_roman(trimmed, true)
        && !matches!(lower.as_str(), "law" | "act" | "art" | "one" | "two" | "ten" | "end")
        && trimmed.chars().filter(|c| c.is_uppercase()).count() >= 2
        && !trimmed.chars().all(|c| c.is_uppercase() && matches!(lower.as_str(), "note" | "part" | "rule" | "case" | "body" | "text"))
    {
        return true;
    }
    if words.len() <= 5
        && words[0].ends_with(',')
        && words.iter().all(|w| {
            let clean = w.trim_matches(|c: char| !c.is_alphabetic());
            !clean.is_empty() && !clean.chars().any(char::is_lowercase)
        })
    {
        return true;
    }
    if let Some((head, tail)) = trimmed.split_once(':') {
        let h_trim = head.trim();
        let h_low = h_trim.to_ascii_lowercase();
        let has_honorific = ["mr. ", "mrs. ", "ms. ", "dr. ", "prof. ", "hon. ", "judge ", "justice "]
            .iter()
            .any(|p| h_low.starts_with(p));
        let tail_words = tail.split_whitespace().count();
        if has_honorific && h_trim.chars().count() <= 55 && tail_words >= 2 {
            return true;
        }
        let is_short_speaker_code = (2..=4).contains(&h_trim.len())
            && h_trim.bytes().all(|b| b.is_ascii_uppercase())
            && !matches!(
                h_trim,
                "PART" | "BOOK" | "CASE" | "NOTE" | "RULE" | "ITEM" | "STEP" | "GOAL" | "TEST" | "ACT" | "ART" | "SEC" | "CH"
            );
        if is_short_speaker_code && tail_words >= 1 {
            return true;
        }
    }
    if let Some((head, tail)) = trimmed.split_once("- ") {
        if (2..=5).contains(&head.len())
            && head.bytes().all(|b| b.is_ascii_uppercase())
            && !tail.trim().is_empty()
        {
            return true;
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() <= 12 {
        let has_byline_symbol = trimmed.ends_with(['*', '\u{2020}', '\u{2021}']);
        if has_byline_symbol && (words.len() <= 6 || looks_like_doc_author_byline(trimmed)) {
            return true;
        }
        let by_prefix = lower.starts_with("by ")
            || lower.starts_with("par ")
            || lower.starts_with("by:")
            || lower.starts_with("par:");
        if by_prefix && words.len() >= 2 && !trimmed.ends_with(['?', '!']) {
            if looks_like_doc_author_byline(trimmed) {
                return true;
            }
            const NOT_BYLINE: &[&str] = &[
                "way", "contrast", "jurisdiction", "example", "exemple", "summary", "analogy",
                "operation", "statute", "law", "agreement", "consent", "default", "comparison",
            ];
            let starts_lowercase_by = trimmed.starts_with("by ") || trimmed.starts_with("par ");
            let clean_names = words[1..].iter().all(|w| {
                let low = w.trim_matches(|c: char| !c.is_alphabetic()).to_ascii_lowercase();
                !NOT_BYLINE.contains(&low.as_str())
            });
            if starts_lowercase_by && clean_names {
                return true;
            }
        }
    }
    false
}

/// Returns true when a secondary `"title"` unit emitted by `DOC` looks like an author byline rather than a title/subtitle.
pub(crate) fn looks_like_doc_author_byline(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 90 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.contains('?') {
        return false;
    }
    if trimmed.contains(':') && !lower.starts_with("by:") && !lower.starts_with("par:") {
        return false;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if !(1..=8).contains(&words.len()) {
        return false;
    }
    let has_byline_symbol = trimmed.ends_with(['*', '\u{2020}', '\u{2021}', '\u{00A7}']);
    let last_word = words[words.len() - 1];
    let last_trim = last_word.trim_end_matches([',', ';']);
    let last_alpha_prefix = last_trim.chars().take_while(|c| c.is_alphabetic()).count();
    let last_digit_tail = &last_trim[last_trim
        .char_indices()
        .nth(last_alpha_prefix)
        .map_or(last_trim.len(), |(i, _)| i)..];
    let ends_with_name_note_num = last_alpha_prefix >= 2
        && (1..=2).contains(&last_digit_tail.len())
        && last_digit_tail.bytes().all(|b| b.is_ascii_digit());
    if (has_byline_symbol || ends_with_name_note_num) && words.len() <= 6 {
        return true;
    }

    const CREDENTIALS: &[&str] = &[
        ", jd", ", j.d.", ", ll.b.", ", llb", ", ll.m.", ", llm", ", bcl", ", b.c.l.", ", phd",
        ", ph.d.", ", q.c.", ", k.c.", ", sjd", ", s.j.d.",
    ];
    if CREDENTIALS.iter().any(|c| lower.contains(c)) {
        return true;
    }
    if (lower.starts_with("by ") || lower.starts_with("by:") || lower.starts_with("par:"))
        && (2..=6).contains(&words.len())
    {
        return true;
    }
    if (2..=4).contains(&words.len()) {
        const NON_AUTHOR_WORDS: &[&str] = &[
            "of", "the", "in", "on", "for", "to", "a", "an", "law", "review", "act", "charter",
            "code", "report", "comment", "comments", "notes", "part", "introduction",
            "conclusion", "abstract", "summary", "overview", "analysis", "rights", "justice",
            "policy", "study", "constitutional", "remedies", "journal", "volume", "issue",
            "et", "de", "du", "des", "la", "le", "les", "en", "sur", "pour", "au", "aux", "par",
            "droit", "droits", "penale", "pénale", "beyond", "reflections", "recollections",
            "after", "years", "twenty", "comedy", "tragedy", "revenge", "australian",
            "canadian", "canada", "some", "case", "cases", "public", "private", "federal",
            "national", "international", "supreme", "court", "i", "ii", "iii", "iv", "v", "vi",
        ];
        let is_all_caps_phrase = words.len() >= 3 && !trimmed.chars().any(char::is_lowercase) && !trimmed.contains(',');
        if is_all_caps_phrase {
            return false;
        }
        let mut saw_alpha = false;
        let all_name_like = words.iter().enumerate().all(|(idx, &w)| {
            if (w.eq_ignore_ascii_case("and") || w == "&") && idx > 0 && idx + 1 < words.len() {
                return true;
            }
            let core = w.trim_matches(|c: char| !c.is_alphabetic());
            if core.is_empty() {
                return false;
            }
            saw_alpha = true;
            let low = core.to_ascii_lowercase();
            if NON_AUTHOR_WORDS.contains(&low.as_str()) {
                return false;
            }
            core.chars().next().is_some_and(char::is_uppercase)
        });
        if saw_alpha && all_name_like {
            return true;
        }
    }
    false
}

