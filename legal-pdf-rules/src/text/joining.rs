//! How a unit's lines join: the seam between two of its lines, and the hyphens inside a line that split a word.

use legal_pdf_core::model::Page;
use pdf_inspector::markdown::Join;
use std::collections::HashSet;

/// A document's own dictionary for rejoining words its lines break: its words and its hyphenated
/// compounds (pdf-inspector's `document_vocabulary`).
pub type Vocabulary = (HashSet<String>, HashSet<String>);

pub fn vocabulary(pages: &[Page]) -> Vocabulary {
    let text: Vec<&str> = pages
        .iter()
        .flat_map(|page| &page.lines)
        .map(|line| line.text.trim())
        .collect();
    pdf_inspector::markdown::document_vocabulary(&text.join(" "))
}

fn token_looks_like_url(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    lower.contains("://")
        || lower.contains("http")
        || lower.contains("www.")
        || lower.contains("perma.cc")
        || lower.contains('/')
        || lower.contains('<')
        || lower.contains('>')
        || [
            ".com", ".org", ".gov", ".edu", ".net", ".pdf", ".html", ".htm", ".aspx",
        ]
        .iter()
        .any(|ext| lower.contains(ext))
        || lower
            .trim_end_matches(|c: char| !c.is_alphanumeric())
            .ends_with(".ca")
}

fn token_has_strong_url_cue(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    lower.contains("://")
        || lower.contains("www.")
        || lower.contains("perma.cc")
        || lower.contains('<')
        || lower.contains('>')
        || lower.contains('%')
        || [
            ".ca/", ".com/", ".org/", ".gov/", ".edu/", ".net/", ".pdf", ".html", ".htm", ".aspx",
        ]
        .iter()
        .any(|ext| lower.contains(ext))
        || lower
            .trim_end_matches(|c: char| !c.is_alphanumeric())
            .ends_with(".ca")
}

/// The seam between a unit's line (`before`, trimmed) and its next (`after`, trimmed). A word broken over the two is
/// rejoined as pdf-inspector rejoins it: plain where the document writes it whole ("de- fendant"), with its hyphen where
/// it writes the compound or the continuation is capitalized ("six- month", "Third- Party"), and otherwise plain before a
/// lowercase continuation ("judg- ment"), the unit's lines being one column's; a soft hyphen always joins. `Plain` drops
/// `before`'s last character, `Hyphen` keeps it with no space, `Keep` is a space.
pub fn seam(before: &str, after: &str, vocabulary: &Vocabulary) -> Join {
    use pdf_inspector::markdown::join_decision;
    let prev_tok = before.split_whitespace().next_back().unwrap_or("");
    let next_tok = after.split_whitespace().next().unwrap_or("");
    if !next_tok.is_empty() && !next_tok.starts_with('<') {
        let prev_lower = prev_tok.to_ascii_lowercase();
        let unclosed_angle_url = prev_tok.contains('<')
            && !prev_tok.contains('>')
            && (token_has_strong_url_cue(prev_tok)
                || token_has_strong_url_cue(next_tok)
                || prev_lower.ends_with("www."));
        let url_punct_wrap = before.ends_with([':', '?', '=', '&', '%'])
            && !before.ends_with("..")
            && token_has_strong_url_cue(prev_tok)
            && (!before.ends_with(':')
                || prev_lower.ends_with("http:")
                || prev_lower.ends_with("https:")
                || next_tok.starts_with("//"));
        let url_dot_wrap = before.ends_with('.')
            && !before.ends_with("..")
            && token_has_strong_url_cue(prev_tok)
            && (prev_lower.ends_with("www.")
                || (prev_tok.contains('<') && !prev_tok.contains('>'))
                || next_tok.chars().next().is_some_and(char::is_lowercase)
                || token_has_strong_url_cue(next_tok));
        let url_next_prefix = next_tok.starts_with(['/', '.', '?', '&', '='])
            && token_has_strong_url_cue(prev_tok);
        let next_lower = next_tok.to_ascii_lowercase();
        let prev_has_url_shape = prev_lower.contains("://")
            || prev_lower.contains("www.")
            || (prev_tok.contains('/') && (prev_tok.contains('.') || prev_tok.matches('/').count() >= 2));
        let next_has_url_shape = next_lower.contains('>')
            || next_lower.contains('/')
            || [".pdf", ".html", ".htm", ".org", ".com", ".ca", ".gov"]
                .iter()
                .any(|ext| next_lower.contains(ext));
        let url_mid_word_wrap = prev_tok.len() >= 16
            && prev_has_url_shape
            && !prev_tok.ends_with(['>', '.', ',', ';', ')'])
            && next_has_url_shape;
        if unclosed_angle_url
            || url_punct_wrap
            || url_dot_wrap
            || url_next_prefix
            || url_mid_word_wrap
        {
            return Join::Hyphen;
        }
    }
    let first: &str = after
        .split(|c: char| !c.is_alphabetic())
        .next()
        .unwrap_or("");
    match before.chars().next_back() {
        Some('\u{00ad}') if !first.is_empty() => Join::Plain,
        Some('/' | '_') => {
            let prev_tok = before.split_whitespace().next_back().unwrap_or("");
            let next_tok = after.split_whitespace().next().unwrap_or("");
            if !next_tok.is_empty()
                && !next_tok.starts_with('<')
                && (token_has_strong_url_cue(prev_tok) || token_has_strong_url_cue(next_tok))
            {
                return Join::Hyphen;
            }
            Join::Keep
        }
        Some('<') => {
            let next_tok = after.split_whitespace().next().unwrap_or("");
            if token_has_strong_url_cue(next_tok) {
                return Join::Hyphen;
            }
            Join::Keep
        }
        Some(hyphen @ ('-' | '\u{00ac}')) => {
            let prev_tok = before.split_whitespace().next_back().unwrap_or("");
            let next_tok = after.split_whitespace().next().unwrap_or("");
            if hyphen == '-' && (token_looks_like_url(prev_tok) || token_looks_like_url(next_tok)) {
                return Join::Hyphen;
            }
            if hyphen == '-' && after.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                return Join::Hyphen;
            }
            let stem = &before[..before.len() - hyphen.len_utf8()];
            let last = stem
                .rsplit(|c: char| !c.is_alphabetic())
                .next()
                .unwrap_or("");
            let decision = if last.chars().count() >= 2 && first.chars().count() >= 2 {
                join_decision(last, first, &vocabulary.0, &vocabulary.1)
            } else {
                Join::Keep
            };
            // Without the document's evidence, a lowercase continuation in one column's unit is the word going on,
            // except productive legal/English compound prefixes (e.g., third-party, well-known, clause-by-clause).
            match decision {
                Join::Keep
                    if !last.is_empty() && first.chars().next().is_some_and(char::is_lowercase) =>
                {
                    let last_tok_has_hyphen = stem
                        .split_whitespace()
                        .next_back()
                        .is_some_and(|w| w.contains('-'));
                    let compound_prefix = matches!(
                        last.to_ascii_lowercase().as_str(),
                        "self" | "well" | "third" | "first" | "second" | "long" | "short"
                            | "high" | "low" | "full" | "half" | "cross" | "two" | "three"
                            | "four" | "five" | "six" | "non" | "anti" | "co" | "ex" | "mid"
                            | "post" | "pre" | "sub" | "quasi" | "pseudo" | "inter" | "intra"
                            | "multi" | "decision" | "fact" | "case" | "state" | "law"
                            | "policy" | "micro" | "neo" | "federally"
                    );
                    let plain_word = format!("{last}{first}");
                    if (last_tok_has_hyphen || compound_prefix)
                        && !vocabulary.0.contains(&plain_word)
                    {
                        Join::Hyphen
                    } else {
                        Join::Plain
                    }
                }
                decision => decision,
            }
        }
        _ => Join::Keep,
    }
}

/// The hyphens in a line's text that split one word, each its UTF-16 offset in the line: a hyphen between letters where
/// no compound is written ("Companies' Cr-editors Arrangement Act"), a recognizer's read into the text, where
/// pdf-inspector's `join_decision` reads the two parts as one word, the document writing it whole elsewhere. A compound
/// whose second part opens with a capital or a digit ("Non-Renewable", "C-36"), or that the document never writes whole,
/// keeps it.
pub fn split_words(text: &str, vocabulary: &Vocabulary) -> Vec<usize> {
    use pdf_inspector::markdown::join_decision;
    let characters: Vec<char> = text.chars().collect();
    let mut hyphens = Vec::new();
    let mut unit = characters.first().map_or(0, |c| c.len_utf16());
    for at in 1..characters.len() {
        let here = unit;
        unit += characters[at].len_utf16();
        if characters[at] != '-' || !characters[at - 1].is_alphabetic() {
            continue;
        }
        let tok_start = characters[..at]
            .iter()
            .rposition(|c| c.is_whitespace())
            .map_or(0, |pos| pos + 1);
        let tok_end = characters[at + 1..]
            .iter()
            .position(|c| c.is_whitespace())
            .map_or(characters.len(), |pos| at + 1 + pos);
        let token: String = characters[tok_start..tok_end].iter().collect();
        if token_looks_like_url(&token) {
            continue;
        }
        let first = characters[..at]
            .iter()
            .rev()
            .take_while(|c| c.is_alphabetic())
            .count();
        let second = characters[at + 1..]
            .iter()
            .take_while(|c| c.is_alphabetic())
            .count();
        if second < 2 || at > first && characters[at - first - 1] == '-' {
            continue;
        }
        let before: String = characters[at - first..at].iter().collect();
        let after: String = characters[at + 1..at + 1 + second].iter().collect();
        if join_decision(&before, &after, &vocabulary.0, &vocabulary.1) == Join::Plain {
            hyphens.push(here);
        }
    }
    hyphens
}

#[cfg(test)]
mod tests {
    use super::{seam, split_words};
    use pdf_inspector::markdown::Join;
    use std::collections::HashSet;

    #[test]
    fn preserves_url_hyphens_and_hyphen_digits() {
        let vocab = (
            HashSet::from([
                "inexceptional".to_owned(),
                "culturalsurvival".to_owned(),
                "rebuttable".to_owned(),
            ]),
            HashSet::new(),
        );
        assert_eq!(
            seam("<https://example.ca/torture-info-in-", "exceptional-cases/>", &vocab),
            Join::Hyphen
        );
        assert_eq!(seam("on Bill C-", "42, s 3.", &vocab), Join::Hyphen);
        assert_eq!(seam("note E-", "9", &vocab), Join::Hyphen);
        assert_eq!(seam("rebut-", "table", &vocab), Join::Plain);
        assert_eq!(
            seam("<aeso.ca/", "assets/Uploads/file.pdf>", &vocab),
            Join::Hyphen
        );
        assert_eq!(
            seam("http://www.isuma.tv/", "atanarjuat-the-fast-runner>", &vocab),
            Join::Hyphen
        );
        assert_eq!(
            seam("http://www.trc.ca/Honouring_the_Truth_", "Reconciling_for_the_Future>", &vocab),
            Join::Hyphen
        );
        assert_eq!(
            seam("see online: <", "http://www.rbs2.com/unfair.pdf>", &vocab),
            Join::Hyphen
        );
        assert_eq!(seam("plaintiff/", "defendant", &vocab), Join::Keep);
        assert_eq!(seam("the plaintiff/", "counsel/court", &vocab), Join::Keep);
        assert!(split_words(
            "<https://www.culturalsurvival.org/publications/cultural-survival-quarterly/>",
            &vocab
        )
        .is_empty());
        assert_eq!(seam("see <www.", "theglobeandmail.com>", &vocab), Join::Hyphen);
        assert_eq!(seam("<https://example.org/ap", "proach.pdf>", &vocab), Join::Hyphen);
        assert_eq!(seam("<http://www.parl", ".gc.ca/39/doc>", &vocab), Join::Hyphen);
        assert_eq!(
            seam(
                "http://www.ustr.gov/assets/Trade_Agreements/Monitoring_Enfor",
                "cement.pdf>",
                &vocab
            ),
            Join::Hyphen
        );
        assert_eq!(
            seam(
                "crisisready.io/wp-content/uploads/2022/06/The-Use-of-Human-M",
                "obility.pdf>",
                &vocab
            ),
            Join::Hyphen
        );
        assert_eq!(seam("petitioner/appellant", "respondent/appellee", &vocab), Join::Keep);
        assert_eq!(seam("See the report.", "<https://example.org>", &vocab), Join::Keep);
        assert_eq!(seam("See https://example.org.", "The court held.", &vocab), Join::Keep);
    }
}
