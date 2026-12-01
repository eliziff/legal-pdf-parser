//! The structure the moves write: the units they make, the pairer's notes over them, the pages, the outline and
//! each provision's path, as nodes over the document's text.

use crate::model::fences::Fences;
use crate::model::{Evidence, Runs, Slots};
use crate::model::{LOOK_BOLD, LOOK_CAPS, LOOK_ITALIC, WORD_DIVISION, WORD_HISTORY};
use crate::text::text_index::PdfTextIndex;
use crate::model::machine::machine::LineView;
use crate::model::machine::machine::{MARGIN, OPENING};
use crate::model::regions::{
    FURNITURE, HEADING, LINE_LABEL, NOTE, PAGE_LABEL, PROVISION, REGIONS, TABLE, TEXT,
};
use crate::model::{Place, StructureIdentity, ORIGIN};
use crate::model::Decided;
use crate::text::joining::{seam, split_words, Vocabulary};
use legal_pdf_core::model::Page;
use legal_pdf_core::{Error, Result};
use legal_structure_model::DocumentStructure;
use legal_structure_model::StructureNode;
use legal_structure_model::{
    utf16_len, ContinuationKind, NodeKind, ScalarRange, ScalarText, SourceContinuation, SourceJoin,
};
use pdf_inspector::markdown::Join;
use std::collections::{HashMap, HashSet};
use legal_structure_model::{Derivation, Origin, PrimaryRole};

pub use crate::notes_post::moved_notes;
pub(crate) use crate::headings::{
    is_non_heading_caption_or_speaker, is_url_fragment_heading, looks_like_doc_author_byline,
    normalize_heading_hierarchy,
};
use crate::lists_quotes::{classify_quote_list_units, compute_quote_overlays_for_lists};
#[cfg(test)]
pub(crate) use crate::lists_quotes::{starts_with_adj_dot_list_marker, starts_with_list_item_marker};
#[cfg(test)]
pub(crate) use crate::headings::{classify_heading_series, HeadingSeries};
#[cfg(test)]
pub(crate) use crate::notes_post::{
    detect_horizontal_next_note, detect_standalone_next_note_line, detect_swallowed_next_note,
    recover_symbolic_or_bracket_label,
};
pub(crate) use crate::text_hygiene::{
    broken_hyphenation_edits, citation_spacing_edits, is_url_open_str,
    kerning_split_roman_heading_edits, letter_spaced_small_caps_edits, pua_symbol_edits,
    spacing_diacritic_edits, unspaced_outline_heading_edits, url_internal_space_edits,
};


/// Applies `seam` between two consecutive non-empty lines, recording any dropped-hyphen manuscript edit
/// and emitting a `SourceJoin` when no space separates the two lines; returns `""` or `" "`.
#[allow(clippy::too_many_arguments)]
fn join_line_seam(
    prev_k: usize,
    prev_start: usize,
    curr_text: &str,
    curr_start: usize,
    ids: &[String],
    texts: &[String],
    vocabulary: &Vocabulary,
    edits: &mut HashMap<String, Vec<(usize, usize, String)>>,
    joins: &mut Vec<SourceJoin>,
    prev_url_open: bool,
) -> &'static str {
    let before = texts[prev_k].trim();
    let in_open_url = {
        let low_b = before.to_ascii_lowercase();
        let has_unclosed_url_angle = before.rfind('<').is_some_and(|pos| {
            let tail = &low_b[pos + 1..];
            !tail.contains('>')
                && (tail.starts_with("http")
                    || tail.starts_with("www.")
                    || tail.starts_with("doi.org")
                    || tail.starts_with("ftp://")
                    || tail.contains('/'))
        });
        let mid_url_closing = before.contains('/')
            && !before.contains('>')
            && curr_text
                .trim_start()
                .split_whitespace()
                .next()
                .is_some_and(|tok| tok.contains('>'))
            && (before.ends_with(['/', '-', '_', '.', '=', '?', '&', '%'])
                || !before.contains(' '));
        let continued_url = prev_url_open && !before.contains('>');
        has_unclosed_url_angle || mid_url_closing || continued_url
    };
    let separator = if in_open_url {
        ""
    } else {
        match seam(before, curr_text, vocabulary) {
            Join::Plain => {
                // The dropped hyphen's UTF-16 offset in its line, `before` being the line trimmed.
                let at = utf16_len(&texts[prev_k][..texts[prev_k].len() - texts[prev_k].trim_start().len()])
                    + utf16_len(before)
                    - 1;
                edits
                    .entry(ids[prev_k].clone())
                    .or_default()
                    .push((at, at + 1, String::new()));
                ""
            }
            Join::Hyphen => "",
            Join::Keep => {
                let first_w = curr_text
                    .trim_start()
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches(|c: char| !c.is_alphabetic())
                    .to_ascii_lowercase();
                let is_dash_pause_word = matches!(
                    first_w.as_str(),
                    "" | "and" | "or" | "but" | "the" | "a" | "an" | "that" | "which" | "who"
                        | "in" | "of" | "to" | "for" | "with" | "was" | "were" | "is" | "are"
                        | "they" | "he" | "she" | "it" | "all" | "particularly"
                );
                let before_word_hyphen = before.ends_with('-')
                    && before.len() >= 3
                    && before[..before.len() - 1]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_ascii_lowercase());
                let curr_starts_lower = curr_text
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_lowercase());
                if (before_word_hyphen && curr_starts_lower && !is_dash_pause_word)
                    || (curr_text.trim_start().starts_with(',')
                        && !curr_text.trim_start().starts_with(",,")
                        && before
                            .chars()
                            .next_back()
                            .is_some_and(|c| c.is_alphanumeric() || matches!(c, ')' | ']' | '\u{201D}' | '"')))
                {
                    ""
                } else {
                    " "
                }
            }
        }
    };
    if separator.is_empty() {
        joins.push(SourceJoin {
            from: prev_start,
            to: curr_start,
            separator: String::new(),
        });
    }
    separator
}

pub struct Unit {
    pub region: u8,
    /// The line whose move opened the unit, and the unit's lines as they are written.
    pub opener: usize,
    pub lines: Vec<usize>,
    pub marker: Option<(usize, usize)>,
    /// The line `marker` stands on: the unit's first, or the margin's line numbering it.
    pub marker_line: usize,
    pub label: Option<String>,
    /// A heading's level (0 for none).
    pub level: usize,
    /// The unit's last line with text, and the page it holds lines on now with where its first there starts.
    pub last: Option<usize>,
    pub page_start: Option<(usize, usize)>,
}

/// The opening token in a line's text, in UTF-16 code units: its first and past-last, leading spaces
/// skipped; with `word`, the token after it too ("PART II").
pub fn opening(text: &str, word: bool) -> Option<(usize, usize)> {
    let past = |from: usize, blank: bool| {
        from + text[from..]
            .find(|c: char| c.is_whitespace() != blank)
            .unwrap_or(text.len() - from)
    };
    let start = past(0, true);
    if start == text.len() {
        return None;
    }
    let mut end = past(start, false);
    if word {
        end = past(past(end, true), false);
    }
    Some((utf16_len(&text[..start]), utf16_len(&text[..end])))
}

/// A folio set apart as its own field of a line (a running head's title, then a tab, an em space or a wide gap, then the
/// page's number): the field at the line's end, else at its start, printing a number in a folio's few characters; and
/// the line's other fields. Each in UTF-16 code units of the line; none where the line is one field.
pub fn folio_field(text: &str) -> Option<((usize, usize), Vec<(usize, usize)>)> {
    let gap = |c: char| matches!(c, '\t' | '\u{8}' | '\u{2001}' | '\u{2002}' | '\u{2003}');
    let mut fields: Vec<(usize, usize)> = Vec::new();
    let (mut start, mut previous) = (None, ' ');
    for (at, c) in text.char_indices() {
        let breaks = gap(c) || (c == ' ' && previous == ' ');
        if breaks || c.is_whitespace() {
            if breaks {
                if let Some(from) = start.take() {
                    fields.push((from, text[..at].trim_end().len()));
                }
            }
        } else if start.is_none() {
            start = Some(at);
        }
        previous = if gap(c) { ' ' } else { c };
    }
    if let Some(from) = start {
        fields.push((from, text.trim_end().len()));
    }
    // Its letters and figures figures only, after at most a three-letter prefix ("719", "- 12 -", "E-018").
    let folio = |&(from, to): &(usize, usize)| {
        let printed: String = text[from..to]
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        let figures = printed.trim_start_matches(|c: char| c.is_alphabetic());
        text[from..to].chars().count() <= 12
            && !figures.is_empty()
            && printed.len() - figures.len() <= 3
            && figures.chars().all(|c| c.is_ascii_digit())
    };
    // A field naming the page ("Page:  2", "2  of  5") is the folio's own words, not a running head.
    let naming = |&(from, to): &(usize, usize)| {
        let word = text[from..to].trim_end_matches([':', '.']).to_lowercase();
        matches!(
            word.as_str(),
            "page" | "pages" | "pg" | "p" | "pp" | "of" | "de" | "sur" | "/" | "-"
        )
    };
    if fields.len() < 2 || fields.iter().any(naming) {
        return None;
    }
    let at = if folio(&fields[fields.len() - 1]) {
        fields.len() - 1
    } else if folio(&fields[0]) {
        0
    } else {
        return None;
    };
    let utf16 = |(from, to): (usize, usize)| (utf16_len(&text[..from]), utf16_len(&text[..to]));
    let label = utf16(fields.remove(at));
    Some((label, fields.into_iter().map(utf16).collect()))
}

fn is_drop_cap_continuation(next_lines: &[usize], texts: &[String]) -> bool {
    let mut non_empty = next_lines
        .iter()
        .copied()
        .map(|k| texts[k].trim())
        .filter(|s| !s.is_empty());
    let Some(first_trimmed) = non_empty.next() else {
        return false;
    };
    if first_trimmed.chars().next().is_some_and(char::is_lowercase) {
        return true;
    }
    let up_len = first_trimmed
        .bytes()
        .take_while(|b| b.is_ascii_uppercase())
        .count();
    if !(1..=5).contains(&up_len) {
        return false;
    }
    let tail = &first_trimmed[up_len..];
    if !tail.chars().next().is_some_and(|c| !c.is_alphabetic()) {
        return false;
    }
    let rest_after_punct = tail.trim_start_matches(|c: char| !c.is_alphabetic());
    let alpha_word = if !rest_after_punct.is_empty() {
        rest_after_punct
            .split_whitespace()
            .find(|w| w.chars().any(char::is_alphabetic))
    } else {
        non_empty
            .next()
            .and_then(|s| s.split_whitespace().find(|w| w.chars().any(char::is_alphabetic)))
    };
    alpha_word.is_some_and(|w| w.chars().any(char::is_lowercase))
}

/// Merges standalone or byline-glued 1-letter alphabetic drop-caps onto an immediately
/// following `"text"` unit on the same page that starts with a lowercase letter or a short
/// small-caps uppercase fragment followed by lowercase/mixed-case prose.
fn merge_drop_cap_units(
    units: &mut [Unit],
    unit_of: &mut [Option<usize>],
    order: &[usize],
    ids: &[String],
    texts: &[String],
    index: &PdfTextIndex,
    vocabulary: &(HashSet<String>, HashSet<String>),
    joins: &mut Vec<SourceJoin>,
) {
    fn is_single_alpha_trim(s: &str) -> bool {
        let mut cs = s.trim().chars();
        cs.next().is_some_and(char::is_alphabetic) && cs.next().is_none()
    }

    fn should_skip_empty_join(
        dc_trim: &str,
        next_lines: &[usize],
        texts: &[String],
        vocabulary: &(HashSet<String>, HashSet<String>),
    ) -> bool {
        if !matches!(dc_trim, "I" | "i" | "A" | "a" | "\u{00C0}" | "\u{00E0}" | "Y" | "y") {
            return false;
        }
        let Some(first_word) = next_lines
            .iter()
            .filter_map(|&k| texts[k].split_whitespace().next())
            .find(|w| !w.is_empty())
        else {
            return false;
        };
        let fw_alpha: String = first_word
            .chars()
            .take_while(|c| c.is_alphabetic())
            .collect();
        if fw_alpha.chars().count() < 2 {
            return false;
        }
        let lower_fw = fw_alpha.to_lowercase();
        let lower_joined = format!("{}{}", dc_trim.to_lowercase(), lower_fw);
        vocabulary.0.contains(&lower_fw) && !vocabulary.0.contains(&lower_joined)
    }

    let mut position = vec![usize::MAX; ids.len()];
    order
        .iter()
        .enumerate()
        .for_each(|(at, &k)| position[k] = at);
    let mut read: Vec<usize> = (0..units.len())
        .filter(|&u| !units[u].lines.is_empty())
        .collect();
    read.sort_by_key(|&u| position[units[u].lines[0]]);

    for i in 0..read.len() {
        let dc_u = read[i];
        if units[dc_u].lines.is_empty()
            || !matches!(REGIONS[usize::from(units[dc_u].region)], "text" | "heading")
        {
            continue;
        }
        let non_empty_positions: Vec<(usize, usize)> = units[dc_u]
            .lines
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, k)| !texts[k].trim().is_empty())
            .collect();
        let Some(&(dc_pos, dc_k)) = non_empty_positions.last() else {
            continue;
        };
        let single_line_unit = non_empty_positions.len() == 1;
        let dc_trim = texts[dc_k].trim();
        if !is_single_alpha_trim(dc_trim) {
            continue;
        }
        let Some(&next_u) = read[i + 1..].iter().find(|&&nu| {
            !units[nu].lines.is_empty()
                && !matches!(
                    REGIONS[usize::from(units[nu].region)],
                    "furniture" | "page_label" | "line_label" | "note"
                )
        }) else {
            continue;
        };
        if REGIONS[usize::from(units[next_u].region)] != "text" {
            continue;
        }
        let Some(next_k) = units[next_u]
            .lines
            .iter()
            .copied()
            .find(|&k| !texts[k].trim().is_empty())
        else {
            continue;
        };
        if !is_drop_cap_continuation(&units[next_u].lines, texts) {
            continue;
        }
        let Some(((dc_range, dc_page), (next_range, next_page))) = index
            .line(&ids[dc_k])
            .map(|f| (f.range, f.page_index))
            .zip(index.line(&ids[next_k]).map(|f| (f.range, f.page_index)))
        else {
            continue;
        };
        if dc_page != next_page {
            continue;
        }
        let skip_join = should_skip_empty_join(dc_trim, &units[next_u].lines, texts, vocabulary);
        let moved = if single_line_unit {
            std::mem::take(&mut units[dc_u].lines)
        } else {
            units[dc_u].lines.split_off(dc_pos)
        };
        for &k in &moved {
            unit_of[k] = Some(next_u);
        }
        units[next_u].lines.splice(0..0, moved);
        if !skip_join {
            joins.push(SourceJoin {
                from: dc_range.start,
                to: next_range.start,
                separator: String::new(),
            });
        }
    }

    // Recover single-letter alphabetic drop-cap lines dropped as region 0 immediately before a
    // lowercase-opening `"text"` unit on the same page.
    for (pos, &k) in order.iter().enumerate() {
        if unit_of[k].is_some() {
            continue;
        }
        let dc_trim = texts[k].trim();
        if !is_single_alpha_trim(dc_trim) {
            continue;
        }
        let Some(&next_k) = order[pos + 1..].iter().find(|&&nk| !texts[nk].trim().is_empty()) else {
            continue;
        };
        let Some(next_u) = unit_of[next_k] else {
            continue;
        };
        if REGIONS[usize::from(units[next_u].region)] != "text"
            || units[next_u].lines.first() != Some(&next_k)
            || !is_drop_cap_continuation(&units[next_u].lines, texts)
        {
            continue;
        }
        let Some(((dc_range, dc_page), (next_range, next_page))) = index
            .line(&ids[k])
            .map(|f| (f.range, f.page_index))
            .zip(index.line(&ids[next_k]).map(|f| (f.range, f.page_index)))
        else {
            continue;
        };
        if dc_page != next_page {
            continue;
        }
        let skip_join = should_skip_empty_join(dc_trim, &units[next_u].lines, texts, vocabulary);
        unit_of[k] = Some(next_u);
        units[next_u].lines.insert(0, k);
        if !skip_join {
            joins.push(SourceJoin {
                from: dc_range.start,
                to: next_range.start,
                separator: String::new(),
            });
        }
    }
}

/// Inserts a fallback body node into `nodes` immediately after the last body node whose
/// `range.start <= prose.range.start`, keeping any immediately following `:quote` overlay
/// coupled with its host node.
pub(crate) fn insert_body_node_in_order(nodes: &mut Vec<StructureNode>, prose: StructureNode) {
    let mut ins = nodes
        .iter()
        .position(|n| n.kind != NodeKind::Page)
        .unwrap_or(nodes.len());
    let mut i = 0;
    while i < nodes.len() {
        let n = &nodes[i];
        let is_body = !matches!(
            n.kind,
            NodeKind::Page
                | NodeKind::Footnote
                | NodeKind::Endnote
                | NodeKind::Table
                | NodeKind::Row
                | NodeKind::Cell
        ) && !n.id.starts_with("constituent-")
            && n.role != Some(PrimaryRole::PageLabel)
            && !((n.kind == NodeKind::Quote && n.parent_id.is_some())
                || n.id.ends_with(":quote"));
        if is_body {
            if n.range.start <= prose.range.start {
                let host_id = n.id.clone();
                let mut end_i = i + 1;
                while end_i < nodes.len()
                    && (nodes[end_i].parent_id.as_deref() == Some(host_id.as_str())
                        || nodes[end_i].id.ends_with(":quote"))
                {
                    end_i += 1;
                }
                ins = end_i;
                i = end_i;
                continue;
            } else {
                break;
            }
        }
        i += 1;
    }
    nodes.insert(ins, prose);
}

/// The structure the moves write: the units they make, the notes laid over them (the pairer's over tier 0's moves, a
/// reader's own, `moved_notes`), the pages, the outline and each provision's path, as nodes over the document's text
/// (`index`). `order`: the lines' places as they are written. `reader`: the moves are a reader's (tier 1's, its
/// oracle's), and what they say is written as they say it: a quotation a Quote over its unit, a heading's level and a
/// body unit's depth stated on its node, the markers it names the unit's, nothing of tier 0's reading (its quotations,
/// its judgment paragraphs) laid over them.
/// Splits any `text` or `quote` unit whose lines span an intervening `heading` or `title` unit.
fn split_units_across_heading_barriers(
    units: &mut Vec<Unit>,
    unit_of: &mut [Option<usize>],
    order: &[usize],
) {
    let mut split_state: Vec<Option<(usize, usize)>> = vec![None; units.len()];
    let mut barrier = 0usize;
    for &k in order {
        let Some(u) = unit_of[k] else {
            continue;
        };
        let region_name = REGIONS[usize::from(units[u].region)];
        if matches!(region_name, "heading" | "title") {
            barrier += 1;
        } else if matches!(region_name, "text" | "quote") {
            match split_state[u] {
                None => split_state[u] = Some((barrier, u)),
                Some((prev_barrier, active_u)) if prev_barrier == barrier => {
                    if active_u != u {
                        unit_of[k] = Some(active_u);
                    }
                }
                Some(_) => {
                    let new_u = units.len();
                    units.push(Unit {
                        region: units[u].region,
                        opener: k,
                        lines: Vec::new(),
                        marker: None,
                        marker_line: k,
                        label: None,
                        level: 0,
                        last: None,
                        page_start: None,
                    });
                    split_state[u] = Some((barrier, new_u));
                    unit_of[k] = Some(new_u);
                }
            }
        }
    }
}

/// Fix 7: Geometric 3-signal paragraph-split pass on unnumbered TEXT units (tier-0 and reader mode, skipped for oracle).
fn split_prose_paragraphs_geometric(
    pages: &[Page],
    slots: &Slots,
    fences: &Fences,
    texts: &[String],
    order: &[usize],
    units: &mut Vec<Unit>,
    unit_of: &mut [Option<usize>],
) {
    let median_of = |vals: &mut Vec<f64>| -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    };
    let mut widths_by_page: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut x1s_by_page: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut last_line_by_page: HashMap<usize, (f64, f64)> = HashMap::new();
    let mut gaps_by_page: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut y0_steps_by_page: HashMap<usize, Vec<f64>> = HashMap::new();
    for &k in order {
        let Some(u) = unit_of[k] else { continue };
        if REGIONS[usize::from(units[u].region)] != "text" || units[u].marker.is_some() {
            continue;
        }
        if texts[k].trim().is_empty() {
            continue;
        }
        let ln = slots.line(pages, fences.order[k]);
        let w = (ln.bbox[2] - ln.bbox[0]).max(0.0);
        if w > 0.0 {
            widths_by_page.entry(ln.page_index).or_default().push(w);
            x1s_by_page.entry(ln.page_index).or_default().push(ln.bbox[2]);
        }
        if let Some((prev_y0, prev_y1)) = last_line_by_page.get(&ln.page_index).copied() {
            let dy = ln.bbox[1] - prev_y1;
            let y0_step = ln.bbox[1] - prev_y0;
            let lh = (ln.bbox[3] - ln.bbox[1]).max(prev_y1 - prev_y0).max(8.0);
            if dy >= 0.0 && dy <= 4.0 * lh {
                gaps_by_page.entry(ln.page_index).or_default().push(dy);
            }
            if y0_step > 0.3 * lh && y0_step <= 4.5 * lh {
                y0_steps_by_page.entry(ln.page_index).or_default().push(y0_step);
            }
        }
        last_line_by_page.insert(ln.page_index, (ln.bbox[1], ln.bbox[3]));
    }
    let med_width_by_page: HashMap<usize, f64> = widths_by_page
        .iter_mut()
        .map(|(&p, v)| (p, median_of(v)))
        .collect();
    let mut x0s_by_page: HashMap<usize, Vec<f64>> = HashMap::new();
    for &k in order {
        let Some(u) = unit_of[k] else { continue };
        if REGIONS[usize::from(units[u].region)] != "text"
            || units[u].marker.is_some()
            || texts[k].trim().is_empty()
        {
            continue;
        }
        let ln = slots.line(pages, fences.order[k]);
        let w = (ln.bbox[2] - ln.bbox[0]).max(0.0);
        let mw = med_width_by_page.get(&ln.page_index).copied().unwrap_or(0.0);
        if mw > 0.0 && w >= 0.7 * mw {
            x0s_by_page.entry(ln.page_index).or_default().push(ln.bbox[0]);
        }
    }
    let body_x0_by_page: HashMap<usize, f64> = x0s_by_page
        .iter_mut()
        .map(|(&p, v)| (p, median_of(v)))
        .collect();
    let col_x1_by_page: HashMap<usize, f64> = x1s_by_page
        .iter_mut()
        .map(|(&p, v)| {
            v.sort_by(|a, b| a.total_cmp(b));
            (p, v[(v.len() * 85 / 100).min(v.len() - 1)])
        })
        .collect();
    let med_gap_by_page: HashMap<usize, f64> = gaps_by_page
        .iter_mut()
        .map(|(&p, v)| (p, median_of(v)))
        .collect();
    let med_y0_step_by_page: HashMap<usize, f64> = y0_steps_by_page
        .iter_mut()
        .map(|(&p, v)| (p, median_of(v)))
        .collect();
    let ends_para_sentence = |raw: &str| -> bool {
        let mut s = raw.trim_end();
        let trimmed_digits = s.trim_end_matches(|c: char| c.is_ascii_digit());
        if s.len() - trimmed_digits.len() <= 3
            && trimmed_digits
                .chars()
                .next_back()
                .is_some_and(|c| {
                    matches!(
                        c,
                        '.' | '!' | '?' | '"' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | '\'' | ')' | ']'
                    )
                })
        {
            s = trimmed_digits;
        }
        s = s.trim_end_matches(|c: char| {
            matches!(c, '"' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | '\'' | ')' | ']')
        });
        if !s.ends_with(['.', '!', '?']) {
            return false;
        }
        if !s.ends_with('.') {
            return true;
        }
        let last_tok = s.split_whitespace().next_back().unwrap_or("").to_ascii_lowercase();
        let low = s.to_ascii_lowercase();
        !low.ends_with("et al.")
            && !matches!(
                last_tok.as_str(),
                "v." | "c." | "s." | "ss." | "p." | "pp." | "no." | "nos." | "vol."
                    | "art." | "para." | "supra." | "infra." | "ibid." | "ed." | "eds."
                    | "r." | "u.s." | "s.c.c." | "s.c.r." | "d.l.r." | "e.g." | "i.e."
                    | "cf." | "ch." | "sec."
            )
    };
    let starts_para_sentence = |raw: &str| -> bool {
        raw.trim_start()
            .trim_start_matches(|c: char| {
                matches!(c, '"' | '\u{201C}' | '\u{2018}' | '\u{00AB}' | '\'' | '[' | '(')
            })
            .chars()
            .next()
            .is_some_and(char::is_uppercase)
    };
    let mut active_para_u: Vec<usize> = (0..units.len()).collect();
    let mut prev_text_k: Vec<Option<usize>> = vec![None; units.len()];
    for &k in order {
        let Some(orig_u) = unit_of[k] else { continue };
        if REGIONS[usize::from(units[orig_u].region)] != "text" || units[orig_u].marker.is_some() {
            continue;
        }
        unit_of[k] = Some(active_para_u[orig_u]);
        if texts[k].trim().is_empty() {
            continue;
        }
        if let Some(pk) = prev_text_k[orig_u] {
            let pl = slots.line(pages, fences.order[pk]);
            let cl = slots.line(pages, fences.order[k]);
            let med_y0 = med_y0_step_by_page.get(&cl.page_index).copied().unwrap_or(0.0);
            let y0_step = cl.bbox[1] - pl.bbox[1];
            let strong_vertical_gap = cl.page_index == pl.page_index
                && med_y0 > 0.0
                && y0_step > 1.6 * med_y0
                && y0_step < 6.0 * cl.size.max(10.0)
                && starts_para_sentence(&texts[k]);
            if (ends_para_sentence(&texts[pk]) && starts_para_sentence(&texts[k])) || strong_vertical_gap {
                let pw = (pl.bbox[2] - pl.bbox[0]).max(0.0);
                let mw = med_width_by_page.get(&pl.page_index).copied().unwrap_or(0.0);
                let cx1 = col_x1_by_page.get(&pl.page_index).copied().unwrap_or(0.0);
                let short_line = mw > 0.0
                    && pw < 0.82 * mw
                    && (cx1 - pl.bbox[2]) > 0.15 * mw;
                let c_bx0 = body_x0_by_page.get(&cl.page_index).copied().unwrap_or(cl.bbox[0]);
                let cross_indent = cl.page_index != pl.page_index
                    && (cl.bbox[0] - c_bx0) >= 0.65 * cl.size.max(8.0);
                let same_indent = cl.page_index == pl.page_index
                    && (cl.bbox[0] - c_bx0) >= 0.65 * cl.size.max(8.0)
                    && (pl.bbox[0] - c_bx0).abs() < 0.5 * pl.size.max(8.0);
                let c_gap = med_gap_by_page.get(&cl.page_index).copied().unwrap_or(0.0);
                let dy = cl.bbox[1] - pl.bbox[3];
                let same_gap = cl.page_index == pl.page_index
                    && ((c_gap > 0.0 && dy > 1.35 * c_gap && dy < 6.0 * cl.size.max(10.0))
                        || (med_y0 > 0.0
                            && y0_step > 1.25 * med_y0
                            && y0_step < 6.0 * cl.size.max(10.0)));
                if strong_vertical_gap || short_line || cross_indent || same_indent || same_gap {
                    let new_u = units.len();
                    units.push(Unit {
                        region: units[orig_u].region,
                        opener: k,
                        lines: Vec::new(),
                        marker: None,
                        marker_line: k,
                        label: None,
                        level: 0,
                        last: None,
                        page_start: None,
                    });
                    active_para_u[orig_u] = new_u;
                    unit_of[k] = Some(new_u);
                }
            }
        }
        prev_text_k[orig_u] = Some(k);
    }
}

fn emit_page_nodes(pages: &[Page], index: &PdfTextIndex, nodes: &mut Vec<StructureNode>) {
    let mut page_end = 0;
    for page in pages.iter() {
        let range = index.page_range(page.index).unwrap_or(ScalarRange {
            start: page_end,
            end: page_end,
        });
        page_end = range.end;
        let mut node = StructureNode::new(
            page.id.clone(),
            NodeKind::Page,
            range,
            ORIGIN,
            Derivation::Native,
            None,
        );
        node.label = Some(page.number.to_string());
        node.aliases = page.printed_label.clone().map(|label| vec![label]);
        node.anchor.clone_from(&page.printed_label_line_id);
        node.line_ids = page.lines.iter().map(|l| l.id.clone()).collect();
        node.page_indexes = vec![page.index];
        node.properties
            .insert("source".to_owned(), page.source.clone());
        nodes.push(node);
    }
}

/// A folio printed as its own field of a running head ("R. c. BEAVER\t719" or anchored single-space
/// "38 MANITOBA LAW JOURNAL"): that field is the page label, the rest of the line the head.
fn anchored_folio_split(
    k: usize,
    pages: &[Page],
    ids: &[String],
    texts: &[String],
    index: &PdfTextIndex,
) -> Option<((usize, usize), Vec<(usize, usize)>)> {
    let text = texts[k].as_str();
    let page = index.line(&ids[k])?.page_index;
    if pages[page].printed_label_line_id.as_deref() != Some(ids[k].as_str()) {
        return None;
    }
    let lbl = pages[page].printed_label.as_deref()?.trim();
    if lbl.is_empty() {
        return None;
    }
    let lead_ws = text.len() - text.trim_start().len();
    let tr = text[lead_ws..].trim_end();
    if tr.len() <= lbl.len() + 2 {
        return None;
    }
    let is_folio_kw = |head: &str| {
        let low = head
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        matches!(low.as_str(), "page" | "p" | "pg" | "folio" | "fol")
    };
    if let Some(rest_after) = tr.strip_prefix(lbl) {
        if rest_after
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || c == '|')
        {
            let head_offset = rest_after.len()
                - rest_after
                    .trim_start_matches(|c: char| c.is_whitespace() || c == '|')
                    .len();
            let l_s = utf16_len(&text[..lead_ws]);
            let l_e = l_s + utf16_len(lbl);
            let h_s_b = lead_ws + lbl.len() + head_offset;
            let h_e_b = lead_ws + tr.len();
            if h_e_b > h_s_b && !is_folio_kw(&text[h_s_b..h_e_b]) {
                return Some((
                    (l_s, l_e),
                    vec![(utf16_len(&text[..h_s_b]), utf16_len(&text[..h_e_b]))],
                ));
            }
        }
    }
    if let Some(rest_before) = tr.strip_suffix(lbl) {
        if rest_before
            .chars()
            .next_back()
            .is_some_and(|c| c.is_whitespace() || c == '|')
        {
            let head_trimmed =
                rest_before.trim_end_matches(|c: char| c.is_whitespace() || c == '|');
            if !head_trimmed.is_empty() && !is_folio_kw(head_trimmed) {
                let l_s_b = lead_ws + rest_before.len();
                let l_e_b = lead_ws + tr.len();
                let h_s = utf16_len(&text[..lead_ws]);
                let h_e = h_s + utf16_len(head_trimmed);
                return Some((
                    (utf16_len(&text[..l_s_b]), utf16_len(&text[..l_e_b])),
                    vec![(h_s, h_e)],
                ));
            }
        }
    }
    None
}

/// Records line-seam joins, page continuations, and word/URL/diacritic edits for the settled notes.
#[allow(clippy::too_many_arguments)]
fn collect_note_seams(
    notes: &[StructureNode],
    index: &PdfTextIndex,
    place_of: &HashMap<&str, usize>,
    ids: &[String],
    texts: &[String],
    vocabulary: &Vocabulary,
    edits: &mut HashMap<String, Vec<(usize, usize, String)>>,
    joins: &mut Vec<SourceJoin>,
    continuations: &mut Vec<SourceContinuation>,
) {
    let fragment = |id: &str| index.line(id).map(|f| (f.range, f.page_index));
    for note in notes {
        let mut held: Option<(usize, usize)> = None;
        let mut prev_line: Option<(usize, usize)> = None;
        let mut note_url_open = false;
        for id in &note.line_ids {
            // (A line of no text is no place a note goes on from or to.)
            let Some((range, page)) = fragment(id).filter(|(range, _)| range.start < range.end) else {
                continue;
            };
            let Some(&k) = place_of.get(id.as_str()) else {
                continue;
            };
            let written = texts[k].trim();
            let prev_n_open = note_url_open;
            let separator = if !written.is_empty() {
                let sep = prev_line.map_or(" ", |(j, prev_start)| {
                    join_line_seam(
                        j,
                        prev_start,
                        written,
                        range.start,
                        ids,
                        texts,
                        vocabulary,
                        edits,
                        joins,
                        prev_n_open,
                    )
                });
                prev_line = Some((k, range.start));
                sep
            } else {
                " "
            };
            if let Some((_, from)) = held.filter(|&(on, _)| on != page) {
                continuations.push(SourceContinuation {
                    kind: ContinuationKind::Note,
                    from,
                    to: range.start,
                    separator: Some(separator.to_owned()),
                });
            }
            if held.is_none_or(|(on, _)| on != page) {
                held = Some((page, range.start));
            }
            for at in split_words(&texts[k], vocabulary) {
                edits
                    .entry(id.clone())
                    .or_default()
                    .push((at, at + 1, String::new()));
            }
            for (us, ue, rep) in url_internal_space_edits(&texts[k], prev_n_open) {
                edits
                    .entry(id.clone())
                    .or_default()
                    .push((us, ue, rep));
            }
            for (ds, de, drep) in spacing_diacritic_edits(&texts[k]) {
                edits
                    .entry(id.clone())
                    .or_default()
                    .push((ds, de, drep));
            }
            note_url_open = is_url_open_str(&texts[k], prev_n_open);
        }
    }
}

/// Assembles outline contexts, hierarchy levels, parting barriers, provision aliases, and final
/// container structure over `structure`.
#[allow(clippy::too_many_arguments)]
/// Classifies list overlays and emits unit structure nodes (`Section`, `Paragraph`, `Heading`,
/// `Prose`, `ListItem`, folios, and `Quote` overlays) in document reading order.
#[allow(clippy::too_many_arguments)]
fn emit_unit_nodes(
    pages: &[Page],
    fences: &Fences,
    runs: &Runs,
    views: &[LineView],
    index: &PdfTextIndex,
    moves: &[crate::model::machine::machine::Move],
    ids: &[String],
    texts: &[String],
    units: &[Unit],
    unit_ids: &[String],
    oracle: bool,
    reader: bool,
    watched_lines: Option<&str>,
    ladder_depths: bool,
    count_roots: bool,
    own_depths: &mut HashMap<String, usize>,
    nodes: &mut Vec<StructureNode>,
) {
    let fragment = |id: &str| index.line(id).map(|f| (f.range, f.page_index));
    let line_range = |k: usize| index.line(&ids[k]).map(|l| l.range);
    let placed = |place: Place| {
        index
            .line(&ids[fences.place[place.slot.index()] as usize])
            .map(|line| line.range.start + place.offset as usize)
    };
    let node_id = |u: usize| unit_ids[u].clone();
    let is_list_unit = classify_quote_list_units(units, texts, reader, oracle);
    let mut emitted_titles: usize = 0;
    let mut unit_order: Vec<usize> = (0..units.len()).collect();
    unit_order.sort_by_key(|&u| {
        (
            units[u]
                .lines
                .iter()
                .filter_map(|&k| line_range(k))
                .map(|r| r.start)
                .min()
                .unwrap_or(usize::MAX),
            u,
        )
    });
    let emit_quote_for_list =
        compute_quote_overlays_for_lists(units, texts, &unit_order, &is_list_unit, reader, oracle);
    for (pos, &u) in unit_order.iter().enumerate() {
        let unit = &units[u];
        // (A reader's table unit is a row of its table, written with the tables below.)
        if reader && unit.region == TABLE {
            continue;
        }
        let ranges: Vec<ScalarRange> = unit.lines.iter().filter_map(|&k| line_range(k)).collect();
        // TEMP diagnostic (remove before landing; prints only for the line ids in LEGALPDF_DEBUG_LINES).
        if let Some(watched) = watched_lines.as_deref() {
            if unit.lines.iter().any(|&k| watched.split(',').any(|w| w == ids[k])) {
                eprintln!("UNIT {u} region {} lines {:?} ranges {}", unit.region, unit.lines.iter().map(|&k| ids[k].clone()).collect::<Vec<_>>(), ranges.len());
            }
        }
        let Some(envelope) = ranges
            .iter()
            .map(|r| r.start)
            .min()
            .zip(ranges.iter().map(|r| r.end).max())
        else {
            continue;
        };
        let range = ScalarRange {
            start: envelope.0,
            end: envelope.1,
        };
        let region = if unit.region == TABLE {
            "text"
        } else {
            REGIONS[usize::from(unit.region)]
        };
        // The member a settled unit opens on (tier 0's move at its first line); a heading numbering a provision is that
        // provision, a heading still. A unit whose reading names its markers is written from them, not from the member
        // tier 0 read on its line.
        let opening = &moves[unit.opener];
        let named = opening.markers.as_ref();
        let member = opening
            .member
            .filter(|_| named.is_none())
            .map(|(run, at)| &runs.runs[run as usize].members[at as usize]);
        let (kind, role) = match region {
            "heading"
                if !oracle && {
                    let heading_txt = unit
                        .lines
                        .iter()
                        .map(|&k| texts[k].trim())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let is_drop_cap_heading = heading_txt.chars().count() == 1
                        && heading_txt.chars().next().is_some_and(char::is_alphabetic)
                        && unit_order[pos + 1..]
                            .iter()
                            .map(|&nu| &units[nu])
                            .find(|next| {
                                next.region != TABLE
                                    && !matches!(
                                        REGIONS[usize::from(next.region)],
                                        "furniture" | "page_label" | "line_label" | "note"
                                    )
                            })
                            .and_then(|next| {
                                next.lines
                                    .iter()
                                    .map(|&k| texts[k].trim_start())
                                    .find(|s| !s.is_empty())
                            })
                            .is_some_and(|s| s.chars().next().is_some_and(char::is_lowercase));
                    let is_bare_marker_heading = !heading_txt
                        .split(|c: char| !c.is_alphabetic())
                        .any(|w| w.chars().count() >= 2)
                        && !(heading_txt.chars().count() >= 2
                            && heading_txt.chars().any(|c| matches!(c, '.' | ')' | ':'))
                            && heading_txt
                                .split(|c: char| !c.is_alphabetic())
                                .any(|w| legal_structure_model::headings::is_ascii_roman(w, true)));
                    let is_lowercase_non_heading = heading_txt
                        .trim_start()
                        .chars()
                        .next()
                        .is_some_and(char::is_lowercase)
                        && !{
                            let tok = heading_txt.trim_start().split_whitespace().next().unwrap_or("");
                            let clean = tok.trim_end_matches(['.', ')']).trim_start_matches('(');
                            !clean.is_empty()
                                && ((clean.len() == 1 && clean.bytes().all(|b| b.is_ascii_lowercase()))
                                    || (clean.len() <= 5
                                        && clean.bytes().all(|b| matches!(b, b'i' | b'v' | b'x' | b'l'))))
                        };
                    is_url_fragment_heading(&heading_txt)
                        || is_non_heading_caption_or_speaker(&heading_txt)
                        || is_drop_cap_heading
                        || is_bare_marker_heading
                        || is_lowercase_non_heading
                } =>
            {
                (NodeKind::Prose, None)
            }
            "heading"
                if member.is_some_and(|member| {
                    member.kind == Some(legal_structure_model::UnitRole::Section)
                }) =>
            {
                (NodeKind::Section, Some(PrimaryRole::Heading))
            }
            "heading" => (NodeKind::Heading, None),
            "text"
                if !oracle
                    && unit.marker.is_some()
                    && unit.lines.len() == 1
                    && texts[unit.lines[0]].trim().len() <= 3
                    && texts[unit.lines[0]]
                        .trim()
                        .bytes()
                        .all(|b| b.is_ascii_digit()) =>
            {
                (NodeKind::Prose, None)
            }
            "text" if unit.marker.is_some() => (NodeKind::Paragraph, None),
            "provision" => (NodeKind::Section, Some(PrimaryRole::Text)),
            "list_item" => (NodeKind::ListItem, None),
            "title" => {
                let unit_text = unit
                    .lines
                    .iter()
                    .map(|&k| texts[k].trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                let unit_first_page = unit
                    .lines
                    .iter()
                    .filter_map(|&k| fragment(&ids[k]).map(|(_, p)| p))
                    .min()
                    .unwrap_or(0);
                let alpha_cnt = unit_text.chars().filter(|c| c.is_alphabetic()).count();
                let starts_lower = unit_text
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(char::is_lowercase);
                let low_title = unit_text.trim().to_ascii_lowercase();
                let is_intro_section_header = matches!(
                    low_title.as_str(),
                    "introduction" | "i. introduction" | "1. introduction"
                ) || low_title.starts_with("i. introduction");
                if !oracle
                    && (unit_first_page > 2
                        || starts_lower
                        || alpha_cnt < 3
                        || (emitted_titles >= 1 && looks_like_doc_author_byline(&unit_text))
                        || ((unit_first_page >= 1 || emitted_titles >= 1) && is_intro_section_header))
                {
                    (NodeKind::Prose, None)
                } else {
                    emitted_titles += 1;
                    (NodeKind::Prose, Some(PrimaryRole::Title))
                }
            }
            "caption" => (NodeKind::Prose, Some(PrimaryRole::Caption)),
            "headnote" => (NodeKind::Prose, Some(PrimaryRole::Headnote)),
            "marginal_note" => (NodeKind::Prose, Some(PrimaryRole::MarginalNote)),
            "furniture" => (NodeKind::Prose, Some(PrimaryRole::Furniture)),
            "page_label" => (NodeKind::Prose, Some(PrimaryRole::PageLabel)),
            "line_label" => (NodeKind::Prose, Some(PrimaryRole::LineLabel)),
            _ => (NodeKind::Prose, None),
        };
        // A unit is the document's own, as tier 0's are; a heading is read from its look.
        let derivation = if kind != NodeKind::Heading {
            Derivation::Native
        } else {
            Derivation::Heuristic
        };
        let mut node = StructureNode::new(node_id(u), kind, range, ORIGIN, derivation, None);
        node.role = role;
        node.ranges = ranges.clone();
        node.line_ids = unit.lines.iter().map(|&k| ids[k].clone()).collect();
        let marker_range = unit
            .marker
            .and_then(|(start, end)| index.global_range(&ids[unit.marker_line], start, end));
        let lines: Vec<&str> = unit.lines.iter().map(|&k| texts[k].as_str()).collect();
        // A settled unit is addressed as the run it opens on reads it: a paragraph by its count, a provision by its
        // grammar's value (a clause, a part, an article), its printing an alias; its marker and text where they stand.
        // Its marker is the run member's where the unit opens on one, else a heading's number as its text reads it, else
        // the unit's own (a note's none); its label a heading's text, else the member's, else the unit's own, a numbered
        // paragraph's its number ("12" for "[12]" or "12."), as the document prints it.
        node.marker_range = member
            .and_then(|member| placed(member.marker[0]).zip(placed(member.marker[1])))
            .map(|(start, end)| ScalarRange {
                start,
                end: end.max(start),
            })
            .or_else(|| match kind {
                NodeKind::Heading if named.is_none() => ranges.first().and_then(|first| {
                    crate::graph::heading_marker(first.start, lines[0], lines.len())
                }),
                _ => marker_range,
            });
        // Every marker the reading names, where it names more than the one the node's marker range holds.
        if let Some(named) = named.filter(|named| named.len() > 1) {
            let printed: Vec<String> = named
                .iter()
                .filter_map(|&(place, start, end)| {
                    index.global_range(&ids[place as usize], start as usize, end as usize)
                })
                .map(|range| format!("{}-{}", range.start, range.end))
                .collect();
            node.markup_attributes
                .insert("markers".to_owned(), printed.join(" "));
        }
        node.label = match (kind, member) {
            (NodeKind::Heading, _) => Some(lines.join(" ")),
            (NodeKind::Paragraph, Some(member)) => Some(member.grammar_value.clone()),
            (NodeKind::ListItem, Some(member)) => Some(member.label.clone()),
            (NodeKind::Section, Some(member)) => Some(member.grammar_value.clone()),
            (NodeKind::Paragraph, None) => unit
                .label
                .as_deref()
                .map(|label| label.trim_matches(|c: char| !c.is_ascii_digit()))
                .filter(|digits| {
                    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
                })
                .map(str::to_owned),
            _ => unit.label.clone(),
        };
        // (A heading's heading range is its reading context's, `outline_contexts`.)
        if kind == NodeKind::Section {
            node.locator_kind = Some(
                legal_structure_model::provision_locator(
                    None,
                    usize::from(opening.depth.max(1)).saturating_sub(1),
                )
                .to_owned(),
            );
            if member.is_none() {
                if let Some((start, end)) = unit.marker {
                    let text = &texts[unit.marker_line];
                    let byte_end = text
                        .char_indices()
                        .scan(0usize, |u, (b, c)| {
                            let at = *u;
                            *u += c.len_utf16();
                            Some((at, b))
                        })
                        .find(|&(u, _)| u >= end)
                        .map_or(text.len(), |(_, b)| b);
                    let tail = &text[byte_end..];
                    let pad = utf16_len(&tail[..tail.len() - tail.trim_start().len()]);
                    if let Some(mr) = index.global_range(&ids[unit.marker_line], start, end) {
                        node.content_start = Some((mr.end + pad).min(range.end));
                    }
                }
                if let Some(printed) = unit.label.as_deref() {
                    let norm =
                        printed.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '.'));
                    if !norm.is_empty() && norm != printed {
                        node.label = Some(norm.to_owned());
                        node.aliases = Some(vec![printed.to_owned()]);
                    }
                }
            }
        }
        if let Some(member) = member {
            node.content_start = placed(member.content);
            match kind {
                NodeKind::Paragraph => node.aliases = Some(vec![member.label.clone()]),
                NodeKind::Section => {
                    node.locator_kind = Some(
                        legal_structure_model::provision_locator(
                            member.locator_kind.as_deref(),
                            usize::from(member.level),
                        )
                        .to_owned(),
                    );
                    let printed =
                        (member.label != member.grammar_value).then(|| member.label.clone());
                    node.aliases = printed.map(|printed| vec![printed]);
                    if role == Some(PrimaryRole::Heading) {
                        node.heading_range = Some(range);
                    }
                }
                _ => {}
            }
        }
        // A contents list's lines are under the `contents` grammar. A numbered paragraph wholly in the translation prints
        // that paragraph in the other language (`paragraph_printings`), as the stage's nodes say.
        node.grammar = if region == "contents" {
            Some("contents".to_owned())
        } else if matches!(
            kind,
            NodeKind::Paragraph | NodeKind::Prose | NodeKind::Section
        ) && unit.lines.iter().all(|&k| views[k].translation())
        {
            Some("translation".to_owned())
        } else {
            None
        };
        // The labels opening speakers' turns in the unit, where its lines' moves name them.
        let mut speakers: Vec<String> = Vec::new();
        for &k in &unit.lines {
            for &(start, end) in moves[k].speakers.iter().flatten() {
                if let Some(range) = index.global_range(&ids[k], start as usize, end as usize) {
                    speakers.push(format!("{}-{}", range.start, range.end));
                }
            }
        }
        // (Named with none, a line has none: the unit states as much.)
        if unit.lines.iter().any(|&k| moves[k].speakers.is_some()) {
            node.markup_attributes
                .insert("speakers".to_owned(), speakers.join(" "));
        }
        // A reader's level for a heading and depth for a body unit, stated as it gave them: a heading two levels under
        // the one before stays two under, though no heading stands between them in the tree.
        if reader && opening.opens {
            if unit.level > 0 {
                node.markup_attributes
                    .insert("heading_level".to_owned(), unit.level.to_string());
            } else if opening.depth > 0 {
                node.markup_attributes
                    .insert("depth".to_owned(), opening.depth.to_string());
            }
        }
        let field = if unit.lines.len() == 1 {
            if region == "page_label" {
                folio_field(&texts[unit.lines[0]]).or_else(|| {
                    (!oracle)
                        .then(|| anchored_folio_split(unit.lines[0], pages, &ids, &texts, index))
                        .flatten()
                })
            } else if !oracle && region == "furniture" {
                anchored_folio_split(unit.lines[0], pages, &ids, &texts, index)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(((start, end), rest)) = field {
            let k = unit.lines[0];
            if let Some(label) = index.global_range(&ids[k], start, end) {
                node.role = Some(PrimaryRole::PageLabel);
                node.range = label;
                node.ranges = vec![label];
                node.label = ScalarText::new(&texts[k])
                    .slice_utf16(start..end)
                    .map(|text| text.trim().to_owned());
                let head: Vec<ScalarRange> = rest
                    .iter()
                    .filter_map(|&(start, end)| index.global_range(&ids[k], start, end))
                    .collect();
                if let Some(envelope) =
                    head.first()
                        .zip(head.last())
                        .map(|(first, last)| ScalarRange {
                            start: first.start,
                            end: last.end,
                        })
                {
                    let mut furniture = StructureNode::new(
                        format!("{}:furniture", ids[k]),
                        NodeKind::Prose,
                        envelope,
                        ORIGIN,
                        Derivation::Native,
                        None,
                    );
                    furniture.role = Some(PrimaryRole::Furniture);
                    furniture.ranges = head;
                    furniture.line_ids = vec![ids[k].clone()];
                    nodes.push(furniture);
                }
            }
        }
        if !oracle && !reader && region == "page_label" {
            let lt = node
                .label
                .clone()
                .unwrap_or_else(|| {
                    unit.lines
                        .iter()
                        .map(|&k| texts[k].trim())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ")
                });
            let lt_low = lt.to_ascii_lowercase();
            let has_month = [
                "january", "february", "march", "april", "may", "june", "july", "august",
                "september", "october", "november", "december", "janvier", "février", "mars",
                "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre",
                "décembre",
            ]
            .iter()
            .any(|m| lt_low.contains(m));
            if lt.chars().count() > 12
                || lt.contains(':')
                || lt.contains('[')
                || lt.contains(']')
                || lt.contains('(')
                || lt.contains(')')
                || lt.contains('=')
                || has_month
            {
                node.role = Some(PrimaryRole::Furniture);
                node.label = None;
            }
        }
        // TEMP diagnostic (remove before landing; prints only for the line ids in LEGALPDF_DEBUG_LINES).
        if let Some(watched) = watched_lines.as_deref() {
            if node.line_ids.iter().any(|id| watched.split(',').any(|w| w == id)) {
                eprintln!("WRITE {} {:?} label {:?} locator {:?} grammar {:?} role {:?} range {}..{} region {region} lines {:?}",
                    node.id, node.kind, node.label, node.locator_kind, node.grammar, node.role, node.range.start, node.range.end, node.line_ids);
            }
        }
        nodes.push(node);
        // (TEMP lever "ladder-depths", remove before landing.) Where the line opens more than one rung of a provision
        // ladder ("39 (1) Except ...": the section and its first subsection), each node stands at its own rung's depth:
        // the walk's depth for the line is its deepest rung's.
        if ladder_depths && named.is_none() && !opening.within.is_empty() {
            if let Some(member) = member.filter(|_| {
                opening.member.is_some_and(|(run, _)| runs.runs[run as usize].grammar == legal_structure_model::CandidateGrammar::Hierarchy)
            }) {
                own_depths.insert(node_id(u), usize::from(member.level) + 1);
            }
        }
        // A further marker on the unit's first line opens a unit under it, to the unit's end, the unit before it left with what
        // stands before that marker: "2(1) The Court has ...", the section "2" and its subsection.
        // (TEMP lever "count-roots", remove before landing.) A Part's, a Division's, an Article's or a Schedule's own unit
        // stands above the sections printed under it, which a count reads at the top of their own ladders: it holds them
        // as its heading does, to the next of its kind.
        if count_roots
            && named.is_none()
            && kind == NodeKind::Section
            && member.is_some_and(|member| {
                member.level == 0
                    && matches!(
                        member.locator_kind.as_deref(),
                        Some("part" | "division" | "article" | "schedule" | "exhibit" | "annex" | "appendix")
                    )
            })
        {
            own_depths.insert(node_id(u), 0);
        }
        let mut holder = nodes.len() - 1;
        for &(run, at) in opening.within.iter().filter(|_| named.is_none()) {
            let member = &runs.runs[run as usize].members[at as usize];
            if ladder_depths && runs.runs[run as usize].grammar == legal_structure_model::CandidateGrammar::Hierarchy {
                if let Some((start, _)) = placed(member.marker[0]).zip(placed(member.marker[1])).filter(|_| member.kind.is_some()) {
                    own_depths.insert(format!("{}-{start}", node_id(u)), usize::from(member.level) + 1);
                }
            }
            let (Some((start, end)), Some(role)) = (
                placed(member.marker[0]).zip(placed(member.marker[1])),
                member.kind,
            ) else {
                continue;
            };
            let kind = match role {
                legal_structure_model::UnitRole::Section => NodeKind::Section,
                legal_structure_model::UnitRole::Item => NodeKind::ListItem,
                legal_structure_model::UnitRole::Paragraph => NodeKind::Paragraph,
            };
            let above = &mut nodes[holder];
            above.range.end = start;
            above.ranges = above
                .ranges
                .iter()
                .filter(|part| part.start < start)
                .map(|part| ScalarRange {
                    start: part.start,
                    end: part.end.min(start),
                })
                .collect();
            above.line_ids.truncate(1);
            let mut own = StructureNode::new(
                format!("{}-{start}", node_id(u)),
                kind,
                ScalarRange {
                    start,
                    end: range.end,
                },
                ORIGIN,
                Derivation::Native,
                Some(above.id.clone()),
            );
            own.role = Some(PrimaryRole::Text);
            own.ranges = ranges
                .iter()
                .filter(|part| part.end > start)
                .map(|part| ScalarRange {
                    start: part.start.max(start),
                    end: part.end,
                })
                .collect();
            own.line_ids = unit.lines.iter().map(|&k| ids[k].clone()).collect();
            own.marker_range = Some(ScalarRange {
                start,
                end: end.max(start),
            });
            own.grammar.clone_from(&nodes[holder].grammar);
            own.content_start = placed(member.content);
            own.label = Some(if kind == NodeKind::Section {
                member.grammar_value.clone()
            } else {
                member.label.clone()
            });
            if kind == NodeKind::Section {
                own.locator_kind = Some(
                    legal_structure_model::provision_locator(
                        member.locator_kind.as_deref(),
                        usize::from(member.level),
                    )
                    .to_owned(),
                );
            }
            nodes.push(own);
            holder = nodes.len() - 1;
        }
        // A reader's quotation is a Quote over its unit too: a display quotation (one over 200 lines is a document
        // reproduced, which types nothing), or one set in a note, a note's quotation.
        if reader && region == "quote" && unit.lines.len() <= 200 && is_list_unit[u] {
            nodes[holder].kind = NodeKind::ListItem;
            nodes[holder].role = None;
            if !emit_quote_for_list[u] {
                continue;
            }
        }
        if reader
            && (matches!(region, "quote" | "note_quote") || emit_quote_for_list[u])
            && unit.lines.len() <= 200
        {
            let mut quote = StructureNode::new(
                format!("{}:quote", node_id(u)),
                NodeKind::Quote,
                range,
                ORIGIN,
                Derivation::Heuristic,
                None,
            );
            quote.ranges = ranges;
            quote.line_ids = unit.lines.iter().map(|&k| ids[k].clone()).collect();
            let grammar = if region == "note_quote" {
                "note_quotation"
            } else {
                "display_quotation"
            };
            quote.grammar = Some(grammar.to_owned());
            nodes.push(quote);
        }
    }
}

fn assemble_structure_outline(
    units: &[Unit],
    unit_ids: &[String],
    ids: &[String],
    texts: &[String],
    moves: &[crate::model::machine::machine::Move],
    fences: &Fences,
    evidence: &Evidence,
    runs: &Runs,
    index: &PdfTextIndex,
    decided: &Decided,
    watched_lines: Option<&str>,
    oracle: bool,
    own_depths: &HashMap<String, usize>,
    structure: &mut DocumentStructure,
) -> Result<()> {
    // The outline is tier 0's: each constituent document's and language's own stacks, a quotation within what quotes it.
    let mut levels: HashMap<String, usize> = units
        .iter()
        .filter(|unit| unit.level > 0)
        .flat_map(|unit| unit.lines.iter().map(|&k| (ids[k].clone(), unit.level)))
        .collect();
    let contexts = crate::graph::outline_contexts(
        &mut structure.nodes,
        &structure.document_id.clone(),
        index,
        decided,
    );
    // Each body unit's depth as the walk opened it, by its first line.
    let depths: HashMap<&str, usize> = moves
        .iter()
        .enumerate()
        .filter(|(_, chosen)| chosen.opens && chosen.depth > 0)
        .map(|(k, chosen)| (ids[k].as_str(), usize::from(chosen.depth)))
        .collect();
    // TEMP levers (remove before landing): the lines that part a provision from what follows it (`assemble_outline`): one
    // in capitals or opening on a division's word ("parts-caps"), an enactment's history ("parts-history").
    let lever = |name: &str| legal_structure_model::lever(name);
    let (caps, history) = (lever("parts-caps"), lever("parts-history"));
    // (TEMP lever "parts-numbered-division": a division's own heading, its word, a roman numeral and a stop or dash, "Title
    // VI.—Government Deposits.", "TITLE IX.—FEES.", "PART II.—", parts the provision before it from what follows,
    // whatever its look. A citation running on, "Title III in the United States", has no such dash.)
    let numbered_division = lever("parts-numbered-division")
        .then(|| regex::Regex::new(r"^(?:TITLE|Title|TITRE|Titre|PART|Part|PARTIE|Partie|DIVISION|Division)\s+[IVXLC]{1,6}\.?\s?[\u{2014}\u{2013}-]").ok())
        .flatten();
    let mut parting: HashSet<&str> = (0..ids.len())
        .filter(|&k| {
            let at = fences.order[k].index();
            // (Set as a heading: title-shaped, or short and closed by a stop or a bracket, "Title VI.—Government Deposits.",
            // "TITLE IX.—FEES.—(All Companies.)". A wrapped cross-reference, "Part II—Insurance Companies, the Minister
            // may", or a lead-in, "Part II--Loss of Income provisions provide:", is neither.)
            let closed = texts[k].split_whitespace().count() <= 8 && texts[k].trim_end().ends_with(['.', ')']);
            if (evidence.title_shaped[at] || closed) && numbered_division.as_ref().is_some_and(|division| division.is_match(texts[k].trim_start())) {
                // TEMP diagnostic (remove before landing; prints only with LEGALPDF_DEBUG_GAPS set).
                if std::env::var_os("LEGALPDF_DEBUG_GAPS").is_some() {
                    eprintln!("DIVPART {} {:?}", ids[k], texts[k].chars().take(60).collect::<String>());
                }
                return true;
            }
            // (A caption in capitals has four letters or more: a scan's stray "A" or "AS" parts nothing.)
            caps && (evidence.look[at] & LOOK_CAPS != 0 && texts[k].chars().filter(|c| c.is_alphabetic()).count() >= 4
                || evidence.words[at] & WORD_DIVISION != 0)
                || history && evidence.words[at] & WORD_HISTORY != 0
        })
        .map(|k| ids[k].as_str())
        .collect();
    // ("parts-headnotes") A few lines in bold shaped as a title (`Evidence::title_shaped`: no sentence, no clause) set
    // directly over a provision's number are that provision's headnote, not the last words of the provision before: a
    // statute that prints its marginal notes over its sections. (Of such units in the 145 statutes of the gold, the bold
    // ones head the next provision 136 times and are the text before it 14 times; the plain ones 161 and 178; the italic
    // ones never.)
    // ("parts-plain") Set plain, such a unit is the next section's heading where it is words alone (four letters or more,
    // no figure, no mark, no word left hanging) after a sentence's end and directly over a section's own number. (Of such
    // units in the 145 statutes, 141 head the section and 5 are the text before it; after a colon 4 and 1, where what
    // follows is what the sentence brings in; after no sentence's end, 31 and 11.)
    let plain_parts = evidence.instrument && lever("parts-plain");
    // ("parts-stop", TEMP lever) A caption of a few words ending in a full stop ("General Provisions.", "Administration
    // of Justice.", in any look) set after a sentence's end directly over a section's own number is that section's
    // heading. (Of such units in the 145 statutes: 124 the gold's heading or marginal note, 7 a schedule's table or
    // quotation line.)
    let stop_parts = evidence.instrument && lever("parts-stop");
    let stop_figures = lever("stop-no-figures");
    if lever("parts-headnotes") || plain_parts || stop_parts {
        let region = |unit: &Unit| REGIONS[usize::from(unit.region)];
        let context = |unit: &Unit| unit.lines.first().map(|&k| fences.ctx[fences.order[k].index()]);
        let set_aside = |unit: &Unit| matches!(region(unit), "furniture" | "page_label" | "line_label" | "marginal_note" | "note" | "contents");
    for (u, unit) in units.iter().enumerate() {
            if region(unit) != "text" || unit.marker.is_some() || !(1..=3).contains(&unit.lines.len()) {
                continue;
            }
            let shaped = unit.lines.iter().all(|&k| evidence.title_shaped[fences.order[k].index()]);
            let look = evidence.look[fences.order[unit.lines[0]].index()] & (LOOK_BOLD | LOOK_ITALIC);
            // (A stray mark or two between them, a scan's noise, does not part a caption from the section under it.)
            let noise = |next: &Unit| stop_parts && next.lines.iter().map(|&k| texts[k].chars().filter(|c| c.is_alphanumeric()).count()).sum::<usize>() <= 2;
            let next = units[u + 1..].iter().find(|next| context(next) == context(unit) && !set_aside(next) && !noise(next));
            let Some(next) = next.filter(|next| region(next) == "provision" && next.marker.is_some()) else { continue };
            let words = unit.lines.iter().map(|&k| texts[k].trim()).collect::<Vec<_>>().join(" ");
            let before = units[..u].iter().rev().find(|before| context(before) == context(unit) && !set_aside(before));
            let ended = before.and_then(|before| before.lines.last()).is_some_and(|&k| {
                texts[k].trim_end().trim_end_matches(['"', '\u{201d}', ')', ']']).ends_with(['.', '!', '?'])
            });
            // The section's own number: its count's, with no marker of a ladder under it.
            let section = next.lines.first().and_then(|&k| moves[k].member).is_some_and(|(run, at)| {
                let member = &runs.runs[run as usize].members[at as usize];
                member.locator_kind.as_deref() == Some("section") && !member.grammar_value.contains('(')
            });
            let stopped = stop_parts
                && ended
                && section
                && words.trim_end_matches(['\u{2014}', '\u{2013}', '-']).ends_with('.')
                && words.starts_with(char::is_uppercase)
                && words.split_whitespace().count() <= 10
                // (TEMP lever "stop-no-figures": a caption carries no figures; "R. S. O. 1877, c. 161, s. 64." closing a
                // section is its enactment's history, the section's own last line.)
                && !(stop_figures && words.chars().any(|c| c.is_ascii_digit()))
                && words.chars().all(|c| c.is_alphanumeric() || c.is_whitespace() || matches!(c, '\'' | '\u{2019}' | '-' | ',' | '.' | ';' | '&' | '\u{a7}' | '\u{2014}' | '\u{2013}' | '(' | ')'));
            let headnote = stopped
                || shaped && if look == LOOK_BOLD {
                    lever("parts-headnotes")
                } else if look == 0 && plain_parts {
                    let alone = words.chars().filter(|c| c.is_alphabetic()).count() >= 4
                        && words.chars().all(|c| c.is_alphabetic() || c.is_whitespace() || matches!(c, '\'' | '\u{2019}' | '-'))
                        && !words.rsplit(char::is_whitespace).next().is_some_and(|last| {
                            matches!(last.to_lowercase().as_str(), "and" | "or" | "by" | "the" | "of" | "et" | "ou" | "de" | "la" | "le")
                        });
                    alone && ended && section
                } else {
                    false
                };
            if headnote {
                parting.insert(ids[unit.lines[0]].as_str());
            }
        }
    }
    // TEMP diagnostic (remove before landing; prints only for the line ids in LEGALPDF_DEBUG_LINES): what the parting
    // rules read of each watched line and whether it parts.
    if let Some(watched) = watched_lines {
        for k in (0..ids.len()).filter(|&k| watched.split(',').any(|w| w == ids[k])) {
            let at = fences.order[k].index();
            eprintln!("PARTING {} caps {} letters {} division {} history {} parts {} levers caps={caps} history={history}",
                ids[k], evidence.look[at] & LOOK_CAPS != 0, texts[k].chars().filter(|c| c.is_alphabetic()).count(),
                evidence.words[at] & WORD_DIVISION != 0, evidence.words[at] & WORD_HISTORY != 0, parting.contains(ids[k].as_str()));
        }
    }
    let heading_level_updates = if !oracle {
        normalize_heading_hierarchy(&mut structure.nodes, &structure.text, &mut levels)
    } else {
        Vec::new()
    };
    crate::graph::assemble_outline(
        &mut structure.nodes,
        &contexts,
        &|id| levels.get(id).copied(),
        &|id| depths.get(id).copied(),
        &|id| parting.contains(id),
        &|id| own_depths.get(id).copied(),
    );
    // A provision's path from the outermost provision it stands in ("12(1)(a)"), by the parents the outline kept, after
    // its printing's alias where it has one: each unit's printed label along the chain.
    let label_of: HashMap<&str, &str> = units
        .iter()
        .enumerate()
        .filter_map(|(u, unit)| Some((unit_ids[u].as_str(), unit.label.as_deref()?)))
        .collect();
    let provisions: HashSet<&str> = units
        .iter()
        .enumerate()
        .filter(|(_, unit)| REGIONS[usize::from(unit.region)] == "provision")
        .map(|(u, _)| unit_ids[u].as_str())
        .collect();
    let parent_of: HashMap<String, String> = structure
        .nodes
        .iter()
        .filter_map(|node| Some((node.id.clone(), node.parent_id.clone()?)))
        .collect();
    for node in structure
        .nodes
        .iter_mut()
        .filter(|node| node.kind == NodeKind::Section && label_of.contains_key(node.id.as_str()))
    {
        let mut chain = vec![node.id.as_str()];
        while let Some(parent) = parent_of
            .get(*chain.last().unwrap())
            .map(String::as_str)
            .filter(|parent| provisions.contains(parent) && !chain.contains(parent))
        {
            chain.push(parent);
        }
        let labels: Vec<&str> = chain
            .iter()
            .rev()
            .filter_map(|id| label_of.get(id).copied())
            .collect();
        if labels.len() > 1 {
            let path = labels
                .iter()
                .enumerate()
                .map(|(at, label)| {
                    if at == 0 || label.starts_with('(') {
                        (*label).to_owned()
                    } else {
                        format!("({label})")
                    }
                })
                .collect::<String>();
            node.aliases.get_or_insert_with(Vec::new).push(path);
        }
    }
    legal_structure_model::assemble_in_place(structure).map_err(Error::Message)?;
    for (ni, new_lvl) in heading_level_updates {
        if ni < structure.nodes.len() && structure.nodes[ni].kind == NodeKind::Heading {
            structure.nodes[ni].level = Some(new_lvl);
        }
    }
    Ok(())
}

/// Records control-character stripping, spaced-punctuation cleanup, and small-caps title repair
/// edits into `edits`.
fn apply_text_cleanup_and_small_caps_edits(
    texts: &[String],
    ids: &[String],
    structure: &DocumentStructure,
    edits: &mut HashMap<String, Vec<(usize, usize, String)>>,
) {
    for (k, txt) in texts.iter().enumerate() {
        let chars: Vec<char> = txt.chars().collect();
        let has_strip = chars.iter().any(|&c| {
            matches!(
                c,
                '\u{0004}' | '\u{0007}' | '\u{0008}' | '\u{00AD}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'
            )
        });
        let has_sp_punct = chars.windows(3).any(|w| {
            w[1] == ' '
                && (w[0].is_alphanumeric() || matches!(w[0], ')' | ']' | '\u{201D}' | '"'))
                && matches!(w[2], ',' | '.')
        });
        if !has_strip && !has_sp_punct {
            continue;
        }
        let mut u16 = 0usize;
        let line_edits = edits.entry(ids[k].clone()).or_default();
        for (ci, &ch) in chars.iter().enumerate() {
            let w = ch.len_utf16();
            if matches!(
                ch,
                '\u{0004}' | '\u{0007}' | '\u{00AD}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'
            ) {
                line_edits.push((u16, u16 + w, String::new()));
            } else if ch == '\u{0008}' {
                let prev_non_ws = ci > 0 && !chars[ci - 1].is_whitespace();
                let next_non_ws = chars.get(ci + 1).is_some_and(|c| !c.is_whitespace());
                let rep = if prev_non_ws && next_non_ws {
                    " ".to_owned()
                } else {
                    String::new()
                };
                line_edits.push((u16, u16 + w, rep));
            } else if ch == ' ' && ci > 0 {
                let prev = chars[ci - 1];
                let next = chars.get(ci + 1).copied();
                let after_punct = chars.get(ci + 2).copied();
                let after_punct2 = chars.get(ci + 3).copied();
                let next_is_sp_punct = match next {
                    Some(',') => {
                        prev.is_alphanumeric() || matches!(prev, ')' | ']' | '\u{201D}' | '"')
                    }
                    Some('.') => {
                        let two_alnum_before = ci >= 2
                            && chars[ci - 2].is_alphanumeric()
                            && prev.is_alphanumeric();
                        let legal_abbrev_before = prev.is_ascii_alphabetic() && {
                            let tok_before: String = chars[..ci]
                                .iter()
                                .rev()
                                .take_while(|c| c.is_ascii_alphabetic())
                                .collect::<String>()
                                .chars()
                                .rev()
                                .collect::<String>()
                                .to_ascii_lowercase();
                            matches!(
                                tok_before.as_str(),
                                "v" | "s" | "ss" | "r" | "c" | "p" | "pp" | "no" | "nos"
                                    | "para" | "paras" | "art" | "sec" | "ch" | "ed" | "eds"
                                    | "vol" | "ibid" | "supra" | "infra" | "fig"
                            )
                        };
                        let close_punct = matches!(prev, ')' | ']' | '\u{201D}' | '"');
                        let ends_tok = after_punct.is_none_or(|c| {
                            c.is_whitespace() || (legal_abbrev_before && c.is_ascii_digit())
                        });
                        let is_dot_leader = after_punct == Some('.')
                            || (after_punct == Some(' ') && after_punct2 == Some('.'));
                        (two_alnum_before || close_punct || legal_abbrev_before)
                            && ends_tok
                            && !is_dot_leader
                    }
                    _ => false,
                };
                if next_is_sp_punct {
                    line_edits.push((u16, u16 + w, String::new()));
                }
            }
            u16 += w;
        }
    }
    let heading_line_ids: HashSet<&str> = structure
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Heading)
        .filter_map(|n| n.line_ids.first().map(String::as_str))
        .collect();
    for (k, txt) in texts.iter().enumerate() {
        let pua = pua_symbol_edits(txt);
        let rm = kerning_split_roman_heading_edits(txt);
        let cs = citation_spacing_edits(txt);
        let bh = broken_hyphenation_edits(txt);
        let uo = if heading_line_ids.contains(ids[k].as_str()) {
            unspaced_outline_heading_edits(txt)
        } else {
            Vec::new()
        };
        let sc: Vec<_> = letter_spaced_small_caps_edits(txt)
            .into_iter()
            .filter(|(s, e, _)| !rm.iter().any(|(rs, re, _)| *s < *re && *rs < *e))
            .collect();
        if !pua.is_empty()
            || !rm.is_empty()
            || !cs.is_empty()
            || !bh.is_empty()
            || !uo.is_empty()
            || !sc.is_empty()
        {
            let line_edits = edits.entry(ids[k].clone()).or_default();
            let push_non_overlapping = |dst: &mut Vec<(usize, usize, String)>, items: Vec<(usize, usize, String)>| {
                for ed in items {
                    if !dst.iter().any(|other| other.0 < ed.1 && ed.0 < other.1 || *other == ed) {
                        dst.push(ed);
                    }
                }
            };
            push_non_overlapping(line_edits, pua);
            push_non_overlapping(line_edits, rm);
            push_non_overlapping(line_edits, cs);
            push_non_overlapping(line_edits, bh);
            push_non_overlapping(line_edits, uo);
            push_non_overlapping(line_edits, sc);
        }
    }
    if crate::post_passes::PostPassProfile::for_doc_type(structure.doc_type.as_deref())
        .small_caps_title_repair
    {
        const MINOR_WORDS: &[&str] = &[
            "a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or",
            "the", "to", "de", "du", "des", "la", "le", "les", "et", "ou", "en", "au",
            "aux", "sur", "par", "pour", "dans",
        ];
        let count_sc_transitions = |word: &str| -> usize {
            let core = word.trim_matches(|c: char| !c.is_alphabetic());
            if core.chars().count() < 4 || !core.chars().any(char::is_lowercase) {
                return 0;
            }
            if core.starts_with("Mc")
                || core.starts_with("Mac")
                || core.starts_with("O'")
                || core.starts_with("O\u{2019}")
            {
                return 0;
            }
            let mut trans = 0usize;
            let mut prev_low = false;
            for c in core.chars() {
                if prev_low && c.is_uppercase() {
                    trans += 1;
                }
                prev_low = c.is_lowercase();
            }
            trans
        };
        let lid_to_idx: HashMap<&str, usize> = ids
            .iter()
            .enumerate()
            .map(|(k, id)| (id.as_str(), k))
            .collect();
        for n in &structure.nodes {
            if n.role != Some(PrimaryRole::Title) {
                continue;
            }
            let mut anom_words = 0usize;
            let mut multi_trans = 0usize;
            for lid in &n.line_ids {
                if let Some(&k) = lid_to_idx.get(lid.as_str()) {
                    for w in texts[k].split_whitespace() {
                        let tr = count_sc_transitions(w);
                        if tr >= 1 {
                            anom_words += 1;
                        }
                        if tr >= 2 {
                            multi_trans += 1;
                        }
                    }
                }
            }
            if anom_words < 2 && multi_trans == 0 {
                continue;
            }
            let mut is_first_title_word = true;
            let mut after_colon = false;
            for lid in &n.line_ids {
                let Some(&k) = lid_to_idx.get(lid.as_str()) else {
                    continue;
                };
                let txt = texts[k].as_str();
                let mut byte_idx = 0usize;
                let line_edits = edits.entry(ids[k].clone()).or_default();
                while byte_idx < txt.len() {
                    let Some(rel_start) = txt[byte_idx..].find(|c: char| !c.is_whitespace()) else {
                        break;
                    };
                    let w_start = byte_idx + rel_start;
                    let w_end = txt[w_start..]
                        .find(char::is_whitespace)
                        .map_or(txt.len(), |r| w_start + r);
                    let w = &txt[w_start..w_end];
                    let core = w.trim_matches(|c: char| !c.is_alphabetic());
                    let all_upper = !core.is_empty() && !core.chars().any(char::is_lowercase);
                    let tr = count_sc_transitions(w);
                    let low = core.to_lowercase();
                    let starts_low = core.chars().next().is_some_and(char::is_lowercase);
                    if !core.is_empty() && !all_upper && (tr >= 1 || starts_low) {
                        let keep_lower = !is_first_title_word
                            && !after_colon
                            && MINOR_WORDS.contains(&low.as_str());
                        let mut fixed = String::with_capacity(w.len());
                        let mut seen_alpha = false;
                        for ch in w.chars() {
                            if ch.is_alphabetic() {
                                if !seen_alpha && !keep_lower {
                                    for uc in ch.to_uppercase() {
                                        fixed.push(uc);
                                    }
                                } else {
                                    for lc in ch.to_lowercase() {
                                        fixed.push(lc);
                                    }
                                }
                                seen_alpha = true;
                            } else {
                                fixed.push(ch);
                            }
                        }
                        if fixed != w {
                            line_edits.push((
                                utf16_len(&txt[..w_start]),
                                utf16_len(&txt[..w_end]),
                                fixed,
                            ));
                        }
                    }
                    is_first_title_word = false;
                    after_colon = w.ends_with([':', '\u{2014}', '-']);
                    byte_idx = w_end;
                }
            }
        }
    }
}

/// Builds the structure graph (`DocumentStructure`) from the settled moves, evidence, runs, notes, and reading order.
#[allow(clippy::too_many_arguments)]
pub fn write_structure(
    pages: &[Page],
    slots: &Slots,
    evidence: &Evidence,
    fences: &Fences,
    runs: &Runs,
    decision: &crate::model::decide::Decision,
    views: &[LineView],
    index: &PdfTextIndex,
    decided: &Decided,
    notes: Vec<StructureNode>,
    identity: &StructureIdentity,
    order: &[usize],
    reader: bool,
    oracle_given: bool,
) -> Result<DocumentStructure> {
    // The units the moves make: each line opening one or in the one its move names; as a line joins its unit the seam
    // with the unit's line before it is written (`joining::seam`): a dropped hyphen a manuscript edit, a join with no
    // space a join, a page crossed a continuation; and each hyphen inside a line that splits a word
    // (`joining::split_words`) an edit. A line's move is DOC's where it read one and neither reads the line as a note's,
    // the run members tier 0 opens on kept: DOC reads the same table, so its reading of a marker names one of this
    // reading's. The pairer's notes lie over the units: a line a note holds is the note's and no unit's, and a line of
    // the note band no note holds is the body's, a paragraph of its own from each note label.
    let oracle = oracle_given || std::env::var_os("LEGALPDF_DOC_ORACLE").is_some();
    let moves = &decision.moves;
    let mut notes = notes;
    // (TEMP diagnostic's watched lines, read once.)
    let watched_lines = std::env::var("LEGALPDF_DEBUG_LINES").ok();
    let texts: Vec<String> = fences
        .order
        .iter()
        .map(|&slot| slots.line(pages, slot).text.clone())
        .collect();
    let ids: Vec<String> = fences
        .order
        .iter()
        .map(|&slot| slots.line(pages, slot).id.clone())
        .collect();
    // Each line's source fragment (UTF-16) and page, what a seam is written in.
    let fragment = |id: &str| index.line(id).map(|f| (f.range, f.page_index));
    let vocabulary = legal_pdf_core::profile::tally("finish.vocabulary", || {
        crate::text::joining::vocabulary(pages)
    });
    let mut edits: HashMap<String, Vec<(usize, usize, String)>> = HashMap::new();
    let mut joins: Vec<SourceJoin> = Vec::new();
    let mut continuations: Vec<SourceContinuation> = Vec::new();
    let place_of: HashMap<&str, usize> = ids
        .iter()
        .enumerate()
        .map(|(k, id)| (id.as_str(), k))
        .collect();
    let mut noted = vec![false; ids.len()];
    for k in notes
        .iter()
        .flat_map(|note| &note.line_ids)
        .filter_map(|id| place_of.get(id.as_str()))
    {
        noted[*k] = true;
    }
    let mut units: Vec<Unit> = Vec::new();
    // Each unit by its first line, and each line's unit.
    let mut unit_at: HashMap<usize, usize> = HashMap::new();
    let mut unit_of: Vec<Option<usize>> = vec![None; ids.len()];
    // The body unit the note band's lines no note holds go on in.
    let mut given: Option<usize> = None;
    let mut last_body_line_u: Option<(usize, usize, usize)> = None;
    let mut last_body_was_back = false;
    // The lines the parser opened a constituent document on; a start on a line of no region passes to the next unit.
    let mut started: Vec<usize> = Vec::new();
    for (k, line) in views.iter().enumerate() {
        let chosen = &moves[k];
        if chosen.starts {
            started.push(k);
        }
        let back = chosen.region == NOTE;
        // TEMP diagnostic (remove before landing; prints only for the line ids in LEGALPDF_DEBUG_LINES).
        if let Some(watched) = watched_lines.as_deref() {
            if watched.split(',').any(|w| w == ids[k]) {
                let holder = notes.iter().find(|note| note.line_ids.iter().any(|id| *id == ids[k]));
                eprintln!("LINE {} region {} noted {} note {:?}", ids[k], chosen.region, noted[k],
                    holder.map(|note| (note.id.clone(), note.kind, note.label.clone(), note.line_ids.len(), note.line_ids.first().cloned())));
            }
        }
        if chosen.region == 0 || noted[k] {
            given = None;
            last_body_line_u = None;
            last_body_was_back = false;
            continue;
        }
        let region = if back { TEXT } else { chosen.region };
        let single = matches!(region, LINE_LABEL | PAGE_LABEL);
        let cur_page_idx = slots.line(pages, fences.order[k]).page_index;
        let held = if back {
            given
                .filter(|_| evidence.label[fences.order[k].index()].is_none())
                .or_else(|| {
                    if evidence.label[fences.order[k].index()].is_some() {
                        return None;
                    }
                    let (prev_page, prev_u, prev_k) = last_body_line_u?;
                    if prev_page != cur_page_idx
                        || !matches!(REGIONS[usize::from(units[prev_u].region)], "text" | "quote")
                    {
                        return None;
                    }
                    let pt = texts[prev_k].trim_end();
                    (!pt.ends_with(['.', '!', '?', ':', '"', '\u{201D}', ')'])).then_some(prev_u)
                })
        } else {
            chosen
                .resumes
                .and_then(|first| unit_at.get(&(first as usize)).copied())
                .or_else(|| {
                    if !last_body_was_back
                        || chosen.starts
                        || chosen.markers.is_some()
                        || evidence.label[fences.order[k].index()].is_some()
                        || !matches!(REGIONS[usize::from(region)], "text" | "quote")
                    {
                        return None;
                    }
                    let (prev_page, prev_u, prev_k) = last_body_line_u?;
                    if prev_page != cur_page_idx {
                        return None;
                    }
                    let pt = texts[prev_k].trim_end();
                    let ct = texts[k].trim_start();
                    (!pt.ends_with(['.', '!', '?'])
                        && ct.chars().next().is_some_and(|c| {
                            c.is_lowercase() || matches!(c, ',' | ';' | ')' | ']')
                        }))
                    .then_some(prev_u)
                })
        };
        let u = if let Some(u) = held {
            u
        } else {
            // The unit's marker: the reading's own where it names its markers (the first, wherever it stands), else the
            // marker of the line's reading; a unit counting on the margin's number prints its marker on the margin's line.
            let named = chosen.markers.as_ref().filter(|_| !back);
            let marker_line = match (named, chosen.reading, line.margin()) {
                (Some(named), ..) => named.first().map_or(k, |mark| mark.0 as usize),
                (None, Some(MARGIN), Some((margin, _))) if !back => margin as usize,
                _ => k,
            };
            let text = texts[marker_line].clone();
            let marker = if let Some(named) = named {
                named
                    .first()
                    .map(|&(_, start, end)| (start as usize, end as usize))
            } else if back {
                None
            } else if chosen.reading == Some(OPENING) {
                opening(&text, false)
            } else {
                line.reading(chosen.reading)
                    .and_then(|r| opening(&text, r.worded()))
            }
            .filter(|&(start, end)| {
                if region == TEXT && named.is_none() {
                    let st = ScalarText::new(&text);
                    if st.slice_utf16(start..end).is_some_and(|s| s.trim() == "I") {
                        let rest = st
                            .slice_utf16(end..text.encode_utf16().count())
                            .unwrap_or_default();
                        if rest.starts_with(char::is_whitespace)
                            && rest.trim_start().chars().next().is_some_and(char::is_lowercase)
                        {
                            return false;
                        }
                    }
                }
                true
            });
            // A unit's label is its marker as printed ("12", "(a)", "[4]"), a line number's or page label's its text.
            let printed = |(start, end): (usize, usize)| {
                ScalarText::new(&text)
                    .slice_utf16(start..end)
                    .unwrap_or_default()
                    .trim()
                    .trim_end_matches('.')
                    .to_owned()
            };
            let label = if single {
                Some(text.trim().to_owned())
            } else {
                marker.map(printed)
            };
            let level = if chosen.opens && region == HEADING {
                chosen.level.max(1) as usize
            } else {
                0
            };
            units.push(Unit {
                region,
                opener: k,
                lines: Vec::new(),
                marker,
                marker_line,
                label,
                level,
                last: None,
                page_start: None,
            });
            unit_at.insert(k, units.len() - 1);
            units.len() - 1
        };
        given = back.then_some(u);
        if matches!(REGIONS[usize::from(units[u].region)], "text" | "quote") {
            last_body_line_u = Some((cur_page_idx, u, k));
            last_body_was_back = back;
        } else {
            last_body_line_u = None;
            last_body_was_back = false;
        }
        unit_of[k] = Some(u);
    }
    // Never let a TEXT or QUOTE unit span across an intervening heading or title (e.g. a drop-cap continuation or
    // mis-resumed prose/quote column running past an intervening heading).
    if !oracle {
        split_units_across_heading_barriers(&mut units, &mut unit_of, order);
        split_prose_paragraphs_geometric(
            pages,
            slots,
            fences,
            &texts,
            order,
            &mut units,
            &mut unit_of,
        );
    }
    // Each unit's lines, in the order they are written (`order`, each written line's place: the parser's order, or a
    // reader's of each page's lines).
    let mut unit_url_open: Vec<bool> = vec![false; units.len()];
    for (k, u) in order.iter().filter_map(|&k| Some((k, unit_of[k]?))) {
        let region = units[u].region;
        units[u].lines.push(k);
        let written = texts[k].trim();
        if (!matches!(
            REGIONS[usize::from(region)],
            "furniture" | "page_label" | "line_label"
        ) || (region == crate::model::regions::FURNITURE && units[u].lines.len() >= 1))
            && !written.is_empty()
        {
            let prev_u_open = unit_url_open[u];
            if let Some((range, page)) = fragment(&ids[k]) {
                let unit = &mut units[u];
                if let Some(j) = unit.last {
                    let prev_start = fragment(&ids[j])
                        .expect("a unit's last line is indexed")
                        .0
                        .start;
                    let separator = join_line_seam(
                        j,
                        prev_start,
                        written,
                        range.start,
                        &ids,
                        &texts,
                        &vocabulary,
                        &mut edits,
                        &mut joins,
                        prev_u_open,
                    );
                    if let Some((_, from)) = unit.page_start.filter(|&(held, _)| held != page) {
                        let kind = if unit.region == HEADING {
                            ContinuationKind::Heading
                        } else {
                            ContinuationKind::Paragraph
                        };
                        continuations.push(SourceContinuation {
                            kind,
                            from,
                            to: range.start,
                            separator: Some(separator.to_owned()),
                        });
                    }
                }
                if unit.page_start.is_none_or(|(held, _)| held != page) {
                    unit.page_start = Some((page, range.start));
                }
                unit.last = Some(k);
            }
            for at in split_words(&texts[k], &vocabulary) {
                edits
                    .entry(ids[k].clone())
                    .or_default()
                    .push((at, at + 1, String::new()));
            }
            for (us, ue, rep) in url_internal_space_edits(&texts[k], prev_u_open) {
                edits
                    .entry(ids[k].clone())
                    .or_default()
                    .push((us, ue, rep));
            }
            for (ds, de, drep) in spacing_diacritic_edits(&texts[k]) {
                edits
                    .entry(ids[k].clone())
                    .or_default()
                    .push((ds, de, drep));
            }
            unit_url_open[u] = is_url_open_str(&texts[k], prev_u_open);
        }
    }
    if !oracle {
        merge_drop_cap_units(
            &mut units,
            &mut unit_of,
            order,
            &ids,
            &texts,
            index,
            &vocabulary,
            &mut joins,
        );
    }
    // Nodes, their ranges in UTF-16 code units of the text, as the index places the lines; their parents are the
    // outline's (`assemble_outline`).
    let line_range = |k: usize| index.line(&ids[k]).map(|l| l.range);
    let mut nodes: Vec<StructureNode> = Vec::new();
    // A written page's line set apart keeps the id its line's kind gives it, as the projection reads such lines.
    let folios: HashSet<&str> = pages
        .iter()
        .filter_map(|page| page.printed_label_line_id.as_deref())
        .collect();
    let unit_ids: Vec<String> = units
        .iter()
        .enumerate()
        .map(|(u, unit)| {
            let id = ids[unit.opener].as_str();
            match REGIONS[usize::from(unit.region)] {
                "line_label" => format!("{id}:line"),
                "furniture" | "page_label" => format!(
                    "{id}:{}",
                    if folios.contains(id) {
                        "page"
                    } else {
                        "furniture"
                    }
                ),
                _ => format!("unit-{:06}", u + 1),
            }
        })
        .collect();
    // TEMP lever "ladder-depths" (remove before landing): each node's own depth, by its id, where its line opens more than
    // one rung of a provision ladder.
    let ladder_depths =
        legal_structure_model::lever("ladder-depths");
    let count_roots =
        legal_structure_model::lever("count-roots");
    let mut own_depths: HashMap<String, usize> = HashMap::new();
    // Each page a node: its text's range (an empty one where its text would open, where it prints none), its index, and
    // where its text was read from.
    emit_page_nodes(pages, index, &mut nodes);
    emit_unit_nodes(
        pages,
        fences,
        runs,
        views,
        index,
        moves,
        &ids,
        &texts,
        &units,
        &unit_ids,
        oracle,
        reader,
        watched_lines.as_deref(),
        ladder_depths,
        count_roots,
        &mut own_depths,
        &mut nodes,
    );
    // The pairer's notes, over the lines they claim, whatever the moves made of them: consecutive lines run through
    // `join_line_seam` so wrapped hyphens rejoin cleanly, a note over a page keeps that separator on its continuation,
    // and a hyphen inside its line that splits a word is an edit.
    collect_note_seams(
        &notes,
        index,
        &place_of,
        &ids,
        &texts,
        &vocabulary,
        &mut edits,
        &mut joins,
        &mut continuations,
    );
    nodes.append(&mut notes);
    if reader {
        crate::tables_post::emit_reader_tables(
            index,
            fences,
            order,
            &ids,
            &texts,
            moves,
            &units,
            &unit_ids,
            oracle,
            &mut nodes,
            &mut continuations,
        );
    } else {
        nodes.extend(crate::graph::table_nodes(
            index,
            fences.tables.iter().enumerate(),
            ORIGIN,
        )?);
        nodes.extend(crate::graph::quotation_nodes(index, decided, ORIGIN)?);
    }
    // Text tier 0 read as no region's lies outside the body: furniture. (A reader's line of no region is a line it says
    // nothing of, and no node is made of it.)
    for (k, chosen) in moves.iter().enumerate() {
        if reader || chosen.region != 0 || noted[k] || texts[k].trim().is_empty() {
            continue;
        }
        let Some(range) = line_range(k) else { continue };
        let mut node = StructureNode::new(
            format!("none-{:06}", k + 1),
            NodeKind::Prose,
            range,
            ORIGIN,
            Derivation::Heuristic,
            None,
        );
        node.role = Some(PrimaryRole::Furniture);
        node.ranges = vec![range];
        node.line_ids = vec![ids[k].clone()];
        nodes.push(node);
    }
    // The constituent documents the parser opened, each of the kind its move names, else the kind the constituents
    // reader names its opening line, else a document.
    let starts: Vec<crate::model::constituents::Start> = started
        .iter()
        .map(|&k| {
            // (A reader's document opens on the first line written of the unit its line opens.)
            let opening = unit_of[k]
                .filter(|_| reader)
                .and_then(|u| units[u].lines.first().copied());
            let id = ids[opening.unwrap_or(k)].clone();
            let kind = moves[k].document.clone().unwrap_or_else(|| {
                fences
                    .starts
                    .iter()
                    .find(|start| start.line_id == id)
                    .map_or("document", |start| start.kind())
                    .to_owned()
            });
            crate::model::constituents::Start::new(id, &kind)
        })
        .collect();
    nodes.extend(legal_pdf_constituents::constituents(index, pages, &starts));
    let mut structure = DocumentStructure::new(
        identity.document_id(),
        "local-pdf",
        index.text().to_owned(),
        ORIGIN,
    );
    structure.origins.push(Origin {
        id: legal_structure_model::NOTE_PAIRING_ORIGIN.to_owned(),
    });
    structure.source_sha256 = Some(identity.source_sha256.clone());
    // The source's own kind of document, where its first line's move names it.
    structure.doc_type = moves
        .first()
        .filter(|first| !first.starts)
        .and_then(|first| first.document.clone());
    structure.nodes = nodes;
    if !oracle {
        crate::post_passes::run_post_passes(&mut structure, index, pages);
    }
    assemble_structure_outline(
        &units,
        &unit_ids,
        &ids,
        &texts,
        moves,
        fences,
        evidence,
        runs,
        index,
        decided,
        watched_lines.as_deref(),
        oracle,
        &own_depths,
        &mut structure,
    )?;
    // A judgment's numbered paragraphs are t0's (`read_judgment_paragraphs`): each of its numbers the unit carrying it,
    // with the extent the reading holds; a number no unit carries a node of its own; a number off its count none. The
    // reading is the fences', all `Decided` reads for it. On a line a model reads as a provision the number is the
    // provision's: a contract's clauses count as paragraphs do, and no paragraph stands over them. Tier 0's rules read
    // the same numbers, and nothing here overrules them.
    structure.source_fragments = index.lines.clone();
    apply_text_cleanup_and_small_caps_edits(&texts, &ids, &structure, &mut edits);
    for (line, written) in edits {
        let held = structure.manuscript_edits.entry(line).or_default();
        for edit in written {
            if !held
                .iter()
                .any(|other| other.0 < edit.1 && edit.0 < other.1 || *other == edit)
            {
                held.push(edit);
            }
        }
        held.sort_by_key(|edit| (edit.0, edit.1));
    }
    structure.joins.extend(joins);
    structure.continuations = Some(continuations);
    if !reader {
        let apart: HashSet<&str> = moves
            .iter()
            .enumerate()
            .filter(|(_, m)| matches!(m.region, FURNITURE | PAGE_LABEL | LINE_LABEL | PROVISION))
            .map(|(k, _)| ids[k].as_str())
            .collect();
        crate::graph::read_judgment_paragraphs(&mut structure, pages, decided, &apart);
    }
    structure.profile = identity.profile;
    Ok(structure)
}

#[cfg(test)]
mod tests {
    use super::join_line_seam;
    use legal_structure_model::SourceJoin;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn join_line_seam_strips_hyphen_and_adds_empty_join() {
        let ids = vec!["l1".to_owned(), "l2".to_owned()];
        let texts = vec!["  see rebut-".to_owned(), "table presumption".to_owned()];
        let vocab = (HashSet::from(["rebuttable".to_owned()]), HashSet::new());
        let mut edits: HashMap<String, Vec<(usize, usize, String)>> = HashMap::new();
        let mut joins: Vec<SourceJoin> = Vec::new();

        let sep = join_line_seam(
            0,
            100,
            texts[1].trim(),
            120,
            &ids,
            &texts,
            &vocab,
            &mut edits,
            &mut joins,
            false,
        );
        assert_eq!(sep, "");
        assert_eq!(edits.get("l1"), Some(&vec![(11, 12, String::new())]));
        assert_eq!(joins.len(), 1);
        assert_eq!((joins[0].from, joins[0].to, joins[0].separator.as_str()), (100, 120, ""));
    }

    #[test]
    fn join_line_seam_preserves_space_without_hyphen() {
        let ids = vec!["l1".to_owned(), "l2".to_owned()];
        let texts = vec!["constitutional".to_owned(), "law".to_owned()];
        let vocab = (HashSet::new(), HashSet::new());
        let mut edits = HashMap::new();
        let mut joins = Vec::new();

        let sep = join_line_seam(0, 10, "law", 30, &ids, &texts, &vocab, &mut edits, &mut joins, false);
        assert_eq!(sep, " ");
        assert!(edits.is_empty());
        assert!(joins.is_empty());
    }

    #[test]
    fn join_line_seam_joins_url_slash_and_open_angle_without_space() {
        let ids = vec!["l1".to_owned(), "l2".to_owned()];
        let texts = vec!["see <https://aeso.ca/".to_owned(), "assets/doc.pdf>".to_owned()];
        let vocab = (HashSet::new(), HashSet::new());
        let mut edits = HashMap::new();
        let mut joins = Vec::new();

        let sep = join_line_seam(
            0,
            10,
            texts[1].trim(),
            40,
            &ids,
            &texts,
            &vocab,
            &mut edits,
            &mut joins,
            false,
        );
        assert_eq!(sep, "");
        assert!(edits.is_empty());
        assert_eq!(joins.len(), 1);
        assert_eq!((joins[0].from, joins[0].to, joins[0].separator.as_str()), (10, 40, ""));
    }

    #[test]
    fn detect_swallowed_next_note_splits_valid_notes_and_skips_years_or_opened() {
        use super::detect_swallowed_next_note;
        let opened = HashSet::from([18u32, 22u32]);
        assert_eq!(
            detect_swallowed_next_note("  19 See Brown, supra note 3.", true, 18, &opened),
            Some((19, 2, 4))
        );
        assert_eq!(
            detect_swallowed_next_note("19See Brown, supra.", false, 18, &opened),
            Some((19, 0, 2))
        );
        assert_eq!(
            detect_swallowed_next_note("2020 Annual Report.", true, 2019, &opened),
            None
        );
        assert_eq!(
            detect_swallowed_next_note("22 Already opened note.", true, 21, &opened),
            None
        );
        assert_eq!(
            detect_swallowed_next_note("19 cases discussed below.", true, 18, &opened),
            None
        );
        assert_eq!(
            detect_swallowed_next_note("19 See Brown.", false, 18, &opened),
            None
        );
        assert_eq!(
            detect_swallowed_next_note("53.\tSupra note 26.", true, 52, &opened),
            Some((53, 0, 2))
        );
        assert_eq!(
            detect_swallowed_next_note("56.\t[1983] 1 SCR 704.", true, 55, &opened),
            Some((56, 0, 2))
        );
        assert_eq!(
            detect_swallowed_next_note("57) \"Quoted cite.\"", true, 56, &opened),
            Some((57, 0, 2))
        );
        assert_eq!(
            detect_swallowed_next_note("58) lowercase continuation", true, 57, &opened),
            None
        );
    }

    #[test]
    fn looks_like_doc_author_byline_guards_titles_and_catches_bylines() {
        use super::looks_like_doc_author_byline;
        assert!(looks_like_doc_author_byline("SAAMBAVI MANO\u{2020}"));
        assert!(looks_like_doc_author_byline("Anne Merritt*"));
        assert!(looks_like_doc_author_byline("By Jane Doe"));
        assert!(looks_like_doc_author_byline("John Smith, JD"));
        assert!(looks_like_doc_author_byline("Erez Aloni and Regine Tremblay"));
        assert!(!looks_like_doc_author_byline("An Empirical Study of Privacy Law"));
        assert!(!looks_like_doc_author_byline("Part II: Constitutional Remedies"));
        assert!(!looks_like_doc_author_byline("Constitutional Judicial Review"));
    }

    #[test]
    fn is_url_fragment_heading_rejects_urls_and_allows_titles() {
        use super::is_url_fragment_heading;
        assert!(is_url_fragment_heading("<https://www.law.umich.edu/special/exoneration"));
        assert!(is_url_fragment_heading("https://doi.org/10.1037/law0000238"));
        assert!(is_url_fragment_heading(".pdf>"));
        assert!(!is_url_fragment_heading("III. Constitutional Remedies"));
    }

    #[test]
    fn wave5a_standalone_note_split_and_non_heading_caption_speaker_byline() {
        use super::{detect_standalone_next_note_line, is_non_heading_caption_or_speaker};
        let opened = HashSet::from([69u32]);
        assert_eq!(
            detect_standalone_next_note_line("70", 69, &opened, Some("Egypt, on behalf of G77/China.")),
            Some((70, 0, 2))
        );
        assert_eq!(
            detect_standalone_next_note_line("70", 69, &opened, Some("continued lowercase tail.")),
            None
        );

        assert!(is_non_heading_caption_or_speaker("Table 1: Constitutional Claims"));
        assert!(is_non_heading_caption_or_speaker("Tableau IV - Donnees"));
        assert!(is_non_heading_caption_or_speaker("Figure 2. Overview"));
        assert!(is_non_heading_caption_or_speaker("MR. PETRAS: Great, thank you very much."));
        assert!(is_non_heading_caption_or_speaker("RT: And you taught Comparative Law, did you not?"));
        assert!(is_non_heading_caption_or_speaker("LR- Um, yes I reviewed the record."));
        assert!(is_non_heading_caption_or_speaker("by Lyndsey Delamont and Meaghan McWhinnie"));
        assert!(is_non_heading_caption_or_speaker("Meghan Robinson*"));
        assert!(!is_non_heading_caption_or_speaker("Table of Contents"));
        assert!(!is_non_heading_caption_or_speaker("II. Constitutional Remedies"));
        assert!(!is_non_heading_caption_or_speaker("By Way of Summary"));

        use super::starts_with_list_item_marker;
        assert!(starts_with_list_item_marker("(e) require a public body to disclose;"));
        assert!(starts_with_list_item_marker("(iii) procedural safeguards apply;"));
        assert!(starts_with_list_item_marker("1) first item in list"));
        assert!(!starts_with_list_item_marker("(1) Every person who..."));
        assert!(!starts_with_list_item_marker("(a) The Constitution Act provides..."));

        use super::detect_horizontal_next_note;
        let opened_h = HashSet::from([52u32]);
        let h_line = "52.\t[1981] 1 SCR 312 [Blaikie 2]. 53.\tSupra note 26.";
        assert_eq!(
            detect_horizontal_next_note(h_line, 0, 52, &opened_h, None),
            Some((53, 34, 35, 37, 37))
        );
    }

    #[test]
    fn wave6_list_markers_small_caps_drop_cap_and_skipped_notes() {
        use super::{
            detect_horizontal_next_note, detect_standalone_next_note_line,
            detect_swallowed_next_note, is_drop_cap_continuation, starts_with_adj_dot_list_marker,
            starts_with_list_item_marker,
        };

        assert!(starts_with_list_item_marker("1. forms or documents used;"));
        assert!(starts_with_list_item_marker("3. agency/authority to bind;"));
        assert!(!starts_with_list_item_marker("1. Every person who..."));
        assert!(starts_with_adj_dot_list_marker("2. Uppercase adjacent item"));

        assert!(is_drop_cap_continuation(&[0], &["uring the 1930s".to_owned()]));
        assert!(is_drop_cap_continuation(&[0], &["HE court held that".to_owned()]));
        assert!(is_drop_cap_continuation(&[0], &["HIS Essay examines".to_owned()]));
        assert!(is_drop_cap_continuation(
            &[0, 1],
            &["HE".to_owned(), "Supreme Court held".to_owned()]
        ));
        assert!(!is_drop_cap_continuation(&[0], &["HE CONSTITUTION".to_owned()]));
        assert!(!is_drop_cap_continuation(&[0], &["In the beginning".to_owned()]));

        let opened_111 = HashSet::from([111u32]);
        assert_eq!(
            detect_swallowed_next_note("113.\tSupra note 5.", true, 111, &opened_111),
            Some((113, 0, 3))
        );
        assert_eq!(
            detect_swallowed_next_note("113.\u{00A0}Supra note 5.", true, 111, &opened_111),
            Some((113, 0, 3))
        );
        assert_eq!(
            detect_standalone_next_note_line("113", 111, &opened_111, Some("Supra note 5.")),
            Some((113, 0, 3))
        );
        assert_eq!(
            detect_horizontal_next_note("111.\tFirst cite. 113.\tSupra note 5.", 0, 111, &opened_111, None),
            Some((113, 16, 17, 20, 20))
        );

        use super::recover_symbolic_or_bracket_label;
        assert_eq!(
            recover_symbolic_or_bracket_label("* Author affiliation note."),
            Some("*".to_owned())
        );
        assert_eq!(
            recover_symbolic_or_bracket_label("  \u{2217} Corresponding author."),
            Some("*".to_owned())
        );
        assert_eq!(
            recover_symbolic_or_bracket_label("\u{2020} Assistant Professor."),
            Some("\u{2020}".to_owned())
        );
        assert_eq!(
            recover_symbolic_or_bracket_label("\u{2021} Second author."),
            Some("\u{2021}".to_owned())
        );
        assert_eq!(
            recover_symbolic_or_bracket_label("\u{00A7} Special note."),
            Some("\u{00A7}".to_owned())
        );
        assert_eq!(
            recover_symbolic_or_bracket_label("[12] See Brown, supra note 3."),
            Some("12".to_owned())
        );
        assert_eq!(
            recover_symbolic_or_bracket_label("(4)\tR. v. Oakes."),
            Some("4".to_owned())
        );
        assert_eq!(recover_symbolic_or_bracket_label("[0] Zero note."), None);
        assert_eq!(recover_symbolic_or_bracket_label("[2020] 1 SCR 1."), None);
        assert_eq!(recover_symbolic_or_bracket_label("(4)no_space"), None);
    }

    #[test]
    fn wave9b_insert_body_node_in_order_preserves_reading_order_and_quotes() {
        use super::insert_body_node_in_order;
        use legal_structure_model::{Derivation, NodeKind, ScalarRange, StructureNode};

        let mk = |id: &str, kind: NodeKind, start: usize, end: usize| {
            StructureNode::new(id.to_owned(), kind, ScalarRange { start, end }, "t", Derivation::Native, None)
        };
        let mut nodes = vec![
            mk("p1", NodeKind::Page, 0, 500),
            mk("u1", NodeKind::Prose, 10, 80),
            mk("u1:quote", NodeKind::Quote, 10, 80),
            mk("u3", NodeKind::Prose, 200, 300),
            mk("n1", NodeKind::Footnote, 50, 90),
        ];
        insert_body_node_in_order(&mut nodes, mk("u2", NodeKind::Prose, 120, 180));
        let ids: Vec<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(ids, vec!["p1", "u1", "u1:quote", "u2", "u3", "n1"]);
    }

    #[test]
    fn normalizes_heading_hierarchy_across_journal_conventions() {
        use super::{classify_heading_series, normalize_heading_hierarchy, HeadingSeries};
        use legal_structure_model::{Derivation, NodeKind, ScalarRange, StructureNode};
        use std::collections::HashMap;

        let build_and_norm = |items: &[(&str, usize)]| -> Vec<usize> {
            let mut full = String::new();
            let mut nodes = Vec::new();
            let mut levels = HashMap::new();
            for (idx, &(h, raw_lvl)) in items.iter().enumerate() {
                if !full.is_empty() {
                    full.push('\n');
                }
                let start = full.encode_utf16().count();
                full.push_str(h);
                let end = full.encode_utf16().count();
                let mut n = StructureNode::new(
                    format!("h-{idx}"),
                    NodeKind::Heading,
                    ScalarRange { start, end },
                    "t",
                    Derivation::Heuristic,
                    None,
                );
                n.level = Some(raw_lvl);
                let lid = format!("line-{idx}");
                n.line_ids = vec![lid.clone()];
                levels.insert(lid, raw_lvl);
                nodes.push(n);
            }
            normalize_heading_hierarchy(&mut nodes, &full, &mut levels);
            nodes.iter().map(|n| n.level.unwrap_or(0)).collect()
        };

        // 9775 (CAN-BAR-REV): 1. / 2. -> A) / B) / C) -> 1) / 2) -> 3. / 4.
        assert_eq!(
            build_and_norm(&[
                ("1. Introduction", 1),
                ("2. R v Aitken", 1),
                ("A) Testimony", 1),
                ("How do you interpret?", 2),
                ("B) Conclusions", 1),
                ("C) Appeal Decision", 2),
                ("1) Characterization", 3),
                ("2) Reliability", 3),
                ("3. Improving Assessment", 3),
                ("4. Conclusion", 3),
            ]),
            vec![1, 1, 2, 3, 2, 2, 3, 3, 1, 1]
        );

        // 14032 (OTTAWA-L-REV): I. -> A. / B. -> 1..6 -> IV.
        assert_eq!(
            build_and_norm(&[
                ("I.\tINTRODUCTION", 1),
                ("III.\tEFFETS", 1),
                ("A.\tEffets généraux", 2),
                ("B.\tCas spécifiques", 2),
                ("1.\tInstitutions", 1),
                ("5.\tIncarcération", 3),
                ("6.\tCrise scolaire", 1),
                ("IV.\tCONCLUSION", 1),
            ]),
            vec![1, 1, 2, 2, 3, 3, 3, 1]
        );

        // 15599 (MAN-LJ): I. -> B. -> 1.Entering / 4. -> ii. / iii. -> V.
        assert_eq!(
            build_and_norm(&[
                ("ABSTRACT", 1),
                ("I. INTRODUCTION", 1),
                ("B. Transparency", 2),
                ("1.Entering the Field", 3),
                ("4.Increase Proactive Disclosure", 4),
                ("ii. Difficulties", 3),
                ("iii. Shortages", 3),
                ("V. CONCLUSION", 1),
            ]),
            vec![1, 1, 2, 3, 3, 4, 4, 1]
        );

        // 7699 (INTER-GENTES) + min-level shift + E. Conclusion stays L2
        assert_eq!(
            build_and_norm(&[
                ("Abstract", 1),
                ("Introduction", 3),
                ("I. IHL & Social Media", 1),
                ("E. Conclusion", 2),
                ("Conclusion", 2),
            ]),
            vec![1, 1, 1, 2, 1]
        );

        // Decimal headings & non-false-positive guards
        assert_eq!(
            build_and_norm(&[
                ("1.1 Overview", 2),
                ("1.2.1 Subpoint", 4),
                ("U.S. Policy", 2),
            ]),
            vec![1, 2, 1]
        );
        assert_eq!(classify_heading_series("U.S. Policy"), None);
        assert_eq!(classify_heading_series("I think so"), None);
        assert_eq!(
            classify_heading_series("PART II: Overview").map(|(s, _)| s),
            Some(HeadingSeries::UpperRoman(0))
        );
    }

    #[test]
    fn kerning_split_roman_heading_edits_collapses_split_roman_prefixes() {
        let apply = |s: &str| -> String {
            let mut out = s.to_owned();
            for (start, end, rep) in super::kerning_split_roman_heading_edits(s).into_iter().rev() {
                out.replace_range(start..end, &rep);
            }
            out
        };
        assert_eq!(
            apply("I V. Attitudes to International Law"),
            "IV. Attitudes to International Law"
        );
        assert_eq!(apply("  V I. Consensus"), "  VI. Consensus");
        assert_eq!(apply("V I I I) Reasons"), "VIII) Reasons");
        assert_eq!(apply("I V."), "IV.");
        assert_eq!(apply("I. Introduction"), "I. Introduction");
        assert_eq!(apply("I Want That."), "I Want That.");
        assert_eq!(apply("I V.I. Lenin"), "I V.I. Lenin");
    }
}
