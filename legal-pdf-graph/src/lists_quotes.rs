//! Quote/list overlays: identifying quoted statutory/subclause items and propagating Quote containers.

use crate::model::regions::{REGIONS, TABLE};
use crate::write::Unit;

use crate::text::text_index::PdfTextIndex;
use legal_structure_model::{DocumentStructure, NodeKind, PrimaryRole, ScalarText};
use std::collections::{HashMap, HashSet};

pub(crate) fn starts_with_list_item_marker(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("states parties")
        || lower.contains("parties to the conflict")
        || lower.contains("constitution")
        || lower.contains("injured state")
        || lower.contains("her majesty")
    {
        return false;
    }
    if let Some(after_open) = trimmed.strip_prefix('(') {
        if let Some((marker, rest)) = after_open.split_once(')') {
            let valid_alpha_or_roman = (marker.len() == 1
                && marker.bytes().all(|b| b.is_ascii_lowercase()))
                || ((1..=4).contains(&marker.len())
                    && marker
                        .bytes()
                        .all(|b| matches!(b, b'i' | b'v' | b'x' | b'l' | b'c')));
            if valid_alpha_or_roman && rest.chars().next().is_some_and(char::is_whitespace) {
                return true;
            }
        }
    }
    let d_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=2).contains(&d_len) {
        return false;
    }
    let rest = &trimmed[d_len..];
    if let Some(after_paren) = rest.strip_prefix(')') {
        return after_paren.chars().next().is_some_and(char::is_whitespace);
    }
    if let Some(after_dot) = rest.strip_prefix('.') {
        let trimmed_after = after_dot.trim_start();
        return trimmed_after.len() < after_dot.len()
            && trimmed_after.chars().next().is_some_and(char::is_lowercase);
    }
    false
}

pub(crate) fn starts_with_adj_dot_list_marker(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("states parties")
        || lower.contains("parties to the conflict")
        || lower.contains("constitution")
        || lower.contains("injured state")
        || lower.contains("her majesty")
    {
        return false;
    }
    let d_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    (1..=2).contains(&d_len)
        && trimmed[d_len..]
            .strip_prefix('.')
            .is_some_and(|after_dot| after_dot.chars().next().is_some_and(char::is_whitespace))
}

/// Identifies `quote` units (or existing `list_item` units) that open with list/subclause markers
/// or form adjacent runs of quoted list items.
pub(crate) fn classify_quote_list_units(
    units: &[Unit],
    texts: &[String],
    reader: bool,
    oracle: bool,
) -> Vec<bool> {
    let starts_after_quote_lower = |t: &str| {
        let trimmed = t.trim();
        let after_marker = if let Some(after_open) = trimmed.strip_prefix('(') {
            after_open.split_once(')').map(|(_, rest)| rest)
        } else {
            None
        };
        after_marker
            .map(|r| r.trim_start().trim_start_matches(['"', '\u{201C}', '\'']))
            .is_some_and(|r| r.chars().next().is_some_and(char::is_lowercase))
    };
    let mut is_list_unit: Vec<bool> = units
        .iter()
        .map(|u| !u.lines.is_empty() && REGIONS[usize::from(u.region)] == "list_item")
        .collect();
    if !reader || oracle {
        return is_list_unit;
    }
    let quote_texts: Vec<String> = units
        .iter()
        .map(|u| {
            if u.region == TABLE || REGIONS[usize::from(u.region)] != "quote" || u.lines.len() > 200
            {
                String::new()
            } else {
                u.lines
                    .iter()
                    .map(|&k| texts[k].trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        })
        .collect();
    let active: Vec<usize> = (0..units.len())
        .filter(|&ui| {
            !units[ui].lines.is_empty()
                && (units[ui].region == TABLE
                    || !matches!(
                        REGIONS[usize::from(units[ui].region)],
                        "furniture" | "page_label" | "line_label" | "note"
                    ))
        })
        .collect();
    let quote_list_seed = |t: &str| {
        if !starts_with_list_item_marker(t) && !starts_with_adj_dot_list_marker(t) {
            return false;
        }
        let trimmed = t.trim();
        let d_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        let is_digit_paren_or_dot = (1..=2).contains(&d_len)
            && (trimmed[d_len..].starts_with(')') || trimmed[d_len..].starts_with('.'));
        is_digit_paren_or_dot || starts_after_quote_lower(t)
    };
    let seq_marker_key = |t: &str| -> Option<(u8, u32)> {
        let trimmed = t.trim();
        if let Some(after_open) = trimmed.strip_prefix('(') {
            let (m, rest) = after_open.split_once(')')?;
            if !rest.chars().next().is_some_and(char::is_whitespace) {
                return None;
            }
            if m.len() == 1 && m.as_bytes()[0].is_ascii_lowercase() {
                return Some((1, u32::from(m.as_bytes()[0] - b'a') + 1));
            }
            if (1..=4).contains(&m.len())
                && m.bytes().all(|b| matches!(b, b'i' | b'v' | b'x'))
            {
                let mut val = 0i32;
                let mut prev = 0i32;
                for &b in m.as_bytes().iter().rev() {
                    let v = match b {
                        b'i' => 1,
                        b'v' => 5,
                        _ => 10,
                    };
                    val += if v < prev { -v } else { v };
                    prev = v;
                }
                if let Ok(n) = u32::try_from(val) {
                    if (1..=30).contains(&n) {
                        return Some((2, n));
                    }
                }
            }
        }
        let d_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=2).contains(&d_len) {
            let rest = &trimmed[d_len..];
            if (rest.starts_with('.') || rest.starts_with(')'))
                && rest[1..].chars().next().is_some_and(char::is_whitespace)
            {
                if let Ok(n) = trimmed[..d_len].parse::<u32>() {
                    if (1..=50).contains(&n) {
                        return Some((if rest.starts_with(')') { 3 } else { 4 }, n));
                    }
                }
            }
        }
        None
    };
    for (idx, &ui) in active.iter().enumerate() {
        let t = quote_texts[ui].as_str();
        if t.is_empty() {
            continue;
        }
        if let Some((kind, seq)) = seq_marker_key(t) {
            let prev_seq = idx
                .checked_sub(1)
                .and_then(|p| seq_marker_key(&quote_texts[active[p]]))
                .is_some_and(|(pk, ps)| pk == kind && seq > ps && seq <= ps + 2);
            let next_seq = active
                .get(idx + 1)
                .and_then(|&n| seq_marker_key(&quote_texts[n]))
                .is_some_and(|(nk, ns)| nk == kind && ns > seq && ns <= seq + 2);
            if prev_seq || next_seq {
                is_list_unit[ui] = true;
                continue;
            }
        }
        if !quote_list_seed(t) {
            continue;
        }
        let d_len = t.bytes().take_while(|b| b.is_ascii_digit()).count();
        let is_paren_num = (1..=2).contains(&d_len) && t[d_len..].starts_with(')');
        if is_paren_num {
            is_list_unit[ui] = true;
            continue;
        }
        let prev_seed = idx
            .checked_sub(1)
            .is_some_and(|p| quote_list_seed(&quote_texts[active[p]]));
        let next_seed = active
            .get(idx + 1)
            .is_some_and(|&n| quote_list_seed(&quote_texts[n]));
        let is_lower_dot = (1..=2).contains(&d_len) && t[d_len..].starts_with('.');
        if is_lower_dot || prev_seed || next_seed {
            is_list_unit[ui] = true;
        }
    }
    loop {
        let mut changed = false;
        for (idx, &ui) in active.iter().enumerate() {
            if is_list_unit[ui] || quote_texts[ui].is_empty() {
                continue;
            }
            let adj = idx.checked_sub(1).is_some_and(|p| is_list_unit[active[p]])
                || active.get(idx + 1).is_some_and(|&n| is_list_unit[n]);
            if adj
                && (starts_with_list_item_marker(&quote_texts[ui])
                    || starts_with_adj_dot_list_marker(&quote_texts[ui]))
            {
                is_list_unit[ui] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    is_list_unit
}

/// Computes which `ListItem` units in `quote` or adjacent quoted sequences require a `Quote` overlay node.
pub(crate) fn compute_quote_overlays_for_lists(
    units: &[Unit],
    texts: &[String],
    unit_order: &[usize],
    is_list_unit: &[bool],
    reader: bool,
    oracle: bool,
) -> Vec<bool> {
    let mut emit_quote_for_list: Vec<bool> = vec![false; units.len()];
    if !reader || oracle {
        return emit_quote_for_list;
    }
    let unit_text = |u: usize| -> String {
        units[u]
            .lines
            .iter()
            .map(|&k| texts[k].trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let is_paren_subclause = |t: &str| -> bool {
        let trimmed = t.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '"' | '\u{201C}' | '\'')
        });
        let Some(after_open) = trimmed.strip_prefix('(') else {
            return false;
        };
        let Some((marker, rest)) = after_open.split_once(')') else {
            return false;
        };
        let valid_alpha = marker.len() == 1 && marker.bytes().all(|b| b.is_ascii_alphabetic());
        let valid_roman = (1..=4).contains(&marker.len())
            && marker.bytes().all(|b| {
                matches!(
                    b,
                    b'i' | b'v' | b'x' | b'l' | b'c' | b'I' | b'V' | b'X' | b'L' | b'C'
                )
            });
        let valid_num = (1..=2).contains(&marker.len()) && marker.bytes().all(|b| b.is_ascii_digit());
        let valid_dec = (3..=4).contains(&marker.len())
            && marker.contains('.')
            && marker
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.');
        (valid_alpha || valid_roman || valid_num || valid_dec)
            && (rest.is_empty() || rest.chars().next().is_some_and(char::is_whitespace))
    };
    let ends_with_closing_quote = |t: &str| -> bool { t.trim_end().ends_with(['"', '\u{201D}']) };
    let starts_quoted_after_marker = |t: &str| -> bool {
        let trimmed = t.trim_start();
        let after_marker = if let Some(after_open) = trimmed.strip_prefix('(') {
            after_open.split_once(')').map(|(_, r)| r.trim_start())
        } else if let Some(tok) = trimmed.split_whitespace().next() {
            if tok.ends_with(['.', ')']) && tok.len() <= 4 {
                Some(trimmed[tok.len()..].trim_start())
            } else {
                None
            }
        } else {
            None
        };
        let Some(rest) = after_marker else {
            return false;
        };
        let Some(first_q) = rest.chars().next().filter(|&c| matches!(c, '"' | '\u{201C}')) else {
            return false;
        };
        let inner = &rest[first_q.len_utf8()..];
        let close_pos = inner.find(['"', '\u{201D}']);
        close_pos.is_none_or(|p| {
            let after_close = inner[p + inner[p..].chars().next().map_or(1, char::len_utf8)..].trim();
            p >= inner.len().saturating_sub(6)
                || p >= 80
                || after_close.starts_with(['(', '['])
                || (!after_close.is_empty()
                    && after_close.chars().all(|c| c.is_ascii_digit() || c == '.'))
        })
    };
    let ends_mid_sentence = |t: &str| -> bool {
        let trimmed = t.trim();
        if trimmed.is_empty() {
            return false;
        }
        let lower = trimmed.to_ascii_lowercase();
        let last_w = lower.split_whitespace().next_back().unwrap_or("");
        matches!(last_w, "when" | "that" | "follows:" | "follow:" | "or" | "and")
            || trimmed.ends_with([',', ';', ':', '\u{2014}', '-'])
            || !trimmed
                .trim_end_matches(['"', '\u{201D}', '\'', ')'])
                .ends_with(['.', '!', '?'])
    };
    let ordered_active: Vec<usize> = unit_order
        .iter()
        .copied()
        .filter(|&u| {
            !units[u].lines.is_empty()
                && units[u].region != TABLE
                && !matches!(
                    REGIONS[usize::from(units[u].region)],
                    "furniture" | "page_label" | "line_label" | "note"
                )
        })
        .collect();
    let mut is_effective_quote: Vec<bool> = units
        .iter()
        .enumerate()
        .map(|(u, unit)| {
            if unit.region == TABLE || unit.lines.len() > 200 {
                return false;
            }
            let reg = REGIONS[usize::from(unit.region)];
            if reg == "quote" {
                return true;
            }
            if reg == "list_item" {
                let t = unit_text(u);
                return starts_quoted_after_marker(&t);
            }
            false
        })
        .collect();
    for (u, &flag) in is_effective_quote.iter().enumerate() {
        if flag && is_list_unit[u] {
            emit_quote_for_list[u] = true;
        }
    }
    loop {
        let mut changed = false;
        for (pos, &u) in ordered_active.iter().enumerate() {
            let reg = REGIONS[usize::from(units[u].region)];
            if emit_quote_for_list[u]
                || is_effective_quote[u]
                || units[u].lines.len() > 200
                || !matches!(reg, "quote" | "list_item")
            {
                continue;
            }
            let t = unit_text(u);
            let is_lowercase_cont = is_list_unit[u] && t.chars().next().is_some_and(char::is_lowercase);
            if !(is_paren_subclause(&t) || (reg == "quote" && is_list_unit[u]) || is_lowercase_cont) {
                continue;
            }
            let prev_mid_q = pos.checked_sub(1).is_some_and(|p| {
                let pu = ordered_active[p];
                let pu_txt = unit_text(pu);
                let prev_non_closing = !ends_with_closing_quote(&pu_txt);
                let starts_lower_after_marker = is_paren_subclause(&t)
                    && t.split_once(')')
                        .and_then(|(_, after)| after.trim_start().chars().next())
                        .is_some_and(char::is_lowercase);
                is_effective_quote[pu]
                    && (ends_mid_sentence(&pu_txt)
                        || (prev_non_closing && is_paren_subclause(&t))
                        || starts_lower_after_marker
                        || (!is_lowercase_cont
                            && (reg == "quote"
                                || (is_list_unit[pu] && prev_non_closing))))
            });
            let next_q = ordered_active.get(pos + 1).is_some_and(|&nu| {
                let is_retro_sub = is_paren_subclause(&t)
                    && !ends_with_closing_quote(&t)
                    && is_list_unit[nu]
                    && is_effective_quote[nu];
                let reg_ok = !is_lowercase_cont && (reg == "quote" || !is_list_unit[nu] || ends_mid_sentence(&t));
                is_effective_quote[nu] && (reg_ok || is_retro_sub)
            });
            if prev_mid_q || next_q {
                emit_quote_for_list[u] = true;
                is_effective_quote[u] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    emit_quote_for_list
}

fn looks_like_bib_node_text(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    if low.contains("http://")
        || low.contains("https://")
        || low.contains("doi.org")
        || low.contains(" pp.")
        || low.contains(" no. ")
    {
        return true;
    }
    let bytes = low.as_bytes();
    for i in 0..bytes.len().saturating_sub(5) {
        if bytes[i] == b'('
            && (bytes[i + 1..i + 5].starts_with(b"19") || bytes[i + 1..i + 5].starts_with(b"20"))
            && bytes[i + 3].is_ascii_digit()
            && bytes[i + 4].is_ascii_digit()
            && bytes[i + 5] == b')'
        {
            return true;
        }
    }
    false
}

/// Strips spurious `:quote` overlays or standalone `NodeKind::Quote` labels caused by
/// single-line first-line indentation or bibliography hanging-indent continuations.
pub(crate) fn strip_spurious_indented_and_bib_quotes(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
    bib_mode: bool,
) {
    const LOWERCASE_CITE_STARTS: &[&str] = &[
        "supra", "infra", "ibid", "id.", "v.", "et", "c.", "s.", "ss.", "p.", "pp.", "n.", "nn.",
        "e.g.", "i.e.",
    ];
    let st = ScalarText::new(&structure.text);
    let quote_overlay_bases: HashSet<String> = structure
        .nodes
        .iter()
        .filter_map(|n| n.id.strip_suffix(":quote").map(str::to_owned))
        .collect();

    let mut page_bib_counts: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut visible_indices: Vec<usize> = Vec::new();
    let mut first_bib_heading_start: Option<usize> = None;
    for (idx, n) in structure.nodes.iter().enumerate() {
        if n.kind == NodeKind::Heading {
            let h = crate::post_passes::heading_text_str(&st, n)
                .trim()
                .trim_end_matches(['.', ':'])
                .to_ascii_lowercase();
            let h_tail = h.split_whitespace().last().unwrap_or("");
            if matches!(
                h_tail,
                "references" | "bibliography" | "bibliographie" | "sources"
            ) || h.ends_with("works cited")
                || h.ends_with("reference list")
                || h.ends_with("selected bibliography")
            {
                first_bib_heading_start = Some(
                    first_bib_heading_start.map_or(n.range.start, |prev| prev.min(n.range.start)),
                );
            }
        }
        if matches!(
            n.kind,
            NodeKind::Page | NodeKind::Footnote | NodeKind::Endnote | NodeKind::Row | NodeKind::Cell
        ) || (n.kind == NodeKind::Section && n.role != Some(PrimaryRole::Heading))
            || matches!(
                n.role,
                Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
            )
            || quote_overlay_bases.contains(&n.id)
        {
            continue;
        }
        let tr = crate::post_passes::node_text_str(&st, n);
        if tr.trim().is_empty() {
            continue;
        }
        visible_indices.push(idx);
        if bib_mode
            && matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            && n.role != Some(PrimaryRole::Title)
        {
            let is_bib = looks_like_bib_node_text(&tr);
            for p in crate::post_passes::node_pages(n, index, page_spans) {
                let entry = page_bib_counts.entry(p).or_insert((0, 0));
                entry.0 += 1;
                if is_bib {
                    entry.1 += 1;
                }
            }
        }
    }

    let is_visual_caption_quote = |qt: &str| -> bool {
        let trimmed = qt.trim();
        if trimmed.chars().count() > 300 || trimmed.starts_with(['"', '\u{201C}', '\u{00AB}']) {
            return false;
        }
        let low = trimmed.to_ascii_lowercase();
        const PREFS: &[&str] = &[
            "figure", "fig.", "table", "chart", "graph", "exhibit", "tableau", "graphique",
        ];
        let Some(rest) = PREFS.iter().find_map(|&p| {
            low.strip_prefix(p)
                .filter(|r| p.ends_with('.') || r.starts_with(char::is_whitespace))
        }) else {
            return false;
        };
        let rest = rest.trim_start();
        let dlen = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if dlen == 0 {
            return false;
        }
        let tail = &rest[dlen..];
        let tail = if tail.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic()) {
            &tail[1..]
        } else {
            tail
        };
        tail.trim_start()
            .starts_with([':', '.', '-', '\u{2013}', '\u{2014}'])
    };

    let mut drop_ids: HashSet<String> = HashSet::new();
    let mut convert_ids: HashSet<String> = HashSet::new();

    for (vi, &ni) in visible_indices.iter().enumerate() {
        let q = &structure.nodes[ni];
        if q.kind != NodeKind::Quote {
            continue;
        }
        let qt_owned = crate::post_passes::node_text_str(&st, q);
        let qt = qt_owned.trim();
        let q_pgs = crate::post_passes::node_pages(q, index, page_spans);
        let is_overlay = q.id.ends_with(":quote");

        if is_visual_caption_quote(qt) {
            if is_overlay {
                drop_ids.insert(q.id.clone());
            } else {
                convert_ids.insert(q.id.clone());
            }
            continue;
        }

        let prev_same = vi.checked_sub(1).and_then(|pi| {
            let pnode = &structure.nodes[visible_indices[pi]];
            let ppgs = crate::post_passes::node_pages(pnode, index, page_spans);
            q_pgs.iter().any(|p| ppgs.contains(p)).then_some(pnode)
        });
        let prev_ends_colon = prev_same.is_some_and(|p| {
            crate::post_passes::node_text_str(&st, p)
                .trim_end()
                .ends_with(':')
        });
        let prev_terminated = prev_same.is_none_or(|p| {
            let pt = crate::post_passes::node_text_str(&st, p);
            let ptr = pt.trim();
            ptr.is_empty()
                || ptr.ends_with(['.', '!', '?', ':', ';', '\u{201D}', '"', '\u{2019}', '\'', ')'])
        });

        let mut spurious = false;
        if bib_mode {
            let after_bib_heading =
                first_bib_heading_start.is_some_and(|hs| q.range.start >= hs);
            let on_bib_page = after_bib_heading
                || q_pgs.iter().any(|p| {
                    page_bib_counts
                        .get(p)
                        .is_some_and(|&(tot, bib)| tot >= 2 && bib * 2 >= tot)
                });
            let starts_lower = qt.chars().next().is_some_and(char::is_lowercase);
            let starts_open_q = qt.starts_with(['"', '\u{201C}', '\u{00AB}']);
            let low_q = qt.to_ascii_lowercase();
            let is_url_doi = low_q.starts_with("http://")
                || low_q.starts_with("https://")
                || low_q.starts_with("<http")
                || low_q.starts_with("doi:")
                || low_q.starts_with("online:");
            if on_bib_page
                && (is_url_doi || (!prev_ends_colon && (starts_lower || (looks_like_bib_node_text(qt) && !starts_open_q))))
            {
                spurious = true;
            }
        }

        // Branch 1: Tiny lowercase wrapped fragment (<=3 words) after non-terminated prose/heading/quote/list.
        if !spurious
            && qt.split_whitespace().count() <= 3
            && qt.chars().next().is_some_and(char::is_lowercase)
            && !prev_terminated
            && prev_same.is_some_and(|p| {
                matches!(
                    p.kind,
                    NodeKind::Prose
                        | NodeKind::Paragraph
                        | NodeKind::Heading
                        | NodeKind::Quote
                        | NodeKind::ListItem
                )
            })
        {
            spurious = true;
        }

        // Strip `:quote` overlays on numbered outline items sandwiched between Section headings.
        if !spurious
            && is_overlay
            && prev_same.is_some_and(|p| p.kind == NodeKind::Section)
            && visible_indices
                .get(vi + 1)
                .is_some_and(|&ni2| structure.nodes[ni2].kind == NodeKind::Section)
            && qt.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            spurious = true;
        }

        if !spurious {
            if let Some(&n_idx) = visible_indices.get(vi + 1) {
                let nxt = &structure.nodes[n_idx];
                if matches!(nxt.kind, NodeKind::Prose | NodeKind::Paragraph)
                    && nxt.role != Some(PrimaryRole::Title)
                {
                    let n_pgs = crate::post_passes::node_pages(nxt, index, page_spans);
                    if q_pgs.iter().any(|p| n_pgs.contains(p)) {
                        let nt_owned = crate::post_passes::node_text_str(&st, nxt);
                        let nt = nt_owned.trim();
                        let next_starts_lower = nt.chars().next().is_some_and(char::is_lowercase);
                        let first_tok = nt.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
                        let is_cite_start = LOWERCASE_CITE_STARTS.iter().any(|c| {
                            first_tok == *c || first_tok.trim_end_matches(',') == *c
                        });
                        let ends_term = qt.ends_with([
                            '.', '?', '!', ':', ';', '\u{201D}', '"', '\u{2019}', '\'', ')',
                        ]);
                        let starts_open_q = qt.starts_with(['"', '\u{201C}', '\u{00AB}']);
                        if !qt.contains('\n')
                            && qt.chars().count() <= 110
                            && !starts_open_q
                            && !prev_ends_colon
                            && !ends_term
                            && next_starts_lower
                            && !is_cite_start
                        {
                            spurious = true;
                        }
                    }
                }
            }
        }

        if spurious {
            if is_overlay {
                drop_ids.insert(q.id.clone());
            } else {
                convert_ids.insert(q.id.clone());
            }
        }
    }

    if !convert_ids.is_empty() {
        for n in &mut structure.nodes {
            if convert_ids.contains(&n.id) {
                n.kind = NodeKind::Prose;
                if n.role.is_none() {
                    n.role = Some(PrimaryRole::Text);
                }
                if n.grammar.as_deref() == Some("display_quotation") {
                    n.grammar = None;
                }
            }
        }
    }
    if !drop_ids.is_empty() {
        structure.nodes.retain(|n| !drop_ids.contains(&n.id));
    }
}

/// Wraps front-matter epigraphs (short non-title prose on p0..=p2 ending with em/en-dash attribution)
/// in a `:quote` overlay with `grammar = "epigraph"`.
pub(crate) fn tag_early_epigraph_quotes(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let min_pg = page_spans.iter().map(|&(p, ..)| p).min().unwrap_or(0);
    let st = ScalarText::new(&structure.text);
    let quote_overlay_bases: HashSet<String> = structure
        .nodes
        .iter()
        .filter_map(|n| n.id.strip_suffix(":quote").map(str::to_owned))
        .collect();
    let vis_epi: Vec<usize> = structure
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            !matches!(
                n.kind,
                NodeKind::Page | NodeKind::Footnote | NodeKind::Endnote | NodeKind::Row | NodeKind::Cell | NodeKind::Section
            ) && !matches!(
                n.role,
                Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
            )
        })
        .map(|(i, _)| i)
        .collect();
    let mut overlays: Vec<legal_structure_model::StructureNode> = Vec::new();
    for (vi, &ni) in vis_epi.iter().enumerate() {
        let n = &structure.nodes[ni];
        if !matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            || n.role == Some(PrimaryRole::Title)
            || n.grammar.is_some()
            || quote_overlay_bases.contains(&n.id)
        {
            continue;
        }
        let pgs = crate::post_passes::node_pages(n, index, page_spans);
        if !pgs.first().is_some_and(|&p| p <= min_pg + 2) {
            continue;
        }
        let s = crate::post_passes::node_text_str(&st, n);
        let tr = s.trim();
        let clen = tr.chars().count();
        if !(40..=700).contains(&clen) {
            continue;
        }
        let lines: Vec<&str> = tr.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let (has_epi_attr, body_part) = if lines.len() >= 2 {
            let last = lines[lines.len() - 1];
            let rest = &last.trim_start_matches(['\u{2014}', '\u{2013}', '-', ' ']);
            let dash_attr = last.starts_with(['\u{2014}', '\u{2013}', '-'])
                && last.chars().count() < 160
                && rest.chars().next().is_some_and(char::is_uppercase)
                && rest.chars().any(char::is_lowercase);
            (dash_attr, lines[..lines.len() - 1].join(" "))
        } else {
            (false, String::new())
        };
        let next_is_dash_attr = !has_epi_attr
            && vi + 1 < vis_epi.len()
            && {
                let nxt = &structure.nodes[vis_epi[vi + 1]];
                matches!(nxt.kind, NodeKind::Prose | NodeKind::Paragraph) && {
                    let nt = crate::post_passes::node_text_str(&st, nxt);
                    let ntr = nt.trim();
                    let rest = ntr.trim_start_matches(['\u{2014}', '\u{2013}', '-', ' ']);
                    ntr.starts_with(['\u{2014}', '\u{2013}', '-'])
                        && ntr.chars().count() < 160
                        && rest.chars().next().is_some_and(char::is_uppercase)
                        && rest.chars().any(char::is_lowercase)
                }
            };
        if has_epi_attr && !body_part.is_empty() && body_part.chars().any(char::is_lowercase)
            || next_is_dash_attr && tr.chars().any(char::is_lowercase)
        {
            let mut q = legal_structure_model::StructureNode::new(
                format!("{}:quote", n.id),
                NodeKind::Quote,
                n.range.clone(),
                crate::model::ORIGIN,
                legal_structure_model::Derivation::Heuristic,
                None,
            );
            q.ranges = n.ranges.clone();
            q.line_ids = n.line_ids.clone();
            q.grammar = Some("epigraph".to_owned());
            overlays.push(q);
        }
    }
    for q in overlays {
        crate::write::insert_body_node_in_order(&mut structure.nodes, q);
    }
}
