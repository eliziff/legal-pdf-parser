//! Note-to-call linking: call search indexing plus unmatched numeric and symbolic footnote call resolution.

use crate::model::regions::REGIONS;
use crate::model::Evidence;
use crate::notes_post::NoteLineCtx;
use crate::text::text_index::PdfTextIndex;
use legal_structure_model::{ScalarRange, StructureNode};
use std::collections::{HashMap, HashSet};

pub(crate) struct CallSearchIndex<'a> {
    pub(crate) claimed_calls: HashSet<(usize, usize)>,
    pub(crate) marks_by_num: HashMap<u32, Vec<(usize, ScalarRange)>>,
    pub(crate) body_lines_by_page: HashMap<usize, Vec<(&'a str, &'a str)>>,
    pub(crate) extra_fallback_lines_by_page: HashMap<usize, Vec<(&'a str, &'a str)>>,
    pub(crate) noted_lines_by_page: HashMap<usize, Vec<(&'a str, &'a str)>>,
    pub(crate) is_endnote_doc: bool,
}

pub(crate) fn build_call_search_index<'a>(
    ctx: &NoteLineCtx<'a>,
    evidence: &Evidence,
    index: &PdfTextIndex,
    notes: &[StructureNode],
    noted_lines: &HashSet<usize>,
) -> CallSearchIndex<'a> {
    let claimed_calls: HashSet<(usize, usize)> = notes
        .iter()
        .flat_map(|node| node.calls.iter())
        .map(|r| (r.start, r.end))
        .collect();
    let mut marks_by_num: HashMap<u32, Vec<(usize, ScalarRange)>> = HashMap::new();
    let mut body_lines_by_page: HashMap<usize, Vec<(&'a str, &'a str)>> = HashMap::new();
    let mut extra_fallback_lines_by_page: HashMap<usize, Vec<(&'a str, &'a str)>> = HashMap::new();
    let mut noted_lines_by_page: HashMap<usize, Vec<(&'a str, &'a str)>> = HashMap::new();
    for (k, chosen) in ctx.moves.iter().enumerate() {
        let slot = ctx.fences.order[k];
        let src_line = ctx.slots.line(ctx.pages, slot);
        let lid = &src_line.id;
        let Some(page_info) = index.line(lid) else {
            continue;
        };
        let page_idx = page_info.page_index;
        if noted_lines.contains(&k) {
            noted_lines_by_page
                .entry(page_idx)
                .or_default()
                .push((lid.as_str(), src_line.text.as_str()));
            continue;
        }
        if chosen.region == 0 {
            let trimmed = src_line.text.trim();
            let has_word = trimmed.split_whitespace().any(|w| w.chars().any(char::is_alphabetic));
            let bare_or_punct_digits = (1..=6).contains(&trimmed.chars().count())
                && trimmed.chars().any(|c| c.is_ascii_digit())
                && trimmed.chars().all(|c| {
                    c.is_ascii_digit()
                        || matches!(
                            c,
                            '.' | ',' | ')' | ']' | '"' | '\u{201D}' | '\'' | '\u{2019}' | '?' | '!' | ' '
                        )
                });
            if has_word || bare_or_punct_digits {
                extra_fallback_lines_by_page
                    .entry(page_idx)
                    .or_default()
                    .push((lid.as_str(), src_line.text.as_str()));
            }
            continue;
        }
        if matches!(
            REGIONS[usize::from(chosen.region)],
            "furniture" | "page_label" | "line_label"
        ) {
            if REGIONS[usize::from(chosen.region)] == "furniture" {
                let trimmed = src_line.text.trim();
                let has_word = trimmed.split_whitespace().any(|w| w.chars().any(char::is_alphabetic));
                if has_word {
                    extra_fallback_lines_by_page
                        .entry(page_idx)
                        .or_default()
                        .push((lid.as_str(), src_line.text.as_str()));
                }
            }
            continue;
        }
        body_lines_by_page
            .entry(page_idx)
            .or_default()
            .push((lid.as_str(), src_line.text.as_str()));
        for &(val, s, e) in &evidence.marks[slot.index()] {
            if !(1..=999).contains(&val) {
                continue;
            }
            let Some(r) = index.global_range(lid, s as usize, e as usize) else {
                continue;
            };
            if !claimed_calls.contains(&(r.start, r.end)) {
                marks_by_num.entry(val).or_default().push((page_idx, r));
            }
        }
    }
    let is_endnote_doc = {
        let mut by_pg: HashMap<usize, usize> = HashMap::new();
        for n in notes {
            if let Some(&p) = n.page_indexes.first() {
                *by_pg.entry(p).or_default() += 1;
            }
        }
        let multi_note_pages = by_pg
            .iter()
            .filter(|(&p, &cnt)| {
                cnt >= 6
                    && p * 4 >= ctx.pages.len() * 2
                    && body_lines_by_page.get(&p).is_none_or(|b| b.len() <= 6)
            })
            .count();
        multi_note_pages >= 1
    };
    CallSearchIndex {
        claimed_calls,
        marks_by_num,
        body_lines_by_page,
        extra_fallback_lines_by_page,
        noted_lines_by_page,
        is_endnote_doc,
    }
}

pub(crate) fn link_unmatched_numeric_calls(
    pages_len: usize,
    index: &PdfTextIndex,
    call_idx: &mut CallSearchIndex<'_>,
    notes: &mut [StructureNode],
) {
    let is_inside_url_or_currency = |before: &str, after: &str| -> bool {
        let tok_b = before
            .rsplit_once(char::is_whitespace)
            .map_or(before, |(_, t)| t)
            .to_ascii_lowercase();
        let tok_a = after
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        tok_b.contains("http")
            || tok_b.contains("doi:")
            || tok_b.contains("www.")
            || tok_b.contains("://")
            || tok_b.contains('$')
            || (tok_b.contains('/') && tok_a.contains('/'))
    };

    let mut linked_bounds: HashMap<u32, (usize, usize)> = HashMap::new();
    for node in notes.iter() {
        if let Some(first_call) = node.calls.first() {
            if let Some(num) = node
                .label
                .as_deref()
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&n| (1..=999).contains(&n))
            {
                linked_bounds
                    .entry(num)
                    .or_insert((first_call.start, first_call.end));
            }
        }
    }

    for node in notes {
        if !node.calls.is_empty() || node.ranges.is_empty() {
            continue;
        }
        let Some(num) = node
            .label
            .as_deref()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| (1..=999).contains(&n))
        else {
            continue;
        };
        let Some(note_page) = node.page_indexes.first().copied() else {
            continue;
        };
        let bracketed_pick = linked_bounds
            .get(&num.saturating_sub(1))
            .zip(linked_bounds.get(&(num + 1)))
            .filter(|((_, lo), (hi, _))| num > 1 && lo < hi)
            .and_then(|(&(_, lo), &(hi, _))| {
                call_idx.marks_by_num.get(&num).and_then(|cands| {
                    let mut in_window = cands.iter().filter(|(_, r)| {
                        r.start >= lo
                            && r.end <= hi
                            && !call_idx.claimed_calls.contains(&(r.start, r.end))
                    });
                    let first = in_window.next()?;
                    in_window.next().is_none().then(|| first.1.clone())
                })
            });
        let pick = bracketed_pick.or_else(|| {
            call_idx.marks_by_num.get(&num).and_then(|cands| {
            cands
                .iter()
                .find(|(p, r)| *p == note_page && !call_idx.claimed_calls.contains(&(r.start, r.end)))
                .or_else(|| {
                    note_page.checked_sub(1).and_then(|prev_page| {
                        cands.iter().find(|(p, r)| {
                            *p == prev_page && !call_idx.claimed_calls.contains(&(r.start, r.end))
                        })
                    })
                })
                .or_else(|| {
                    let mut earlier = cands.iter().filter(|(p, r)| {
                        *p <= note_page
                            && (call_idx.is_endnote_doc || *p + 1 >= note_page)
                            && !call_idx.claimed_calls.contains(&(r.start, r.end))
                    });
                    let first = earlier.next()?;
                    if earlier.next().is_some() {
                        None
                    } else {
                        Some(first)
                    }
                })
                .map(|(_, r)| r.clone())
            })
        });
        let pick = pick.or_else(|| {
            let num_str = num.to_string();
            let mut search_pages: Vec<(usize, bool, bool)> = vec![(note_page, true, false)];
            if let Some(prev_p) = note_page.checked_sub(1) {
                search_pages.push((prev_p, true, false));
                if call_idx.is_endnote_doc {
                    for earlier_p in (0..prev_p).rev() {
                        search_pages.push((earlier_p, false, false));
                    }
                }
            }
            if !call_idx.is_endnote_doc && note_page + 1 < pages_len {
                search_pages.push((note_page + 1, false, false));
            }
            search_pages.push((note_page, false, true));

            for (target_page, allow_loose_space, noted_only) in search_pages {
                let mut candidates: Vec<(&str, &str, bool)> = Vec::new();
                if noted_only {
                    for &(lid, txt) in call_idx.noted_lines_by_page.get(&target_page).into_iter().flatten() {
                        if !node.line_ids.iter().any(|own| own == lid) {
                            candidates.push((lid, txt, true));
                        }
                    }
                } else {
                    for &(lid, txt) in call_idx.body_lines_by_page.get(&target_page).into_iter().flatten() {
                        candidates.push((lid, txt, false));
                    }
                    for &(lid, txt) in call_idx.extra_fallback_lines_by_page.get(&target_page).into_iter().flatten() {
                        candidates.push((lid, txt, true));
                    }
                }
                for (lid, text, strict_only) in &candidates {
                    let (lid, text, strict_only) = (*lid, *text, *strict_only);
                    if !noted_only && text.trim() == num_str {
                        let u16_s = text.len() - text.trim_start().len();
                        let u16_s = text[..u16_s].encode_utf16().count();
                        let u16_e = u16_s + num_str.encode_utf16().count();
                        if let Some(r) = index.global_range(lid, u16_s, u16_e) {
                            if !call_idx.claimed_calls.contains(&(r.start, r.end)) {
                                return Some(r);
                            }
                        }
                    }
                    for (byte_pos, _) in text.match_indices(&num_str) {
                        let before = &text[..byte_pos];
                        let after = &text[byte_pos + num_str.len()..];
                        if before.chars().next_back().is_some_and(|c| c.is_ascii_digit())
                            || after.chars().next().is_some_and(|c| c.is_ascii_digit())
                            || is_inside_url_or_currency(before, after)
                        {
                            continue;
                        }
                        let after_ok = after.is_empty()
                            || after.chars().next().is_some_and(|c| {
                                c.is_whitespace()
                                    || matches!(
                                        c,
                                        '.' | ','
                                            | ';'
                                            | ':'
                                            | '!'
                                            | '?'
                                            | ')'
                                            | ']'
                                            | '('
                                            | '['
                                            | '-'
                                            | '\u{2013}'
                                            | '\u{2014}'
                                            | '\u{2026}'
                                            | '\u{201D}'
                                            | '\u{2019}'
                                            | '\u{201C}'
                                            | '\u{2018}'
                                            | '\u{00AB}'
                                            | '\u{00BB}'
                                            | '"'
                                            | '\''
                                            | '/'
                                    )
                            });
                        if !after_ok {
                            continue;
                        }
                        let before_no_q = before.trim_end_matches(['"', '\u{201D}', '\u{2019}', '\'', ')', ']']);
                        let tail_no_q: String = before_no_q.chars().rev().take(6).collect::<String>().chars().rev().collect();
                        let tq: Vec<char> = tail_no_q.chars().collect();
                        let tn = tq.len();
                        let year_dot_ok = tn >= 5
                            && matches!(tq[tn - 1], '.' | ',')
                            && tq[tn - 5..tn - 1].iter().all(char::is_ascii_digit)
                            && tq[tn - 5..tn - 1]
                                .iter()
                                .collect::<String>()
                                .parse::<u32>()
                                .is_ok_and(|y| (1000..=2099).contains(&y))
                            && (tn == 5 || !tq[tn - 6].is_ascii_digit());
                        let before_tail: String = before.chars().rev().take(7).collect::<String>().chars().rev().collect();
                        let bchars: Vec<char> = before_tail.chars().collect();
                        let n = bchars.len();
                        let stripped_p = before.trim_end_matches(|c: char| {
                            matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '"' | '\'' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | '\u{2026}' | ' ')
                        });
                        let p_cnt = before.chars().count() - stripped_p.chars().count();
                        let last_two_alpha = {
                            let mut sc = stripped_p
                                .chars()
                                .rev()
                                .filter(|c| !matches!(c, '[' | ']'));
                            sc.next().is_some_and(char::is_alphabetic) && sc.next().is_some_and(char::is_alphabetic)
                        };
                        let pct_after_num = stripped_p.ends_with('%')
                            && stripped_p[..stripped_p.len() - 1]
                                .chars()
                                .next_back()
                                .is_some_and(|c| c.is_ascii_digit());
                        let punct_word_ok = n >= 1
                            && matches!(
                                bchars[n - 1],
                                '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '"' | '\'' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | '\u{2026}'
                            )
                            && (1..=4).contains(&p_cnt)
                            && (last_two_alpha
                                || pct_after_num
                                || (n >= 3
                                    && matches!(bchars[n - 1], '.' | ',' | '\u{201D}' | '"' | '\u{2019}' | ')')
                                    && stripped_p.ends_with('s')
                                    && stripped_p[..stripped_p.len() - 1]
                                        .chars()
                                        .rev()
                                        .take(2)
                                        .all(|c| c.is_ascii_digit())));
                        let bt_ellipsis = before.trim_end();
                        let ellipsis_ok = bt_ellipsis.ends_with('\u{2026}')
                            || bt_ellipsis.ends_with("[\u{2026}]")
                            || bt_ellipsis.ends_with("[...]")
                            || bt_ellipsis.ends_with(". . .");
                        let bracketed_call_ok = before.ends_with('[')
                            && after.starts_with(']')
                            && before[..before.len() - 1]
                                .trim_end()
                                .chars()
                                .next_back()
                                .is_some_and(|c| {
                                    c.is_alphabetic()
                                        || matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | '"' | '\u{201D}' | '\u{2026}')
                                });
                        let word_glued_ok = n >= 3
                            && (bchars[n - 3..n].iter().all(|c| c.is_alphabetic())
                                || (matches!(bchars[n - 1], 's' | 'S')
                                    && matches!(bchars[n - 2], '\'' | '\u{2019}')
                                    && bchars[n - 3].is_alphabetic()))
                            && (bchars[n - 1].is_lowercase()
                                || bchars[n - 3..n].iter().all(|c| c.is_ascii_uppercase()))
                            && after_ok;
                        let paren_year_dot_ok = n >= 6
                            && bchars[n - 1] == '.'
                            && bchars[n - 2] == ')'
                            && bchars[n - 6..n - 2].iter().all(char::is_ascii_digit);
                        let comma_prev_tok_ok = before.ends_with(',') && {
                            let bt = &before[..before.len() - 1];
                            let prev_digits: String = bt.chars().rev().take_while(|c| c.is_ascii_digit()).collect::<String>().chars().rev().collect();
                            let pre_idx = bt.len() - prev_digits.len();
                            let prefix_before = &bt[..pre_idx];
                            (1..=3).contains(&prev_digits.len())
                                && prev_digits.parse::<u32>().is_ok_and(|pv| pv == num.saturating_sub(1) || pv <= 999)
                                && !prefix_before.ends_with(['$', ',', ' '])
                                && prefix_before.chars().next_back().is_some_and(|c| c.is_alphabetic() || matches!(c, '.' | ')' | ']' | '\u{201D}' | '"'))
                        };
                        let comma_list_ok = !strict_only
                            && (comma_prev_tok_ok
                                || (after.starts_with(',')
                                    && (punct_word_ok || word_glued_ok || year_dot_ok)
                                    && after[1..]
                                        .chars()
                                        .next()
                                        .is_some_and(|c| c.is_ascii_digit())));
                        let check_sym_ok = before
                            .trim_end()
                            .chars()
                            .next_back()
                            .is_some_and(|c| matches!(c, '\u{2713}' | '\u{2714}' | '\u{2715}' | '\u{2610}' | '\u{2611}'));
                        let spaced_post_punct_ok = !strict_only && allow_loose_space && before.ends_with(' ') && {
                            let bt = before.trim_end();
                            let btc: Vec<char> = bt.chars().rev().take(4).collect::<String>().chars().rev().collect();
                            let m = btc.len();
                            let ends_sent = m >= 3
                                && matches!(btc[m - 1], '.' | '!' | '?')
                                && btc[m - 2].is_alphabetic()
                                && btc[m - 3].is_alphabetic();
                            let ends_quote_sent = m >= 4
                                && matches!(btc[m - 1], '"' | '\'' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | ')' | ']')
                                && matches!(btc[m - 2], '.' | '!' | '?')
                                && btc[m - 3].is_alphabetic()
                                && btc[m - 4].is_alphabetic();
                            let french_guil_end = m >= 3
                                && btc[m - 1] == '\u{00BB}'
                                && btc[m - 2].is_alphabetic()
                                && btc[m - 3].is_alphabetic();
                            let comma_bracketed_ok = m >= 3
                                && btc[m - 1] == ','
                                && btc[m - 2].is_alphabetic()
                                && btc[m - 3].is_alphabetic()
                                && target_page == note_page
                                && linked_bounds
                                    .get(&num.saturating_sub(1))
                                    .zip(linked_bounds.get(&(num + 1)))
                                    .filter(|((_, lo), (hi, _))| num > 1 && lo < hi)
                                    .is_some_and(|(&(_, lo), &(hi, _))| {
                                        let u16_s = before.encode_utf16().count();
                                        let u16_e = u16_s + num_str.encode_utf16().count();
                                        index
                                            .global_range(lid, u16_s, u16_e)
                                            .is_some_and(|r| r.start >= lo && r.end <= hi)
                                    });
                            let after_clean = after.is_empty()
                                || after.starts_with(' ')
                                || after.chars().next().is_some_and(|c| c.is_whitespace())
                                || ((french_guil_end || comma_bracketed_ok)
                                    && after.starts_with(['.', ',', ';', ':']));
                            (ends_sent || ends_quote_sent || ellipsis_ok || french_guil_end || comma_bracketed_ok)
                                && after_clean
                                && (french_guil_end
                                    || comma_bracketed_ok
                                    || after.trim_start().chars().next().is_none_or(|c| {
                                        c.is_uppercase() || c == '(' || c == '[' || c == '"' || c == '\u{201C}'
                                    }))
                        };
                        let leading_punct_call_ok = !noted_only && {
                            let bt = before.trim();
                            !bt.is_empty()
                                && bt.chars().count() <= 3
                                && bt.chars().all(|c| {
                                    matches!(
                                        c,
                                        '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '"' | '\u{201D}' | '\'' | '\u{2019}' | '\u{00BB}' | '\u{2026}'
                                    )
                                })
                                && bt.chars().any(|c| matches!(c, '.' | ',' | '?' | '!' | ';'))
                        };
                        let matched = if noted_only {
                            (punct_word_ok
                                && matches!(bchars[n - 1], '.' | '\u{201D}' | '"' | ')' | ']' | '\u{2026}'))
                                || ellipsis_ok
                                || bracketed_call_ok
                        } else {
                            year_dot_ok
                                || paren_year_dot_ok
                                || punct_word_ok
                                || leading_punct_call_ok
                                || ellipsis_ok
                                || bracketed_call_ok
                                || word_glued_ok
                                || comma_list_ok
                                || check_sym_ok
                                || spaced_post_punct_ok
                        };
                        if !matched {
                            continue;
                        }
                        let u16_s = text[..byte_pos].encode_utf16().count();
                        let u16_e = u16_s + num_str.encode_utf16().count();
                        if let Some(r) = index.global_range(lid, u16_s, u16_e) {
                            if !call_idx.claimed_calls.contains(&(r.start, r.end)) {
                                return Some(r);
                            }
                        }
                    }
                }
                // Fallback for multi-digit calls split by PDF glyph spacing (`2 6`) or wrapped across
                // two consecutive body lines (`courts,1` / `8 is ...`).
                if !noted_only && num >= 10 {
                    let prefix_call_ok = |before: &str| -> bool {
                        let before_tail: String = before.chars().rev().take(7).collect::<String>().chars().rev().collect();
                        let bchars: Vec<char> = before_tail.chars().collect();
                        let n = bchars.len();
                        let stripped_p = before.trim_end_matches(|c: char| {
                            matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '"' | '\'' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | '\u{2026}' | ' ')
                        });
                        let p_cnt = before.chars().count() - stripped_p.chars().count();
                        let last_two_alpha = {
                            let mut sc = stripped_p
                                .chars()
                                .rev()
                                .filter(|c| !matches!(c, '[' | ']'));
                            sc.next().is_some_and(char::is_alphabetic) && sc.next().is_some_and(char::is_alphabetic)
                        };
                        let punct_ok = n >= 1
                            && matches!(
                                bchars[n - 1],
                                '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '"' | '\'' | '\u{201D}' | '\u{2019}' | '\u{00BB}' | '\u{2026}'
                            )
                            && (1..=4).contains(&p_cnt)
                            && last_two_alpha;
                        let glued_ok = n >= 3
                            && bchars[n - 3..n].iter().all(|c| c.is_alphabetic())
                            && (bchars[n - 1].is_lowercase()
                                || bchars[n - 3..n].iter().all(|c| c.is_ascii_uppercase()));
                        let ellipsis_ok = before.trim_end().ends_with('\u{2026}');
                        punct_ok || glued_ok || ellipsis_ok
                    };
                    let after_call_ok = |after: &str| -> bool {
                        after.is_empty()
                            || after.chars().next().is_some_and(|c| {
                                c.is_whitespace()
                                    || matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '(' | '[' | '-' | '\u{2013}' | '\u{2014}' | '"' | '\'')
                            })
                    };
                    for split_idx in 1..num_str.len() {
                        let (d1, d2) = num_str.split_at(split_idx);
                        let spaced_pat = format!("{d1} {d2}");
                        for &(lid, text, strict_only) in &candidates {
                            if strict_only {
                                continue;
                            }
                            for (byte_pos, _) in text.match_indices(&spaced_pat) {
                                let before = &text[..byte_pos];
                                let after = &text[byte_pos + spaced_pat.len()..];
                                if before.chars().next_back().is_some_and(|c| c.is_ascii_digit())
                                    || after.chars().next().is_some_and(|c| c.is_ascii_digit())
                                    || is_inside_url_or_currency(before, after)
                                    || !prefix_call_ok(before)
                                    || !after_call_ok(after)
                                {
                                    continue;
                                }
                                let u16_s = text[..byte_pos].encode_utf16().count();
                                let u16_e = u16_s + spaced_pat.encode_utf16().count();
                                if let Some(r) = index.global_range(lid, u16_s, u16_e) {
                                    if !call_idx.claimed_calls.contains(&(r.start, r.end)) {
                                        return Some(r);
                                    }
                                }
                            }
                        }
                        if let Some(body_lines) = call_idx.body_lines_by_page.get(&target_page) {
                            for pair in body_lines.windows(2) {
                                let (lid1, t1) = pair[0];
                                let (_, t2) = pair[1];
                                let t1_tr = t1.trim_end();
                                let t2_tr = t2.trim_start();
                                if !t1_tr.ends_with(d1) || !t2_tr.starts_with(d2) {
                                    continue;
                                }
                                let before1 = &t1_tr[..t1_tr.len() - d1.len()];
                                let after2 = &t2_tr[d2.len()..];
                                if before1.chars().next_back().is_some_and(|c| c.is_ascii_digit())
                                    || after2.chars().next().is_some_and(|c| c.is_ascii_digit())
                                    || is_inside_url_or_currency(before1, after2)
                                    || !prefix_call_ok(before1)
                                    || !after_call_ok(after2)
                                {
                                    continue;
                                }
                                let u16_s = t1_tr[..t1_tr.len() - d1.len()].encode_utf16().count();
                                let u16_e = u16_s + d1.encode_utf16().count();
                                if let Some(r) = index.global_range(lid1, u16_s, u16_e) {
                                    if !call_idx.claimed_calls.contains(&(r.start, r.end)) {
                                        return Some(r);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            None
        });
        if let Some(r) = pick {
            linked_bounds.entry(num).or_insert((r.start, r.end));
            call_idx.claimed_calls.insert((r.start, r.end));
            node.calls.push(r);
        }
    }
}

/// Symbolic / author-star / InDesign \x04 call pairing (exact symbol run length 1..=4).
pub(crate) fn link_unmatched_symbolic_calls(
    pages_len: usize,
    index: &PdfTextIndex,
    call_idx: &mut CallSearchIndex<'_>,
    notes: &mut [StructureNode],
) {
    for node in notes {
        if !node.calls.is_empty() || node.ranges.is_empty() {
            continue;
        }
        let Some(lbl) = node.label.as_deref() else {
            continue;
        };
        let mut lchars = lbl.chars();
        let Some(first_c) = lchars.next() else {
            continue;
        };
        let syms: &[char] = match first_c {
            '*' | '\u{2217}' | '\u{F02A}' => &['*', '\u{2217}', '\u{F02A}'],
            '\u{2020}' => &['\u{2020}'],
            '\u{2021}' => &['\u{2021}'],
            '\u{00A7}' => &['\u{00A7}'],
            '\u{0004}' => &['\u{0004}'],
            _ => continue,
        };
        if !lchars.all(|c| syms.contains(&c)) {
            continue;
        }
        let target_len = lbl.chars().count();
        let Some(note_page) = node.page_indexes.first().copied() else {
            continue;
        };
        let mut pages_to_try = vec![note_page];
        if let Some(prev_page) = note_page.checked_sub(1) {
            pages_to_try.push(prev_page);
        }
        if note_page + 1 < pages_len {
            pages_to_try.push(note_page + 1);
        }
        for p in 0..=2 {
            if p < pages_len && !pages_to_try.contains(&p) {
                pages_to_try.push(p);
            }
        }
        'search_pages: for target_page in pages_to_try {
            let page_iter = call_idx
                .body_lines_by_page
                .get(&target_page)
                .into_iter()
                .flatten()
                .chain(
                    call_idx
                        .extra_fallback_lines_by_page
                        .get(&target_page)
                        .into_iter()
                        .flatten(),
                );
            for &(lid, text) in page_iter {
                let chars_with_pos: Vec<(usize, usize, char)> = {
                    let mut out = Vec::new();
                    let mut u16_pos = 0usize;
                    for (b, c) in text.char_indices() {
                        out.push((b, u16_pos, c));
                        u16_pos += c.len_utf16();
                    }
                    out
                };
                if chars_with_pos.len() < target_len {
                    continue;
                }
                for idx in 0..=chars_with_pos.len() - target_len {
                    if !chars_with_pos[idx..idx + target_len]
                        .iter()
                        .all(|&(_, _, c)| syms.contains(&c))
                    {
                        continue;
                    }
                    let prev_ch = (idx > 0).then(|| chars_with_pos[idx - 1].2);
                    let next_ch = chars_with_pos.get(idx + target_len).map(|x| x.2);
                    let prev_ok = if first_c == '\u{0004}' {
                        prev_ch != Some('\u{0004}')
                    } else {
                        prev_ch.is_some_and(|c| {
                            !syms.contains(&c)
                                && (c.is_alphanumeric()
                                    || (c.is_whitespace()
                                        && idx >= 2
                                        && chars_with_pos[..idx]
                                            .iter()
                                            .rev()
                                            .find(|&&(_, _, pc)| !pc.is_whitespace())
                                            .is_some_and(|&(_, _, pc)| {
                                                pc.is_alphanumeric()
                                                    || matches!(
                                                        pc,
                                                        ')' | ']' | '\u{201D}' | '\u{2019}' | '"' | '\'' | '.' | ',' | '?' | '!' | ':' | '\u{00BB}' | '\u{2026}'
                                                    )
                                            }))
                                    || matches!(
                                        c,
                                        ')' | ']' | '\u{201D}' | '\u{2019}' | '"' | '\'' | '.' | ',' | '?' | '!' | ':' | '\u{00BB}' | '\u{2026}'
                                    ))
                        })
                    };
                    let next_ok = !next_ch.is_some_and(|c| syms.contains(&c))
                        && !next_ch.is_some_and(char::is_alphanumeric);
                    if prev_ok && next_ok {
                        let u16_s = chars_with_pos[idx].1;
                        let last_el = chars_with_pos[idx + target_len - 1];
                        let u16_e = last_el.1 + last_el.2.len_utf16();
                        if let Some(r) = index.global_range(lid, u16_s, u16_e) {
                            if call_idx.claimed_calls.insert((r.start, r.end)) {
                                node.calls.push(r);
                                break 'search_pages;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::fences::Fences;
    use crate::model::machine::machine::Move;
    use crate::model::{Evidence, Slots};
    use crate::notes_post::NoteLineCtx;
    use crate::text::text_index::PdfTextIndex;
    use legal_pdf_core::model::{Line, Page};
    use legal_structure_model::{Derivation, NodeKind};

    fn make_line(id: &str, text: &str, page_index: usize) -> Line {
        Line {
            id: id.to_owned(),
            page_index,
            page_number: (page_index + 1) as u32,
            source_index: 0,
            reading_order: 0,
            block_index: 0,
            text: text.to_owned(),
            bbox: [72.0, 100.0, 400.0, 112.0],
            spans: vec![],
            words: vec![],
            detached_references: vec![],
            ocr: None,
            ink: 0.0,
            weight: 0.0,
            cap_height: 0.0,
            exclude_from_body: false,
            region_id: String::new(),
            source_tag: "unknown".to_owned(),
            source: "native".to_owned(),
            size: 10.0,
        }
    }

    fn make_page(id: &str, number: u32, lines: Vec<Line>) -> Page {
        Page {
            id: id.to_owned(),
            index: (number - 1) as usize,
            number,
            width: 612.0,
            height: 792.0,
            lines,
            regions: vec![],
            source: "native".to_owned(),
            text_quality: 1.0,
            printed_label: None,
            printed_label_line_id: None,
        }
    }

    fn make_move(region: u8, note: Option<u32>) -> Move {
        let mut m = Move::plain(region, false);
        m.note = note;
        m
    }

    fn make_note(id: &str, label: &str, page_index: usize, line_id: &str, r: ScalarRange) -> StructureNode {
        let mut node = StructureNode::new(
            id.to_owned(),
            NodeKind::Footnote,
            r.clone(),
            "test",
            Derivation::Heuristic,
            None,
        );
        node.label = Some(label.to_owned());
        node.page_indexes = vec![page_index];
        node.line_ids = vec![line_id.to_owned()];
        node.ranges = vec![r];
        node
    }

    #[test]
    fn phase1_linking_handles_cross_line_split_leading_punct_symbolic_and_page_bound() {
        let mut pages = vec![
            make_page(
                "p1",
                1,
                vec![
                    make_line("p1-b1", "quoted or paraphrased by Canadian courts,1", 0),
                    make_line("p1-b2", "8 is Justice Laskin's statement.", 0),
                    make_line("p1-b3", "International Shoe", 0),
                    make_line("p1-b4", ". 34", 0),
                    make_line("p1-b5", "18 Note body.", 0),
                    make_line("p1-b6", "34 Supra note 31.", 0),
                ],
            ),
            make_page(
                "p2",
                2,
                vec![make_line("p2-b1", "B.I.Z. v. Sams,19 earlier article.", 1)],
            ),
            make_page(
                "p6",
                6,
                vec![
                    make_line("p6-b1", "Sarah N. Kriekle *", 5),
                    make_line("p6-b2", "  * bullet only", 5),
                    make_line("p6-n1", "* Author bio.", 5),
                ],
            ),
            make_page("p10", 10, vec![make_line("p10-n1", "19 Later article.", 9)]),
        ];
        for p_idx in [2usize, 3, 4, 6, 7, 8] {
            pages.push(make_page(&format!("p{}", p_idx + 1), (p_idx + 1) as u32, vec![]));
        }
        pages.sort_by_key(|p| p.index);

        let index = PdfTextIndex::from_pages(&pages, |_, _| false);
        let slots = Slots::of(&pages);
        let order: Vec<_> = pages
            .iter()
            .flat_map(|p| p.lines.iter().map(|l| slots.of_id(&l.id).expect("slot")))
            .collect();
        let fences = Fences { order: order.clone(), ..Fences::default() };
        let moves = vec![
            make_move(1, None),
            make_move(1, None),
            make_move(1, None),
            make_move(0, None),
            make_move(3, Some(18)),
            make_move(3, Some(34)),
            make_move(1, None),
            make_move(1, None),
            make_move(1, None),
            make_move(3, None),
            make_move(3, Some(19)),
        ];
        let mut evidence = Evidence {
            marks: vec![vec![]; order.len()],
            ..Evidence::default()
        };
        let mark_start = pages[1].lines[0].text.find("19").unwrap();
        let mark_u16_s = pages[1].lines[0].text[..mark_start].encode_utf16().count() as u32;
        evidence.marks[6].push((19, mark_u16_s, mark_u16_s + 2));

        let ctx = NoteLineCtx {
            pages: &pages,
            slots: &slots,
            fences: &fences,
            moves: &moves,
            oracle: false,
        };
        let mut notes = vec![
            make_note("n18", "18", 0, "p1-b5", index.global_range("p1-b5", 0, 2).unwrap()),
            make_note("n34", "34", 0, "p1-b6", index.global_range("p1-b6", 0, 2).unwrap()),
            make_note("n_star", "*", 5, "p6-n1", index.global_range("p6-n1", 0, 1).unwrap()),
            make_note("n19_late", "19", 9, "p10-n1", index.global_range("p10-n1", 0, 2).unwrap()),
        ];
        let noted: HashSet<usize> = [4, 5, 9, 10].into_iter().collect();
        let mut call_idx = build_call_search_index(&ctx, &evidence, &index, &notes, &noted);
        link_unmatched_numeric_calls(pages.len(), &index, &mut call_idx, &mut notes);
        link_unmatched_symbolic_calls(pages.len(), &index, &mut call_idx, &mut notes);
        assert_eq!(notes[0].calls.len(), 1, "cross-line split 1+8 should link");
        assert_eq!(notes[1].calls.len(), 1, "leading '. 34' should link");
        assert_eq!(notes[2].calls.len(), 1, "later-page 'Name *' should link");
        assert_eq!(notes[3].calls.len(), 0, "page 10 must not steal page 2 mark '19'");
    }
}
