//! Note-band post-processing: held-group collection, segment splitting, node construction, and merge/prune orchestration.

use crate::model::fences::Fences;
use crate::model::machine::machine::Move;
use crate::model::regions::{LINE_LABEL, NOTE, NOTE_QUOTE, PAGE_LABEL, REGIONS};
use crate::model::{Evidence, Slots, ORIGIN};
pub(crate) use crate::notes_detect::{
    detect_horizontal_next_note, detect_standalone_next_note_line, detect_swallowed_next_note,
    is_footer_boilerplate, recover_symbolic_or_bracket_label,
};
use crate::notes_linking::{
    build_call_search_index, link_unmatched_numeric_calls, link_unmatched_symbolic_calls,
};
use crate::text::text_index::PdfTextIndex;
use crate::write::opening;
use legal_pdf_core::model::{Line, Page};
use legal_structure_model::{utf16_len, Derivation, NodeKind, ScalarRange, ScalarText, StructureNode};
use std::collections::{BTreeMap, HashMap, HashSet};

type NoteSegment = (usize, Option<(u32, usize, usize)>, Vec<(usize, Option<usize>)>);

pub(crate) struct NoteLineCtx<'a> {
    pub(crate) pages: &'a [Page],
    pub(crate) slots: &'a Slots,
    pub(crate) fences: &'a Fences,
    pub(crate) moves: &'a [Move],
    pub(crate) oracle: bool,
}

impl<'a> NoteLineCtx<'a> {
    pub(crate) fn line(&self, k: usize) -> &'a Line {
        self.slots.line(self.pages, self.fences.order[k])
    }

    pub(crate) fn has_answers(m: &Move) -> bool {
        m.answers.as_ref().is_some_and(|a| !a.is_empty())
    }
}


fn collect_held_note_groups(
    ctx: &NoteLineCtx<'_>,
) -> (BTreeMap<usize, Vec<usize>>, HashMap<usize, String>) {
    // Each note's lines, by its first line's place: a line resumes the unit its move names, which opens before it.
    let has_any_answered = ctx
        .moves
        .iter()
        .any(|m| m.opens && m.region == NOTE && NoteLineCtx::has_answers(m));
    let marked_unanswered_count = if has_any_answered {
        2
    } else {
        ctx.moves
            .iter()
            .enumerate()
            .filter(|&(k, m)| {
                let txt = ctx.line(k).text.as_str();
                m.opens
                    && m.region == NOTE
                    && !NoteLineCtx::has_answers(m)
                    && !is_footer_boilerplate(txt)
                    && (m.note.is_some_and(|n| (1..=999).contains(&n))
                        || crate::text::leading_figures(txt)
                            .is_some_and(|(v, _)| (1..=999).contains(&v))
                        || recover_symbolic_or_bracket_label(txt)
                            .is_some_and(|s| s != "\u{00A7}"))
            })
            .count()
    };
    let pure_sym_token = |t: &str| -> Option<String> {
        let tr = t.trim();
        if tr.is_empty() || tr.contains(' ') || tr.chars().count() > 8 {
            return None;
        }
        let first = tr.chars().next()?;
        if matches!(first, '*' | '\u{2217}' | '\u{F02A}')
            && tr.chars().all(|c| matches!(c, '*' | '\u{2217}' | '\u{F02A}'))
        {
            Some("*".repeat(tr.chars().count()))
        } else if matches!(first, '\u{2020}' | '\u{2021}')
            && tr.chars().all(|c| c == first)
        {
            Some(tr.to_owned())
        } else {
            None
        }
    };
    let mut rescued_sym_labels: HashMap<usize, String> = HashMap::new();
    let mut seen_note_nums: HashSet<u32> = HashSet::new();
    let mut held: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (k, chosen) in ctx.moves.iter().enumerate() {
        let txt = ctx.line(k).text.as_str();
        let tr_txt = txt.trim_start();
        let sym_or_bracket = recover_symbolic_or_bracket_label(txt);
        let prev_bare_sym = if sym_or_bracket.is_none()
            && chosen.note.is_none()
            && crate::text::leading_figures(txt).is_none()
        {
            k.checked_sub(1)
                .filter(|&pk| {
                    ctx.line(pk).page_index == ctx.line(k).page_index
                        && (ctx.moves[pk].region == 0
                            || REGIONS[usize::from(ctx.moves[pk].region)] != "note")
                })
                .and_then(|pk| pure_sym_token(ctx.line(pk).text.as_str()))
                .or_else(|| {
                    k.checked_sub(2)
                        .filter(|&pk| {
                            ctx.line(pk).page_index == ctx.line(k).page_index
                                && ctx.line(k - 1).text.trim().is_empty()
                        })
                        .and_then(|pk| pure_sym_token(ctx.line(pk).text.as_str()))
                })
        } else {
            None
        };
        let is_sym_note_marker = sym_or_bracket
            .as_deref()
            .is_some_and(|s| matches!(s.chars().next(), Some('*' | '\u{2020}' | '\u{2021}')))
            || prev_bare_sym.is_some();
        let cur_num_opt = chosen
            .note
            .filter(|&n| (1..=999).contains(&n))
            .or_else(|| {
                crate::text::leading_figures(txt)
                    .map(|(v, _)| v)
                    .filter(|&v| (1..=999).contains(&v))
            });
        let has_explicit_marker = cur_num_opt.is_some()
            || sym_or_bracket.as_deref().is_some_and(|s| {
                !(!NoteLineCtx::has_answers(chosen) && ctx.line(k).page_index == 0 && s == "\u{00A7}")
            })
            || prev_bare_sym.is_some();
        let after_lead_digits = tr_txt.trim_start_matches(|c: char| c.is_ascii_digit());
        let after_ws_low = after_lead_digits.trim_start().to_ascii_lowercase();
        let is_wrapped_cite_cont = !ctx.oracle
            && !NoteLineCtx::has_answers(chosen)
            && !after_lead_digits.is_empty()
            && after_lead_digits.len() < tr_txt.len()
            && !after_lead_digits.starts_with('.')
            && (after_ws_low.starts_with(',')
                || ["at ", "et ", "au ", "aux ", "p.", "pp.", "para"]
                    .iter()
                    .any(|kw| after_ws_low.starts_with(kw))
                || (cur_num_opt.is_some_and(|n| seen_note_nums.contains(&n))
                    && [
                        "scr ", "s.c.r.", "dlr ", "d.l.r.", "or ", "o.r.", "wwr ", "w.w.r.",
                        "fcr ", "f.c.r.", "clr ", "all e.r.", "us ", "u.s.", "f.2d", "f.3d",
                    ]
                    .iter()
                    .any(|rep| after_ws_low.starts_with(rep))));
        let is_dup_list_or_paren = !ctx.oracle
            && !NoteLineCtx::has_answers(chosen)
            && cur_num_opt.is_some_and(|n| seen_note_nums.contains(&n))
            && (tr_txt.starts_with('(')
                || after_lead_digits.starts_with([')', '.']));
        let suppress_page0_unanswered = !ctx.oracle
            && !NoteLineCtx::has_answers(chosen)
            && ctx.line(k).page_index == 0
            && prev_bare_sym.is_none()
            && (is_footer_boilerplate(txt)
                || (chosen.note.is_none()
                    && crate::text::leading_figures(txt).is_none()
                    && sym_or_bracket
                        .as_deref()
                        .is_none_or(|s| !matches!(s.chars().next(), Some('*' | '\u{2020}' | '\u{2021}')))));
        let opens_note = if ctx.oracle {
            chosen.opens && chosen.region == NOTE && chosen.answers.is_some()
        } else {
            chosen.opens
                && matches!(chosen.region, NOTE | NOTE_QUOTE)
                && !suppress_page0_unanswered
                && !is_wrapped_cite_cont
                && !is_dup_list_or_paren
                && (NoteLineCtx::has_answers(chosen)
                    || (is_sym_note_marker && ctx.line(k).page_index <= 2)
                    || (has_explicit_marker && (has_any_answered || marked_unanswered_count >= 2)))
        };
        if opens_note {
            if let Some(sym) = prev_bare_sym {
                rescued_sym_labels.insert(k, sym);
            }
            if let Some(n) = cur_num_opt {
                seen_note_nums.insert(n);
            }
            held.insert(k, vec![k]);
        } else if let Some(lines) = chosen
            .resumes
            .and_then(|first| held.get_mut(&(first as usize)))
        {
            lines.push(k);
        } else if !ctx.oracle
            && !is_footer_boilerplate(txt)
            && !NoteLineCtx::has_answers(chosen)
            && (!has_explicit_marker || is_wrapped_cite_cont)
            && !is_dup_list_or_paren
            && !{
                let low = txt.trim().to_ascii_lowercase();
                low.contains("downloaded from")
                    || low.contains("published online")
                    || low.contains("cambridge.org")
                    || low.contains("heinonline")
                    || low.contains("bepress")
                    || low.contains("digitalcommons")
            }
            && matches!(chosen.region, NOTE | NOTE_QUOTE)
        {
            let cur_p = ctx.line(k).page_index;
            let cur_y0 = ctx.line(k).bbox[1];
            let cur_sz = ctx.line(k).size;
            if let Some((_, prev_lines)) = held.iter_mut().rev().next() {
                if prev_lines.last().is_some_and(|&pk| {
                    let prev_ln = ctx.line(pk);
                    let pp = prev_ln.page_index;
                    let page_ok = pp == cur_p || (pp + 1 == cur_p && cur_p > 0);
                    let geom_ok = matches!(chosen.region, NOTE | NOTE_QUOTE)
                        || (pp == cur_p
                            && cur_y0 >= prev_ln.bbox[1] - 2.0
                            && (prev_ln.size <= 0.0 || cur_sz <= prev_ln.size * 1.12));
                    page_ok && (cur_p > 0 || geom_ok)
                }) {
                    prev_lines.push(k);
                }
            }
        }
    }
    (held, rescued_sym_labels)
}

/// W16-3 Rank 2: Rescue DOC-misclassified TEXT/QUOTE/FURNITURE footnote openers in the footnote band
/// on pages that already have NOTE lines, bottom p.1-2 `*` author-bio notes, sandwiched URL/mid-note
/// lines, and bottom-half bare-number PAGE_LABEL footnote openers.
fn rescue_band_note_openers(
    ctx: &NoteLineCtx<'_>,
    evidence: &Evidence,
    held: &mut BTreeMap<usize, Vec<usize>>,
    rescued_sym_labels: &mut HashMap<usize, String>,
) -> HashMap<usize, u32> {
    let mut rescued_num_labels: HashMap<usize, u32> = HashMap::new();
    if ctx.oracle {
        return rescued_num_labels;
    }
    let mut note_band_by_page: HashMap<usize, (f64, f64, Vec<u32>)> = HashMap::new();
    let mut assigned_note_lines: HashSet<usize> = held.values().flatten().copied().collect();
    for (&first, lines) in held.iter() {
        let p = ctx.line(first).page_index;
        let num_v = ctx.moves[first]
            .note
            .filter(|&n| (1..=999).contains(&n))
            .or_else(|| {
                crate::text::leading_figures(ctx.line(first).text.as_str())
                    .map(|(n, _)| n)
                    .filter(|&n| (1..=999).contains(&n))
            });
        for &lk in lines {
            let ln = ctx.line(lk);
            let lp = ln.page_index;
            note_band_by_page
                .entry(lp)
                .and_modify(|(my0, msz, nums)| {
                    *my0 = my0.min(ln.bbox[1]);
                    *msz = msz.max(ln.size);
                    if lk == first {
                        if let Some(n) = num_v {
                            nums.push(n);
                        }
                    }
                })
                .or_insert_with(|| {
                    (
                        ln.bbox[1],
                        ln.size,
                        if lk == first {
                            num_v.into_iter().collect()
                        } else {
                            Vec::new()
                        },
                    )
                });
        }
        let _ = p;
    }
    let all_existing_note_nums: HashSet<u32> = note_band_by_page
        .values()
        .flat_map(|(_, _, ns)| ns.iter().copied())
        .collect();
    let mut marks_on_page: HashMap<usize, HashSet<u32>> = HashMap::new();
    for k in 0..ctx.moves.len() {
        if assigned_note_lines.contains(&k) {
            continue;
        }
        let slot = ctx.fences.order[k];
        let p = ctx.slots.line(ctx.pages, slot).page_index;
        for &(v, ..) in &evidence.marks[slot.index()] {
            if (1..=999).contains(&v) {
                marks_on_page.entry(p).or_default().insert(v);
            }
        }
    }
    // Fill any unheld same-column lines sandwiched vertically inside a held note group (e.g. mid-note URLs)
    // and absorb col-2 top-of-band continuation lines onto the last col-1 note on 2-column pages.
    let held_keys_snapshot: Vec<usize> = held.keys().copied().collect();
    for &first in &held_keys_snapshot {
        let Some(lines) = held.get(&first) else { continue };
        let mut by_page_box: HashMap<usize, (f64, f64, f64, f64, f64)> = HashMap::new();
        for &lk in lines {
            let ln = ctx.line(lk);
            by_page_box
                .entry(ln.page_index)
                .and_modify(|(y0, y1, x0, x1, msz)| {
                    *y0 = y0.min(ln.bbox[1]);
                    *y1 = y1.max(ln.bbox[3]);
                    *x0 = x0.min(ln.bbox[0]);
                    *x1 = x1.max(ln.bbox[2]);
                    *msz = msz.max(ln.size);
                })
                .or_insert((ln.bbox[1], ln.bbox[3], ln.bbox[0], ln.bbox[2], ln.size));
        }
        let mut add_lines = Vec::new();
        for k in 0..ctx.moves.len() {
            if assigned_note_lines.contains(&k) || matches!(ctx.moves[k].region, PAGE_LABEL | LINE_LABEL | 0) {
                continue;
            }
            let ln = ctx.line(k);
            let Some(&(y0, y1, x0, x1, msz)) = by_page_box.get(&ln.page_index) else {
                continue;
            };
            let txt = ln.text.as_str();
            if is_footer_boilerplate(txt)
                || crate::text::leading_figures(txt).is_some_and(|(n, _)| (1..=999).contains(&n))
                || recover_symbolic_or_bracket_label(txt).is_some()
            {
                continue;
            }
            if ln.bbox[1] >= y0 - 1.5
                && ln.bbox[3] <= y1 + 1.5
                && ln.bbox[0] >= x0 - 18.0
                && ln.bbox[2] <= x1 + 40.0
                && (msz <= 0.0 || ln.size <= msz * 1.08)
            {
                add_lines.push(k);
            }
        }
        if !add_lines.is_empty() {
            for &k in &add_lines {
                assigned_note_lines.insert(k);
            }
            if let Some(v) = held.get_mut(&first) {
                v.extend(add_lines);
            }
        }
    }

    // Absorb top-of-band col-2 continuation lines (above col-2's first numbered note) onto col-1's last note.
    let mut page_cols: HashMap<usize, Vec<(f64, usize, f64, f64)>> = HashMap::new();
    for (&first, lines) in held.iter() {
        let mut by_pg: HashMap<usize, (f64, f64, f64)> = HashMap::new();
        for &lk in lines {
            let ln = ctx.line(lk);
            by_pg
                .entry(ln.page_index)
                .and_modify(|(x0, y0, msz)| {
                    *x0 = x0.min(ln.bbox[0]);
                    *y0 = y0.min(ln.bbox[1]);
                    *msz = msz.max(ln.size);
                })
                .or_insert((ln.bbox[0], ln.bbox[1], ln.size));
        }
        for (p, (x0, y0, msz)) in by_pg {
            page_cols.entry(p).or_default().push((x0, first, y0, msz));
        }
    }
    let mut col2_adds: Vec<(usize, usize)> = Vec::new();
    for (p, entries) in page_cols {
        let min_x = entries.iter().map(|e| e.0).fold(f64::INFINITY, f64::min);
        let max_x = entries.iter().map(|e| e.0).fold(f64::NEG_INFINITY, f64::max);
        if max_x - min_x <= 150.0 {
            continue;
        }
        let mid_x = (min_x + max_x) * 0.5;
        let Some((_, col1_last, _, _)) = entries
            .iter()
            .filter(|e| e.0 < mid_x)
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .copied()
        else {
            continue;
        };
        let col2_first_y0 = entries
            .iter()
            .filter(|e| e.0 >= mid_x)
            .map(|e| e.2)
            .fold(f64::INFINITY, f64::min);
        let col2_msz = entries
            .iter()
            .filter(|e| e.0 >= mid_x)
            .map(|e| e.3)
            .fold(0.0f64, f64::max);
        if !col2_first_y0.is_finite() {
            continue;
        }
        for k in 0..ctx.moves.len() {
            if assigned_note_lines.contains(&k) || matches!(ctx.moves[k].region, PAGE_LABEL | LINE_LABEL | 0) {
                continue;
            }
            let ln = ctx.line(k);
            if ln.page_index != p || ln.bbox[0] < mid_x - 10.0 {
                continue;
            }
            if ln.bbox[1] < col2_first_y0 - 1.5
                && ln.bbox[1] >= col2_first_y0 - ln.size.max(9.0) * 6.0
                && (col2_msz <= 0.0 || ln.size <= col2_msz * 1.08)
            {
                let txt = ln.text.as_str();
                if !is_footer_boilerplate(txt)
                    && crate::text::leading_figures(txt).is_none_or(|(n, _)| !(1..=999).contains(&n))
                    && recover_symbolic_or_bracket_label(txt).is_none()
                {
                    assigned_note_lines.insert(k);
                    col2_adds.push((col1_last, k));
                }
            }
        }
    }
    for (target_first, k) in col2_adds {
        if let Some(v) = held.get_mut(&target_first) {
            v.push(k);
        }
    }

    // Rescue bottom p.1-2 `*`/`†`/`‡` author-bio notes when the page has no numeric notes.
    let mut med_size_by_page: HashMap<usize, f64> = HashMap::new();
    let mut sizes_by_page: HashMap<usize, Vec<f64>> = HashMap::new();
    for k in 0..ctx.moves.len() {
        let ln = ctx.line(k);
        if ln.size > 0.0 && !ln.text.trim().is_empty() {
            sizes_by_page.entry(ln.page_index).or_default().push(ln.size);
        }
    }
    for (p, mut szs) in sizes_by_page {
        szs.sort_by(f64::total_cmp);
        med_size_by_page.insert(p, szs[szs.len() / 2]);
    }
    let bio_kws = [
        "professor", "professeure", "professeur", "candidate", "graduate",
        "faculty of law", "faculté de droit", "school of law", "j.d.", "ll.b.",
        "ll.m.", "b.c.l.", "ph.d.", "avocat", "clerc", "clerk", "partner",
        "email", "@", "author", "auteur",
    ];
    let mut bio_sym_blocks: Vec<(usize, String, Vec<usize>)> = Vec::new();
    let mut active_sym: Option<usize> = None;
    for k in 0..ctx.moves.len() {
        let ln = ctx.line(k);
        let p = ln.page_index;
        let m = &ctx.moves[k];
        if p > 1 || assigned_note_lines.contains(&k) || matches!(m.region, PAGE_LABEL | LINE_LABEL | 0) {
            active_sym = None;
            continue;
        }
        let page_h = ctx.pages.get(p).map_or(792.0, |pg| pg.height.max(200.0));
        let txt = ln.text.as_str();
        let tr = txt.trim();
        if tr.is_empty() || is_footer_boilerplate(tr) || ln.bbox[1] < page_h * 0.55 {
            active_sym = None;
            continue;
        }
        let med_sz = med_size_by_page.get(&p).copied().unwrap_or(11.0);
        if let Some(sym) = recover_symbolic_or_bracket_label(tr).filter(|s| {
            matches!(s.chars().next(), Some('*' | '\u{2020}' | '\u{2021}'))
        }) {
            let low = tr.to_ascii_lowercase();
            let looks_bio = bio_kws.iter().any(|kw| low.contains(kw));
            if looks_bio && (ln.size <= med_sz * 0.96 || ln.size <= 10.5) {
                bio_sym_blocks.push((k, sym, vec![k]));
                assigned_note_lines.insert(k);
                active_sym = Some(bio_sym_blocks.len() - 1);
                continue;
            }
        }
        if let Some(bi) = active_sym {
            let prev_ln = ctx.line(*bio_sym_blocks[bi].2.last().unwrap());
            if prev_ln.page_index == p
                && (ln.bbox[1] - prev_ln.bbox[1]).abs() <= med_sz * 2.2
                && ln.size <= prev_ln.size * 1.08
                && !crate::text::leading_figures(tr).is_some_and(|(n, _)| (1..=999).contains(&n))
            {
                bio_sym_blocks[bi].2.push(k);
                assigned_note_lines.insert(k);
                continue;
            }
            active_sym = None;
        }
    }
    for (k, sym, lines) in bio_sym_blocks {
        rescued_sym_labels.insert(k, sym);
        held.insert(k, lines);
    }

    // Rescue bottom-half bare-number PAGE_LABEL stubs sitting beside same-baseline prose/note lines.
    for k in 0..ctx.moves.len() {
        if assigned_note_lines.contains(&k) || ctx.moves[k].region != PAGE_LABEL {
            continue;
        }
        let ln = ctx.line(k);
        let p = ln.page_index;
        let page_h = ctx.pages.get(p).map_or(792.0, |pg| pg.height.max(200.0));
        if ln.bbox[1] < page_h * 0.45 {
            continue;
        }
        let core = ln.text.trim().trim_end_matches(['.', ')']).trim();
        let Ok(n) = core.parse::<u32>() else { continue };
        if !(1..=999).contains(&n) || all_existing_note_nums.contains(&n) {
            continue;
        }
        let printed_num = ctx.pages[p]
            .printed_label
            .as_deref()
            .and_then(|s| s.trim().parse::<u32>().ok());
        if printed_num == Some(n) {
            continue;
        }
        let has_sibling_on_baseline = (0..ctx.moves.len()).any(|ok| {
            ok != k
                && !matches!(ctx.moves[ok].region, PAGE_LABEL | LINE_LABEL | 0)
                && ctx.line(ok).page_index == p
                && (ctx.line(ok).bbox[1] - ln.bbox[1]).abs() <= 4.0
                && ctx.line(ok).bbox[0] >= ln.bbox[0] - 2.0
                && ln.size <= ctx.line(ok).size * 1.05
        });
        let has_seq_or_call = all_existing_note_nums.contains(&(n.saturating_sub(1)))
            || all_existing_note_nums.contains(&(n + 1))
            || marks_on_page.get(&p).is_some_and(|ms| ms.contains(&n))
            || p.checked_sub(1)
                .and_then(|pp| marks_on_page.get(&pp))
                .is_some_and(|ms| ms.contains(&n));
        if has_sibling_on_baseline && has_seq_or_call {
            assigned_note_lines.insert(k);
            rescued_num_labels.insert(k, n);
            held.insert(k, vec![k]);
        }
    }

    let doc_med_note_size = {
        let mut all_note_sz: Vec<f64> = assigned_note_lines
            .iter()
            .map(|&lk| ctx.line(lk).size)
            .filter(|&s| s > 0.0)
            .collect();
        if all_note_sz.is_empty() {
            0.0
        } else {
            all_note_sz.sort_by(f64::total_cmp);
            all_note_sz[all_note_sz.len() / 2]
        }
    };
    let mut prev_max_before_page: HashMap<usize, u32> = HashMap::new();
    let mut running_seq_max = 0u32;
    for p in 0..ctx.pages.len() {
        prev_max_before_page.insert(p, running_seq_max);
        if let Some((_, _, nums)) = note_band_by_page.get(&p) {
            for &n in nums {
                if n < 500 && (running_seq_max == 0 || n <= running_seq_max + 30) {
                    running_seq_max = running_seq_max.max(n);
                }
            }
        }
    }
    let mut last_unclosed_prev_note: HashMap<usize, usize> = HashMap::new();
    for (&first, lines) in held.iter() {
        if let Some(&last_k) = lines.iter().max() {
            let last_ln = ctx.line(last_k);
            let tr = last_ln.text.trim();
            if !tr.is_empty() && !tr.ends_with(['.', '!', '?']) {
                last_unclosed_prev_note
                    .entry(last_ln.page_index)
                    .and_modify(|cur| *cur = (*cur).max(first))
                    .or_insert(first);
            }
        }
    }

    let mut promote_k: Option<usize> = None;
    let mut promoted_blocks: Vec<(usize, u32, Vec<usize>)> = Vec::new();
    let mut fallback_conts: Vec<(usize, usize)> = Vec::new();
    for k in 0..ctx.moves.len() {
        let m = &ctx.moves[k];
        let ln = ctx.line(k);
        let p = ln.page_index;
        let page_h = ctx.pages.get(p).map_or(792.0, |pg| pg.height.max(200.0));
        let (has_band, min_y0, max_sz, page_nums_slice): (bool, f64, f64, &[u32]) =
            if let Some(&(y0, msz, ref pnums)) = note_band_by_page.get(&p) {
                (true, y0, msz, pnums.as_slice())
            } else if doc_med_note_size > 0.0 {
                (false, page_h * 0.50, doc_med_note_size, &[])
            } else {
                promote_k = None;
                continue;
            };
        let page_body_med = med_size_by_page.get(&p).copied().unwrap_or(11.0);
        let size_ok = if has_band {
            max_sz <= 0.0 || ln.size <= max_sz * 1.08
        } else {
            ln.size > 0.0 && ln.size <= max_sz * 1.08 && ln.size <= page_body_med * 0.94
        };
        let in_band = size_ok && ln.bbox[1] >= min_y0 - 2.0;
        let near_above_band =
            has_band && size_ok && ln.bbox[1] >= (min_y0 - 260.0).max(page_h * 0.35);
        if (!in_band && !near_above_band) || matches!(m.region, PAGE_LABEL | LINE_LABEL | 0) {
            promote_k = None;
            continue;
        }
        let txt = ln.text.as_str();
        if is_footer_boilerplate(txt) {
            promote_k = None;
            continue;
        }
        let can_open_num = if !assigned_note_lines.contains(&k)
            && !matches!(m.region, NOTE | NOTE_QUOTE)
        {
            crate::text::leading_figures(txt)
                .map(|(n, _)| n)
                .filter(|&n| (1..=999).contains(&n) && !all_existing_note_nums.contains(&n))
                .filter(|&v| {
                    let call_ok = in_band
                        && (marks_on_page.get(&p).is_some_and(|ms| ms.contains(&v))
                            || p.checked_sub(1)
                                .and_then(|pp| marks_on_page.get(&pp))
                                .is_some_and(|ms| ms.contains(&v)));
                    if !has_band {
                        let prev_max = prev_max_before_page.get(&p).copied().unwrap_or(0);
                        let seq_prev_ok = (prev_max > 0 && v > prev_max && v <= prev_max + 2)
                            || promoted_blocks.last().is_some_and(|&(pk, pv, _)| {
                                ctx.line(pk).page_index == p && pv < v && v <= pv + 5
                            });
                        return in_band && seq_prev_ok && call_ok;
                    }
                    let seq_up_ok = in_band
                        && (page_nums_slice.iter().any(|&en| en < v && v <= en + 5)
                            || promoted_blocks.last().is_some_and(|&(pk, pv, _)| {
                                ctx.line(pk).page_index == p && pv < v && v <= pv + 5
                            }));
                    let seq_down_ok = near_above_band
                        && (page_nums_slice.iter().any(|&en| v < en && en <= v + 10)
                            || promoted_blocks.last().is_some_and(|&(pk, pv, _)| {
                                ctx.line(pk).page_index == p && pv < v && v <= pv + 5
                            }));
                    seq_up_ok || seq_down_ok || call_ok
                })
        } else {
            None
        };
        if let Some(v) = can_open_num {
            promoted_blocks.push((k, v, vec![k]));
            assigned_note_lines.insert(k);
            promote_k = Some(promoted_blocks.len() - 1);
        } else if assigned_note_lines.contains(&k) || held.contains_key(&k) {
            promote_k = None;
        } else if let Some(bi) = promote_k {
            if !matches!(m.region, NOTE | NOTE_QUOTE) && (in_band || near_above_band) {
                promoted_blocks[bi].2.push(k);
                assigned_note_lines.insert(k);
            } else {
                promote_k = None;
            }
        } else if !matches!(m.region, NOTE | NOTE_QUOTE)
            && ((!has_band && in_band)
                || (has_band
                    && near_above_band
                    && ln.bbox[1] < min_y0
                    && ln.bbox[1] >= page_h * 0.45
                    && ln.size <= page_body_med * 0.94
                    && recover_symbolic_or_bracket_label(txt).is_none()
                    && (txt.trim_start().chars().next().is_some_and(char::is_lowercase)
                        || fallback_conts
                            .last()
                            .is_some_and(|&(_, lk)| ctx.line(lk).page_index == p))))
        {
            if let Some(prev_first) = p.checked_sub(1).and_then(|pp| last_unclosed_prev_note.get(&pp).copied()) {
                fallback_conts.push((prev_first, k));
                assigned_note_lines.insert(k);
            }
        }
    }
    for (prev_first, k) in fallback_conts {
        if let Some(v) = held.get_mut(&prev_first) {
            v.push(k);
        }
    }
    for (k, v, lines) in promoted_blocks {
        rescued_num_labels.insert(k, v);
        held.insert(k, lines);
    }
    // Split off held[prev_first] tails when a stranded bare-digit sequential opener sits immediately before k + 1.
    let mut split_additions: Vec<(usize, u32, usize, usize)> = Vec::new();
    let line_owner: HashMap<usize, (usize, usize)> = held
        .iter()
        .flat_map(|(&first, lines)| {
            lines
                .iter()
                .enumerate()
                .map(move |(pos, &lk)| (lk, (first, pos)))
        })
        .collect();
    for k in 0..ctx.moves.len().saturating_sub(1) {
        if assigned_note_lines.contains(&k) || matches!(ctx.moves[k].region, PAGE_LABEL | LINE_LABEL | 0) {
            continue;
        }
        let ln = ctx.line(k);
        let p = ln.page_index;
        let page_h = ctx.pages.get(p).map_or(792.0, |pg| pg.height.max(200.0));
        if ln.bbox[1] < page_h * 0.45 {
            continue;
        }
        let core = ln.text.trim().trim_end_matches(['.', ')']).trim();
        let Ok(v) = core.parse::<u32>() else { continue };
        if !(1..=999).contains(&v) || all_existing_note_nums.contains(&v) || rescued_num_labels.values().any(|&rv| rv == v) {
            continue;
        }
        let printed_num = ctx.pages[p]
            .printed_label
            .as_deref()
            .and_then(|s| s.trim().parse::<u32>().ok());
        if printed_num == Some(v) {
            continue;
        }
        let next_ln = ctx.line(k + 1);
        if next_ln.page_index != p {
            continue;
        }
        if let Some(&(owner_first, pos)) = line_owner.get(&(k + 1)) {
            if pos == 0 {
                continue;
            }
            let owner_num = ctx.moves[owner_first]
                .note
                .filter(|&n| n > 0)
                .or_else(|| rescued_num_labels.get(&owner_first).copied())
                .or_else(|| {
                    crate::text::leading_figures(ctx.line(owner_first).text.as_str())
                        .map(|(n, _)| n)
                        .filter(|&n| (1..=999).contains(&n))
                });
            if owner_num.is_some_and(|on| v > on && v <= on + 2) {
                split_additions.push((k, v, owner_first, pos));
            }
        }
    }
    let mut truncated_owners: HashMap<usize, usize> = HashMap::new();
    for &(_, _, owner_first, pos) in &split_additions {
        truncated_owners
            .entry(owner_first)
            .and_modify(|p0| *p0 = (*p0).min(pos))
            .or_insert(pos);
    }
    for (idx, &(k, v, owner_first, pos)) in split_additions.iter().enumerate() {
        let end_pos = split_additions
            .iter()
            .enumerate()
            .filter(|&(oi, &(_, _, of, op))| oi != idx && of == owner_first && op > pos)
            .map(|(_, &(_, _, _, op))| op)
            .min();
        let mut new_lines = vec![k];
        if let Some(ol) = held.get(&owner_first) {
            let stop = end_pos.unwrap_or(ol.len()).min(ol.len());
            if pos < stop {
                new_lines.extend_from_slice(&ol[pos..stop]);
            }
        }
        assigned_note_lines.insert(k);
        rescued_num_labels.insert(k, v);
        held.insert(k, new_lines);
    }
    for (owner_first, min_pos) in truncated_owners {
        if let Some(ol) = held.get_mut(&owner_first) {
            ol.truncate(min_pos);
        }
    }
    rescued_num_labels
}

fn split_held_groups_into_segments(
    ctx: &NoteLineCtx<'_>,
    held: BTreeMap<usize, Vec<usize>>,
    rescued_sym_labels: &HashMap<usize, String>,
    rescued_num_labels: &HashMap<usize, u32>,
) -> Vec<NoteSegment> {
    let mut opened_pages: HashMap<u32, Vec<usize>> = HashMap::new();
    for &first in held.keys() {
        if let Some(n) = ctx.moves[first]
            .note
            .filter(|&n| n > 0)
            .or_else(|| rescued_num_labels.get(&first).copied())
        {
            opened_pages.entry(n).or_default().push(ctx.line(first).page_index);
        }
    }
    let opened_near = |pages_map: &HashMap<u32, Vec<usize>>, cur_page: usize| -> HashSet<u32> {
        pages_map
            .iter()
            .filter(|(_, ps)| ps.iter().any(|&op| op.abs_diff(cur_page) <= 4))
            .map(|(&n, _)| n)
            .collect()
    };
    // Pre-merge held groups with no explicit numeric/symbolic label onto previous group before horizontal/swallowed split.
    let mut merged_held: Vec<(usize, Vec<usize>)> = Vec::with_capacity(held.len());
    for (first, lines) in held {
        let explicit_num = ctx.moves[first]
            .note
            .filter(|&n| n > 0)
            .or_else(|| rescued_num_labels.get(&first).copied())
            .or_else(|| {
                crate::text::leading_figures(ctx.line(first).text.as_str())
                    .map(|(n, _)| n)
                    .filter(|&n| (1..=999).contains(&n))
            });
        let first_txt = ctx.line(first).text.as_str();
        let has_sym = rescued_sym_labels.contains_key(&first)
            || recover_symbolic_or_bracket_label(first_txt).is_some();
        if !ctx.oracle && explicit_num.is_none() && !has_sym && !is_footer_boilerplate(first_txt) {
            if let Some((_, prev_lines)) = merged_held.last_mut() {
                let p_cur = ctx.line(first).page_index;
                if prev_lines.last().is_some_and(|&pk| {
                    let pp = ctx.line(pk).page_index;
                    pp == p_cur || pp + 1 == p_cur
                }) {
                    prev_lines.extend(lines);
                    continue;
                }
            }
        }
        merged_held.push((first, lines));
    }
    let mut segments: Vec<NoteSegment> = Vec::with_capacity(merged_held.len());
    let mut last_seen_num = 0u32;
    for (first, lines) in merged_held {
        if ctx.oracle {
            segments.push((first, None, lines.into_iter().map(|k| (k, None)).collect()));
            continue;
        }
        let explicit_num = ctx.moves[first]
            .note
            .filter(|&n| n > 0)
            .or_else(|| rescued_num_labels.get(&first).copied())
            .or_else(|| {
                crate::text::leading_figures(ctx.line(first).text.as_str())
                    .map(|(n, _)| n)
                    .filter(|&n| (1..=999).contains(&n))
            });
        if let Some(n) = explicit_num {
            last_seen_num = n;
        }
        let mut curr_num = explicit_num.unwrap_or(last_seen_num);
        let mut curr_first = first;
        let mut curr_override: Option<(u32, usize, usize)> = None;
        let mut curr_lines: Vec<(usize, Option<usize>)> = Vec::new();
        let mut prev_ended = false;
        let mut cur_local_page = ctx.line(first).page_index;
        let mut opened_nums = opened_near(&opened_pages, cur_local_page);
        for idx in 0..lines.len() {
            let k = lines[idx];
            let line_page = ctx.line(k).page_index;
            if line_page != cur_local_page {
                cur_local_page = line_page;
                opened_nums = opened_near(&opened_pages, cur_local_page);
            }
            let raw = ctx.line(k).text.as_str();
            let trimmed = raw.trim();
            let mut search_from_byte = 0usize;
            let next_non_empty = lines[idx + 1..]
                .iter()
                .map(|&nk| ctx.line(nk).text.as_str().trim())
                .find(|t| !t.is_empty());
            if idx >= 1 && !trimmed.is_empty() {
                if let Some((next_num, ls, le)) =
                    detect_swallowed_next_note(raw, prev_ended, curr_num, &opened_nums).or_else(
                        || {
                            detect_standalone_next_note_line(
                                raw,
                                curr_num,
                                &opened_nums,
                                next_non_empty,
                            )
                        },
                    )
                {
                    segments.push((curr_first, curr_override, curr_lines));
                    opened_nums.insert(next_num);
                    opened_pages.entry(next_num).or_default().push(line_page);
                    curr_num = next_num;
                    last_seen_num = next_num;
                    curr_first = k;
                    curr_override = Some((next_num, ls, le));
                    curr_lines = Vec::new();
                    search_from_byte = raw
                        .char_indices()
                        .scan(0usize, |acc, (b, ch)| {
                            let cur = *acc;
                            *acc += ch.len_utf16();
                            Some((cur, b))
                        })
                        .find(|&(u16, _)| u16 >= le)
                        .map_or(raw.len(), |(_, b)| b);
                }
            }
            curr_lines.push((k, None));
            while let Some((next_num, split_u16, ls, le, next_byte)) =
                detect_horizontal_next_note(raw, search_from_byte, curr_num, &opened_nums, next_non_empty)
            {
                if let Some(last) = curr_lines.last_mut() {
                    last.1 = Some(split_u16);
                }
                segments.push((curr_first, curr_override, curr_lines));
                opened_nums.insert(next_num);
                opened_pages.entry(next_num).or_default().push(line_page);
                curr_num = next_num;
                last_seen_num = next_num;
                curr_first = k;
                curr_override = Some((next_num, ls, le));
                curr_lines = vec![(k, None)];
                search_from_byte = next_byte;
            }
            if !trimmed.is_empty() {
                prev_ended =
                    trimmed.ends_with(['.', '!', '?', '"', '\u{201D}', '\u{00BB}', ']', ')', '>']);
            }
        }
        segments.push((curr_first, curr_override, curr_lines));
    }
    segments
}

fn build_footnote_nodes(
    ctx: &NoteLineCtx<'_>,
    evidence: &Evidence,
    index: &PdfTextIndex,
    segments: Vec<NoteSegment>,
    rescued_sym_labels: &HashMap<usize, String>,
    rescued_num_labels: &HashMap<usize, u32>,
) -> (Vec<StructureNode>, HashSet<usize>) {
    let noted_lines: HashSet<usize> = segments
        .iter()
        .flat_map(|(_, _, lines)| lines.iter().map(|&(k, _)| k))
        .collect();
    let mut notes = Vec::with_capacity(segments.len());
    for (first, override_label, lines) in segments {
        let chosen = &ctx.moves[first];
        // The label, on its line: the first marker the reading names, wherever in the note it stands; else, on the
        // note's first line, the number the move counts on where the label reader found it, else the figures the line
        // opens on; a note symbol's its opening token.
        let label: Option<(usize, usize, usize)> = match override_label {
            Some((_, start, end)) => Some((first, start, end)),
            None => match &chosen.markers {
                Some(named) => named
                    .first()
                    .map(|&(place, start, end)| (place as usize, start as usize, end as usize)),
                None => {
                    let text = ctx.line(first).text.as_str();
                    let sym_prefix = || {
                        let lead = text.len() - text.trim_start().len();
                        let sym_b: usize = text[lead..]
                            .chars()
                            .take_while(|c| {
                                matches!(
                                    c,
                                    '*' | '\u{2217}' | '\u{F02A}' | '\u{2020}' | '\u{2021}' | '\u{00A7}' | '\u{0004}'
                                )
                            })
                            .map(char::len_utf8)
                            .sum();
                        if sym_b > 0 {
                            let s = utf16_len(&text[..lead]);
                            let e = s + utf16_len(&text[lead..lead + sym_b]);
                            Some((first, s, e))
                        } else {
                            None
                        }
                    };
                    if let Some(value) = chosen
                        .note
                        .or_else(|| rescued_num_labels.get(&first).copied())
                    {
                        if value == 0 {
                            sym_prefix().or_else(|| opening(text, false).map(|(s, e)| (first, s, e)))
                        } else {
                            let found = evidence.label[ctx.fences.order[first].index()]
                                .filter(|label| label.value == value);
                            found
                                .and_then(|label| {
                                    opening(text, false)
                                        .map(|(start, _)| (start, start + usize::from(label.end).max(1)))
                                })
                                .or_else(|| {
                                    crate::text::leading_figures(text)
                                        .filter(|&(figures, _)| figures == value)
                                        .map(|(_, range)| range)
                                })
                                .map(|(start, end)| (first, start, end))
                        }
                    } else if rescued_sym_labels.contains_key(&first)
                        || recover_symbolic_or_bracket_label(text).is_some()
                    {
                        sym_prefix()
                    } else {
                        None
                    }
                }
            },
        };
        let label_range = label
            .and_then(|(place, start, end)| index.global_range(&ctx.line(place).id, start, end))
            .filter(|range| range.start < range.end);
        // The body opens past the label and what sets it off on the label's line (".", ")", a space); past a label the
        // reading names, past its space alone (what the reading left out of the label is the note's text).
        let named = override_label.is_none() && chosen.markers.is_some();
        let body_start = label.zip(label_range).map(|((place, _, end), placed)| {
            let text = ctx.line(place).text.as_str();
            let past = text
                .char_indices()
                .scan(0usize, |units, (byte, c)| {
                    let at = *units;
                    *units += c.len_utf16();
                    Some((at, byte))
                })
                .find(|&(units, _)| units >= end)
                .map_or(text.len(), |(_, byte)| byte);
            let tail = &text[past..];
            let set_off = |c: char| c.is_whitespace() || (!named && ".)],:;-".contains(c));
            placed.end + utf16_len(&tail[..tail.len() - tail.trim_start_matches(set_off).len()])
        });
        let mut ranges: Vec<ScalarRange> = lines
            .iter()
            .filter_map(|&(k, end_cap)| {
                let lid = &ctx.line(k).id;
                let whole = index.line(lid)?.range;
                let capped_end = end_cap
                    .and_then(|cap| index.global_range(lid, 0, cap).map(|r| r.end.min(whole.end)))
                    .unwrap_or(whole.end);
                let start = body_start
                    .filter(|_| label.is_some_and(|(place, ..)| place == k))
                    .map_or(whole.start, |start| start.clamp(whole.start, capped_end));
                (start < capped_end).then_some(ScalarRange {
                    start,
                    end: capped_end,
                })
            })
            .collect();
        ranges.sort_by_key(|range| range.start);
        // (A note of a label alone is its label; one with no indexed text is none.)
        let Some(range) = ranges
            .first()
            .zip(ranges.last())
            .map(|(first, last)| ScalarRange {
                start: first.start,
                end: last.end,
            })
            .or(label_range)
        else {
            continue;
        };
        let mut node = StructureNode::new(
            format!("note-{:06}", notes.len() + 1),
            NodeKind::Footnote,
            range,
            ORIGIN,
            Derivation::Heuristic,
            None,
        );
        node.ranges = ranges;
        node.line_ids = lines.iter().map(|&(k, _)| ctx.line(k).id.clone()).collect();
        node.page_indexes = index.page_indexes_for_line_ids(&node.line_ids);
        node.marker_range = label_range;
        node.label = match override_label {
            Some((next_num, ..)) => Some(next_num.to_string()),
            None => chosen
                .note
                .filter(|&value| value > 0)
                .or_else(|| rescued_num_labels.get(&first).copied())
                .map(|value| value.to_string())
                .or_else(|| rescued_sym_labels.get(&first).cloned())
                .or_else(|| {
                    (!ctx.oracle)
                        .then(|| {
                            lines
                                .iter()
                                .map(|&(k, _)| ctx.line(k).text.as_str())
                                .find(|t| !t.trim().is_empty())
                                .and_then(recover_symbolic_or_bracket_label)
                        })
                        .flatten()
                }),
        };
        let is_sym_lbl = !ctx.oracle
            && node.label.as_deref().is_some_and(|l| {
                !l.is_empty()
                    && l.chars().all(|c| {
                        matches!(
                            c,
                            '*' | '\u{2217}' | '\u{2020}' | '\u{2021}' | '\u{00A7}' | '\u{0004}'
                        )
                    })
            });
        let answers_iter = match override_label {
            Some((next_num, ..)) if chosen.note == Some(next_num) => Some(&chosen.answers),
            Some(_) => None,
            None => Some(&chosen.answers),
        };
        let raw_calls: Vec<ScalarRange> = answers_iter
            .into_iter()
            .flatten()
            .flatten()
            .filter(|&&(place, start, end)| {
                if !is_sym_lbl {
                    return true;
                }
                let lbl = node.label.as_deref().unwrap_or("");
                let ltxt = ctx.line(place as usize).text.as_str();
                let st = ScalarText::new(ltxt);
                let Some(slice) = st.slice_utf16(start as usize..end as usize) else {
                    return false;
                };
                let norm_c = |c: char| if c == '\u{2217}' { '*' } else { c };
                let norm_slice: String = slice.trim().chars().map(norm_c).collect();
                let norm_lbl: String = lbl.chars().map(norm_c).collect();
                if norm_slice != norm_lbl {
                    return false;
                }
                let first_sym = norm_lbl.chars().next();
                let before_char = (start > 0)
                    .then(|| {
                        st.slice_utf16(0..start as usize)
                            .and_then(|s| s.chars().next_back())
                    })
                    .flatten();
                let after_char = st
                    .slice_utf16(end as usize..ltxt.encode_utf16().count())
                    .and_then(|s| s.chars().next());
                first_sym.is_none_or(|sym| {
                    before_char.map(norm_c) != Some(sym) && after_char.map(norm_c) != Some(sym)
                })
            })
            .filter_map(|&(place, start, end)| {
                index.global_range(&ctx.line(place as usize).id, start as usize, end as usize)
            })
            .collect();
        node.calls = if is_sym_lbl {
            raw_calls.into_iter().take(1).collect()
        } else {
            raw_calls
        };
        notes.push(node);
    }
    (notes, noted_lines)
}

fn merge_note_into(prev: &mut StructureNode, cur: StructureNode, include_marker_range: bool) {
    let prev_was_stub = prev.ranges.is_empty();
    if include_marker_range {
        if let Some(mr) = cur.marker_range {
            prev.ranges.push(mr);
        }
    }
    prev.ranges.extend(cur.ranges);
    prev.ranges.sort_by_key(|r| r.start);
    if include_marker_range {
        if let Some((first, last)) = prev.ranges.first().zip(prev.ranges.last()) {
            prev.range = ScalarRange {
                start: first.start,
                end: last.end,
            };
        }
    } else if prev_was_stub {
        if let Some((first, last)) = prev.ranges.first().zip(prev.ranges.last()) {
            prev.range = ScalarRange {
                start: first.start,
                end: last.end,
            };
        } else {
            prev.range = cur.range;
        }
    } else {
        prev.range.start = prev.range.start.min(cur.range.start);
        prev.range.end = prev.range.end.max(cur.range.end);
    }
    prev.line_ids.extend(cur.line_ids);
    for p in cur.page_indexes {
        if !prev.page_indexes.contains(&p) {
            prev.page_indexes.push(p);
        }
    }
}

/// Reclaim misattached body lines immediately below standalone bare-number footnote openers (e.g. superscript
/// label line whose body lines remained resumed onto the preceding note).
fn reclaim_stub_body_lines(
    ctx: &NoteLineCtx<'_>,
    held: &mut BTreeMap<usize, Vec<usize>>,
    rescued_num_labels: &HashMap<usize, u32>,
) {
    if ctx.oracle {
        return;
    }
    let bare_stub_num = |first: usize| -> Option<u32> {
        let tr = ctx.line(first).text.trim();
        let core = tr
            .strip_suffix('.')
            .or_else(|| tr.strip_suffix(')'))
            .unwrap_or(tr)
            .trim_end();
        if !(1..=3).contains(&core.len()) || !core.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let parsed = core.parse::<u32>().ok().filter(|&n| (1..=999).contains(&n))?;
        let label_num = ctx.moves[first]
            .note
            .filter(|&n| (1..=999).contains(&n))
            .or_else(|| rescued_num_labels.get(&first).copied())
            .or_else(|| {
                crate::text::leading_figures(ctx.line(first).text.as_str())
                    .map(|(n, _)| n)
                    .filter(|&n| (1..=999).contains(&n))
            });
        (label_num == Some(parsed)).then_some(parsed)
    };

    let mut stub_keys: Vec<(usize, usize, f64)> = held
        .iter()
        .filter(|(_, lines)| lines.len() == 1)
        .filter_map(|(&first, _)| {
            bare_stub_num(first)?;
            let ln = ctx.line(first);
            Some((first, ln.page_index, ln.bbox[1]))
        })
        .collect();
    stub_keys.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)));

    let all_openers: Vec<(usize, usize, [f64; 4])> = held
        .keys()
        .map(|&k| {
            let ln = ctx.line(k);
            (k, ln.page_index, ln.bbox)
        })
        .collect();

    for (stub_first, p, stub_y0) in stub_keys {
        if held.get(&stub_first).is_none_or(|l| l.len() != 1) {
            continue;
        }
        let stub_bbox = ctx.line(stub_first).bbox;
        let has_multi_col = all_openers.iter().any(|&(ok, op, ob)| {
            ok != stub_first && op == p && (ob[0] - stub_bbox[0]).abs() > 160.0
        });
        let next_y0 = all_openers
            .iter()
            .filter(|&&(ok, op, ob)| {
                let col_ok = if has_multi_col {
                    (ob[0] - stub_bbox[0]).abs() <= 80.0
                } else {
                    !(ob[2] < stub_bbox[0] - 20.0 || ob[0] > stub_bbox[2] + 400.0)
                };
                ok != stub_first
                    && op == p
                    && ob[1] > stub_y0 + 3.0
                    && col_ok
            })
            .map(|&(_, _, ob)| ob[1])
            .fold(f64::INFINITY, f64::min);

        let mut stolen: Vec<usize> = Vec::new();
        for (&other_first, other_lines) in held.iter_mut() {
            if other_first == stub_first {
                continue;
            }
            let mut keep = Vec::with_capacity(other_lines.len());
            for &k in other_lines.iter() {
                let ln = ctx.line(k);
                let horiz_ok = if has_multi_col {
                    ln.bbox[0] >= stub_bbox[0] - 12.0 && ln.bbox[0] <= stub_bbox[2] + 80.0
                } else {
                    ln.bbox[0] >= stub_bbox[0] - 25.0
                };
                if k != other_first
                    && ln.page_index == p
                    && ln.bbox[1] >= stub_y0 - 4.0
                    && ln.bbox[1] < next_y0 - 2.0
                    && horiz_ok
                {
                    stolen.push(k);
                } else {
                    keep.push(k);
                }
            }
            if keep.len() != other_lines.len() {
                *other_lines = keep;
            }
        }
        if stolen.is_empty() {
            let held_set: HashSet<usize> = held.values().flatten().copied().collect();
            let mut unheld_cands: Vec<(usize, f64)> = (0..ctx.moves.len())
                .filter(|&k| {
                    if k == stub_first
                        || held_set.contains(&k)
                        || matches!(ctx.moves[k].region, PAGE_LABEL | LINE_LABEL | 0)
                    {
                        return false;
                    }
                    let ln = ctx.line(k);
                    let txt = ln.text.as_str();
                    let horiz_ok = if has_multi_col {
                        ln.bbox[0] >= stub_bbox[0] - 12.0 && ln.bbox[0] <= stub_bbox[2] + 180.0
                    } else {
                        ln.bbox[0] >= stub_bbox[0] - 2.0
                    };
                    ln.page_index == p
                        && ln.bbox[1] >= stub_y0 - 4.0
                        && ln.bbox[1] < next_y0 - 2.0
                        && horiz_ok
                        && !is_footer_boilerplate(txt)
                })
                .map(|k| (k, ctx.line(k).bbox[1]))
                .collect();
            unheld_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut base_y: Option<f64> = None;
            let mut prev_y: Option<f64> = None;
            for (k, ky) in unheld_cands {
                let ln = ctx.line(k);
                let txt = ln.text.as_str();
                if base_y.is_none() {
                    if (ky - stub_y0).abs() <= 4.0 {
                        base_y = Some(ky);
                        prev_y = Some(ky);
                        stolen.push(k);
                    }
                } else if let Some(py) = prev_y {
                    let has_opener = crate::text::leading_figures(txt)
                        .is_some_and(|(n, _)| (1..=999).contains(&n))
                        || recover_symbolic_or_bracket_label(txt).is_some();
                    if has_opener || ky - py > ln.size.max(8.0) * 2.2 {
                        break;
                    }
                    prev_y = Some(ky);
                    stolen.push(k);
                }
            }
        }
        if !stolen.is_empty() {
            stolen.sort_by(|&a, &b| ctx.line(a).bbox[1].total_cmp(&ctx.line(b).bbox[1]));
            if let Some(lines) = held.get_mut(&stub_first) {
                lines.extend(stolen);
            }
        }
    }
}

/// Sort out-of-order main-sequence numeric notes within contiguous same-page runs
/// (leaving low-number duplicate restarts such as table notes untouched).
fn sort_same_page_numeric_notes(notes: &mut [StructureNode]) {
    let parse_num = |n: &StructureNode| -> Option<u32> {
        n.label
            .as_deref()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| (1..=999).contains(&v))
    };
    let mut seen_earlier: HashSet<u32> = HashSet::new();
    let mut max_earlier_num: u32 = 0;
    let mut i = 0usize;
    while i < notes.len() {
        let Some(p0) = notes[i].page_indexes.first().copied() else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < notes.len() && notes[j].page_indexes.first().copied() == Some(p0) {
            j += 1;
        }
        let mut idxs: Vec<usize> = Vec::new();
        let mut nums: Vec<u32> = Vec::new();
        for (offset, node) in notes[i..j].iter().enumerate() {
            if let Some(n) = parse_num(node) {
                let is_low_dup_restart =
                    max_earlier_num >= 10 && n + 10 <= max_earlier_num && seen_earlier.contains(&n);
                if !is_low_dup_restart {
                    idxs.push(i + offset);
                    nums.push(n);
                }
            }
        }
        if nums.windows(2).any(|w| w[0] > w[1]) {
            let mut extracted: Vec<(u32, usize, StructureNode)> = idxs
                .iter()
                .zip(nums.iter())
                .enumerate()
                .map(|(ord, (&slot, &n))| {
                    let placeholder = StructureNode::new(
                        String::new(),
                        NodeKind::Footnote,
                        ScalarRange { start: 0, end: 0 },
                        ORIGIN,
                        Derivation::Heuristic,
                        None,
                    );
                    (n, ord, std::mem::replace(&mut notes[slot], placeholder))
                })
                .collect();
            extracted.sort_by_key(|&(n, ord, _)| (n, ord));
            for (&slot, (_, _, node)) in idxs.iter().zip(extracted) {
                notes[slot] = node;
            }
        }
        for node in &notes[i..j] {
            if let Some(n) = parse_num(node) {
                seen_earlier.insert(n);
                if max_earlier_num == 0 || n <= max_earlier_num + 50 {
                    max_earlier_num = max_earlier_num.max(n);
                }
            }
        }
        i = j;
    }
}

/// Merge unlinked `label == None` continuation fragments (and same-page stub bodies) onto preceding Footnote,
/// then prune unlinked bare stubs, statutory items, and re-merge outlier citation continuations.
fn merge_and_prune_notes(
    ctx: &NoteLineCtx<'_>,
    notes: Vec<StructureNode>,
) -> Vec<StructureNode> {
    let text_by_lid: HashMap<&str, &str> = (0..ctx.fences.order.len())
        .map(|k| {
            let l = ctx.line(k);
            (l.id.as_str(), l.text.as_str())
        })
        .collect();
    let mut merged_notes: Vec<StructureNode> = Vec::with_capacity(notes.len());
    for cur in notes {
        let first_text = cur
            .line_ids
            .iter()
            .filter_map(|id| text_by_lid.get(id.as_str()).copied())
            .map(str::trim)
            .find(|s| !s.is_empty());
        let merge_kind = cur.kind == NodeKind::Footnote
            && cur.label.is_none()
            && cur.calls.is_empty()
            && first_text.is_some_and(|t| !is_footer_boilerplate(t))
            && merged_notes.last().is_some_and(|prev| {
                if prev.kind != NodeKind::Footnote {
                    return false;
                }
                let (Some(&p_prev), Some(&p_cur)) =
                    (prev.page_indexes.last(), cur.page_indexes.first())
                else {
                    return false;
                };
                if prev.label.is_some() && prev.ranges.is_empty() {
                    p_cur == p_prev
                } else {
                    p_cur == p_prev || p_cur == p_prev + 1
                }
            });
        if merge_kind {
            if let Some(prev) = merged_notes.last_mut() {
                merge_note_into(prev, cur, false);
                continue;
            }
        }
        merged_notes.push(cur);
    }

    let parse_note_num = |n: &StructureNode| -> Option<u32> {
        n.label
            .as_deref()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| (1..=999).contains(&v))
    };
    let mut suffix_max = vec![0u32; merged_notes.len()];
    let mut running_max = 0u32;
    for idx in (0..merged_notes.len()).rev() {
        suffix_max[idx] = running_max;
        if let Some(v) = parse_note_num(&merged_notes[idx]) {
            if v < 500 {
                running_max = running_max.max(v);
            }
        }
    }

    let linked_nums: HashSet<u32> = merged_notes
        .iter()
        .filter(|n| !n.calls.is_empty())
        .filter_map(parse_note_num)
        .collect();
    let mut items: Vec<Option<StructureNode>> = merged_notes.into_iter().map(Some).collect();
    let mut cleaned_notes: Vec<StructureNode> = Vec::with_capacity(items.len());
    let mut seen_nums: HashSet<u32> = HashSet::new();
    let mut max_seq_num = 0u32;
    let mut idx = 0usize;
    while idx < items.len() {
        if max_seq_num >= 15 {
            if let Some(n) = items[idx].as_ref().and_then(parse_note_num) {
                let first_unlinked = items[idx]
                    .as_ref()
                    .is_some_and(|node| node.calls.is_empty());
                if first_unlinked
                    && n <= 15
                    && seen_nums.contains(&n)
                    && n + 10 <= max_seq_num
                    && suffix_max[idx] >= max_seq_num
                {
                    let mut j = idx + 1;
                    while j < items.len() && j - idx < 15 {
                        let ok = items[j].as_ref().is_some_and(|node| {
                            node.calls.is_empty()
                                && parse_note_num(node).is_some_and(|m| {
                                    m <= 15 && seen_nums.contains(&m) && m + 10 <= max_seq_num
                                })
                        });
                        if !ok {
                            break;
                        }
                        j += 1;
                    }
                    if j - idx <= 15 && suffix_max[j - 1] >= max_seq_num {
                        idx = j;
                        continue;
                    }
                }
            }
        }
        let cur = items[idx].take().expect("unvisited note item");
        idx += 1;
        if !cur.calls.is_empty() {
            if let Some(n) = cur.label.as_deref().and_then(|s| s.parse::<u32>().ok()) {
                seen_nums.insert(n);
                if (1..500).contains(&n) && (max_seq_num == 0 || n <= max_seq_num + 50) {
                    max_seq_num = max_seq_num.max(n);
                }
            }
            cleaned_notes.push(cur);
            continue;
        }
        if cur.ranges.is_empty() || cur.label.is_none() {
            continue;
        }
        let shares_prev_last_line = cleaned_notes
            .last()
            .and_then(|p| p.line_ids.last())
            .is_some_and(|plid| cur.line_ids.first() == Some(plid));
        let skip_shared_marker_line = cur.line_ids.len() >= 2
            && (shares_prev_last_line
                || cur
                    .marker_range
                    .is_some_and(|mr| cur.ranges.first() == Some(&mr)));
        let first_text = cur
            .line_ids
            .iter()
            .skip(usize::from(skip_shared_marker_line))
            .filter_map(|id| text_by_lid.get(id.as_str()).copied())
            .map(str::trim)
            .find(|s| !s.is_empty());
        if let Some(ft) = first_text {
            if cur.label.as_deref() == Some("\u{00A7}") || ft.starts_with('\u{00A7}') {
                continue;
            }
            if ft.starts_with('(') || ft.starts_with('[') {
                let close = if ft.starts_with('(') { ')' } else { ']' };
                if let Some((inner, after)) = ft[1..].split_once(close) {
                    if !inner.is_empty()
                        && inner.len() <= 3
                        && inner.bytes().all(|b| b.is_ascii_digit())
                    {
                        let n = inner.parse::<u32>().unwrap_or(0);
                        let is_dup_or_oos = seen_nums.contains(&n)
                            || (max_seq_num == 0 && n >= 2)
                            || (max_seq_num > 0 && (n + 2 <= max_seq_num || n > max_seq_num + 5));
                        if after.trim_start().chars().next().is_some_and(|c| c.is_lowercase())
                            || is_dup_or_oos
                        {
                            continue;
                        }
                    }
                }
            }
            if let Some(n) = cur.label.as_deref().and_then(|s| s.parse::<u32>().ok()) {
                let body_after = ft.trim_start_matches(|c: char| {
                    c.is_ascii_digit() || matches!(c, '.' | ')' | ' ' | '\t')
                });
                if body_after.is_empty()
                    && cur.line_ids.len() == 1
                    && (n > 200 || seen_nums.contains(&n))
                {
                    continue;
                }
                let is_seq_marked =
                    n == max_seq_num + 1 && (cur.line_ids.len() >= 2 || cur.marker_range.is_some());
                let lower_list_item =
                    !is_seq_marked && body_after.chars().next().is_some_and(char::is_lowercase);
                let dup_statute = seen_nums.contains(&n)
                    && [
                        "parties ",
                        "everyone ",
                        "no person ",
                        "every person ",
                        "the court ",
                        "where ",
                    ]
                    .iter()
                    .any(|p| body_after.to_ascii_lowercase().starts_with(p));
                if lower_list_item || dup_statute {
                    continue;
                }
            }
        }
        if let Some(n) = cur.label.as_deref().and_then(|s| s.parse::<u32>().ok()) {
            let remerge = cleaned_notes.last().is_some_and(|prev| {
                let Some(p_num) = prev.label.as_deref().and_then(|s| s.parse::<u32>().ok())
                else {
                    return false;
                };
                let (Some(&p_prev), Some(&p_cur)) =
                    (prev.page_indexes.last(), cur.page_indexes.first())
                else {
                    return false;
                };
                if !(p_cur == p_prev || p_cur == p_prev + 1) {
                    return false;
                }
                let prev_started_paren = prev
                    .line_ids
                    .first()
                    .and_then(|id| text_by_lid.get(id.as_str()).copied())
                    .is_some_and(|t| t.trim_start().starts_with('('));
                let paren_sub_in_plain_note = first_text.is_some_and(|ft| ft.starts_with('('))
                    && !prev_started_paren
                    && n <= p_num + 1;
                let out_of_seq = n > p_num + 5
                    || n >= 500
                    || (n <= p_num && (seen_nums.contains(&n) || n == p_num))
                    || paren_sub_in_plain_note;
                if !out_of_seq {
                    return false;
                }
                let line_cont = first_text.is_some_and(|ft| {
                    if ft.starts_with('(') {
                        return true;
                    }
                    let rest = ft.trim_start_matches(|c: char| {
                        c.is_ascii_digit() || matches!(c, '.' | ')' | ' ' | '\t')
                    });
                    let rl = rest.to_ascii_lowercase();
                    rest.chars().next().is_some_and(|c| {
                        c.is_lowercase() || matches!(c, '(' | '[' | '<' | ',' | ';')
                    }) || ["at ", "rev'd", "online:", "dlr", "scr", "clr", "supra", "ibid"]
                        .iter()
                        .any(|tok| rl.starts_with(tok))
                });
                let prev_open = prev
                    .line_ids
                    .iter()
                    .rev()
                    .filter_map(|id| text_by_lid.get(id.as_str()).copied())
                    .map(str::trim)
                    .find(|s| !s.is_empty())
                    .is_some_and(|t| !t.ends_with(['.', '!', '?']));
                line_cont || prev_open
            });
            if remerge {
                if let Some(prev) = cleaned_notes.last_mut() {
                    merge_note_into(prev, cur, true);
                    continue;
                }
            }
            // Drop unlinked numbered blockquotes/lists misclassified as Footnote when a linked note
            // with the same number already exists and this item sits out of sequence.
            let next_is_seq = items
                .get(idx)
                .and_then(|o| o.as_ref())
                .and_then(parse_note_num)
                .is_some_and(|m| m == n + 1);
            let out_of_doc_seq = (max_seq_num == 0 && n > 10)
                || (max_seq_num > 0 && (n > max_seq_num + 5 || (n + 2 <= max_seq_num && !next_is_seq)));
            if linked_nums.contains(&n) && (seen_nums.contains(&n) || out_of_doc_seq) {
                continue;
            }
            if first_text.is_some_and(|ft| ft.trim_start().starts_with('('))
                && (1900..=2099).contains(&n)
            {
                continue;
            }
            seen_nums.insert(n);
            if (1..500).contains(&n) && (max_seq_num == 0 || n <= max_seq_num + 50) {
                max_seq_num = max_seq_num.max(n);
            }
        }
        cleaned_notes.push(cur);
    }
    cleaned_notes
}

pub fn moved_notes(
    pages: &[Page],
    slots: &Slots,
    evidence: &Evidence,
    fences: &Fences,
    moves: &[Move],
    index: &PdfTextIndex,
    oracle_given: bool,
) -> Vec<StructureNode> {
    let ctx = NoteLineCtx {
        pages,
        slots,
        fences,
        moves,
        oracle: oracle_given || std::env::var_os("LEGALPDF_DOC_ORACLE").is_some(),
    };
    let (mut held, mut rescued_sym_labels) = collect_held_note_groups(&ctx);
    let rescued_num_labels = rescue_band_note_openers(&ctx, evidence, &mut held, &mut rescued_sym_labels);
    reclaim_stub_body_lines(&ctx, &mut held, &rescued_num_labels);
    let segments =
        split_held_groups_into_segments(&ctx, held, &rescued_sym_labels, &rescued_num_labels);
    let (notes, noted_lines) =
        build_footnote_nodes(&ctx, evidence, index, segments, &rescued_sym_labels, &rescued_num_labels);
    if ctx.oracle {
        return notes;
    }
    let mut cleaned = merge_and_prune_notes(&ctx, notes);
    let active_lids: HashSet<&str> = cleaned
        .iter()
        .flat_map(|n| n.line_ids.iter().map(String::as_str))
        .collect();
    let active_noted_lines: HashSet<usize> = noted_lines
        .into_iter()
        .filter(|&k| active_lids.contains(ctx.line(k).id.as_str()))
        .collect();
    let mut call_idx = build_call_search_index(&ctx, evidence, index, &cleaned, &active_noted_lines);
    link_unmatched_numeric_calls(pages.len(), index, &mut call_idx, &mut cleaned);
    link_unmatched_symbolic_calls(pages.len(), index, &mut call_idx, &mut cleaned);
    sort_same_page_numeric_notes(&mut cleaned);
    cleaned
}
