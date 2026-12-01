//! Post-assembly graph passes: furniture rescue, TOC/epigraph/list/quote cleanup, paragraph splitting, and title recovery.

use crate::notes_post::is_footer_boilerplate;
use crate::text::text_index::PdfTextIndex;
use legal_structure_model::{
    DocumentStructure, NodeKind, PrimaryRole, ScalarRange, ScalarText, SourceJoin, StructureNode,
};
use std::collections::{HashMap, HashSet};

/// Controls which heuristic post-passes are safe to run on a given constituent `doc_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PostPassProfile {
    pub(crate) rescue_non_form_furniture_prose: bool,
    pub(crate) merge_mid_sentence_prose: bool,
    pub(crate) article_frontmatter_and_titles: bool,
    pub(crate) small_caps_title_repair: bool,
}

impl PostPassProfile {
    pub(crate) fn for_doc_type(doc_type: Option<&str>) -> Self {
        let is_form = doc_type == Some("form");
        let is_form_or_transcript = matches!(doc_type, Some("form" | "transcript"));
        let is_structured_non_article = matches!(
            doc_type,
            Some(
                "transcript"
                    | "legislation"
                    | "form"
                    | "contract"
                    | "affidavit"
                    | "pleading"
                    | "order"
                    | "correspondence"
            )
        );
        Self {
            rescue_non_form_furniture_prose: !is_form,
            merge_mid_sentence_prose: !is_form_or_transcript,
            article_frontmatter_and_titles: !is_structured_non_article,
            small_caps_title_repair: !is_structured_non_article,
        }
    }
}

fn slice_range(st: &ScalarText<'_>, r: &ScalarRange) -> String {
    st.slice_utf16(r.start..r.end).unwrap_or("").to_owned()
}

pub(crate) fn node_text_str(st: &ScalarText<'_>, n: &StructureNode) -> String {
    if !n.ranges.is_empty() {
        n.ranges
            .iter()
            .map(|r| slice_range(st, r))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        slice_range(st, &n.range)
    }
}

pub(crate) fn heading_text_str(st: &ScalarText<'_>, n: &StructureNode) -> String {
    slice_range(st, n.heading_range.as_ref().unwrap_or(&n.range))
}

pub(crate) fn node_pages(n: &StructureNode, index: &PdfTextIndex, page_spans: &[(usize, usize, usize)]) -> Vec<usize> {
    if !n.page_indexes.is_empty() {
        return n.page_indexes.clone();
    }
    let by_lines = index.page_indexes_for_line_ids(&n.line_ids);
    if !by_lines.is_empty() {
        return by_lines;
    }
    let mid = (n.range.start + n.range.end) / 2;
    page_spans
        .iter()
        .find(|&&(_, s, e)| mid >= s && mid <= e)
        .map(|&(p, ..)| vec![p])
        .unwrap_or_default()
}

fn norm_furn(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_digit() { '#' } else { c })
        .collect()
}

fn is_generic_title(nl: &str) -> bool {
    matches!(
        nl.trim(),
        "introduction"
            | "conclusion"
            | "abstract"
            | "summary"
            | "appendix"
            | "notes"
            | "endnotes"
            | "bibliography"
            | "bibliographie"
            | "sommaire"
            | "résumé"
            | "resumé"
            | "resume"
            | "acknowledgements"
            | "acknowledgments"
    )
}

fn is_enum_head(trimmed: &str) -> bool {
    if trimmed.split_whitespace().count() >= 2
        && crate::text_hygiene::split_roman_prefix_bytes(trimmed).is_some()
    {
        return true;
    }
    let Some(first) = trimmed.split_whitespace().next() else {
        return false;
    };
    if !(2..=8).contains(&first.len()) || trimmed.split_whitespace().count() < 2 {
        return false;
    }
    let core = first.trim_start_matches('(').trim_end_matches(['.', ')']);
    let has_delim =
        first.ends_with(['.', ')']) || (first.starts_with('(') && first.ends_with(')'));
    let is_num = !core.is_empty()
        && core.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && core.split('.').all(|seg| !seg.is_empty() && seg.len() <= 2);
    let is_roman = !core.is_empty()
        && core
            .bytes()
            .all(|b| matches!(b.to_ascii_uppercase(), b'I' | b'V' | b'X' | b'L' | b'C'));
    let is_alpha = core.len() == 1 && core.bytes().all(|b| b.is_ascii_alphabetic());
    has_delim && (is_num || is_roman || is_alpha)
}

pub(crate) fn is_running_head(trimmed: &str) -> bool {
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let wc = words.len();
    let upper = trimmed.to_ascii_uppercase();
    if upper.contains("VOLUME ") && wc <= 8 {
        return true;
    }
    if is_enum_head(trimmed) || wc > 10 {
        return false;
    }
    if upper.ends_with("LAW JOURNAL")
        || upper.ends_with("LAW REVIEW")
        || upper.ends_with("REVUE DE DROIT")
        || upper.ends_with("BAR REVIEW")
        || upper.ends_with("LAW REPORTS")
    {
        return true;
    }
    let is_4d = |s: &str| s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit());
    let is_pd = |s: &str, lo: usize, hi: usize| {
        s.starts_with('(')
            && s.ends_with(')')
            && (lo..=hi).contains(&(s.len() - 2))
            && s[1..s.len() - 1].bytes().all(|b| b.is_ascii_digit())
    };
    words.len() >= 3
        && ((is_pd(words[0], 4, 4)
            && (1..=3).contains(&words[1].len())
            && words[1].bytes().all(|b| b.is_ascii_digit()))
            || ((1..=4).contains(&words[0].len())
                && words[0].bytes().all(|b| b.is_ascii_digit())
                && is_pd(words[1], 4, 4))
            || (is_4d(words[0]) && is_pd(words[1], 1, 3)))
        && words[2]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
}

fn compute_first_big_body_start(structure: &DocumentStructure) -> Option<usize> {
    let st = ScalarText::new(&structure.text);
    structure
        .nodes
        .iter()
        .filter(|n| {
            matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
                && !matches!(
                    n.role,
                    Some(
                        PrimaryRole::Furniture
                            | PrimaryRole::PageLabel
                            | PrimaryRole::LineLabel
                            | PrimaryRole::Title
                    )
                )
                && node_text_str(&st, n).trim().chars().count() >= 150
        })
        .map(|n| n.range.start)
        .min()
}

pub(crate) fn run_post_passes(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    pages: &[legal_pdf_core::model::Page],
) {
    let profile = PostPassProfile::for_doc_type(structure.doc_type.as_deref());
    let page_spans: Vec<(usize, usize, usize)> = structure
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Page && n.range.end > n.range.start)
        .filter_map(|n| Some((*n.page_indexes.first()?, n.range.start, n.range.end)))
        .collect();
    let first_big_body_start = compute_first_big_body_start(structure);

    dedup_page_labels(structure, index, &page_spans, pages);
    rescue_furniture_and_affiliations(structure, index, &page_spans, first_big_body_start, profile);
    demote_furniture_headings(structure, index, &page_spans);
    tag_visual_captions(structure, index, &page_spans);
    crate::toc::tag_toc_blocks(structure, index, &page_spans);
    merge_stranded_marker_and_split_headings(structure, index, &page_spans, pages);
    if profile.merge_mid_sentence_prose {
        merge_split_prose_nodes(structure, index, &page_spans);
    }
    if profile.article_frontmatter_and_titles {
        crate::frontmatter::rescue_and_merge_titles(
            structure,
            index,
            &page_spans,
            first_big_body_start,
        );
        crate::frontmatter::strip_frontmatter_abstract_quotes(structure, index, &page_spans);
        crate::frontmatter::demote_front_back_license_boilerplate(structure, index, &page_spans);
        crate::frontmatter::demote_front_back_author_bios(structure, index, &page_spans);
        crate::lists_quotes::tag_early_epigraph_quotes(structure, index, &page_spans);
    } else if structure.doc_type.as_deref() == Some("transcript")
        && !structure
            .nodes
            .iter()
            .any(|n| n.role == Some(PrimaryRole::Title))
    {
        crate::frontmatter::rescue_and_merge_titles(
            structure,
            index,
            &page_spans,
            first_big_body_start,
        );
    }
    promote_outline_series_headings(structure, index, &page_spans);
    crate::lists_quotes::strip_spurious_indented_and_bib_quotes(
        structure,
        index,
        &page_spans,
        profile.article_frontmatter_and_titles,
    );
}
fn rescue_furniture_and_affiliations(structure: &mut DocumentStructure, index: &PdfTextIndex, page_spans: &[(usize, usize, usize)], first_big_body_start: Option<usize>, profile: PostPassProfile) {
    let st = ScalarText::new(&structure.text);
    let node_text_str = |n: &StructureNode| node_text_str(&st, n);
    let node_pages = |n: &StructureNode| node_pages(n, index, page_spans);
    let mut furn_page_counts: HashMap<String, HashSet<usize>> = HashMap::new();
    for n in &structure.nodes {
        if n.role == Some(PrimaryRole::Furniture) {
            let k = norm_furn(&node_text_str(n));
            if k.chars().count() >= 4 {
                furn_page_counts.entry(k).or_default().extend(node_pages(n));
            }
        }
    }
    let max_doc_page = page_spans.iter().map(|&(p, ..)| p).max().unwrap_or(0);
    let call_ranges: Vec<ScalarRange> = structure
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Footnote | NodeKind::Endnote))
        .flat_map(|n| n.calls.iter().copied())
        .collect();
    for n in &mut structure.nodes {
        let has_fn_call = call_ranges
            .iter()
            .any(|c| c.start >= n.range.start && c.end <= n.range.end);
        if profile.rescue_non_form_furniture_prose && n.kind == NodeKind::Prose && n.role == Some(PrimaryRole::Furniture) {
            let txt_owned = node_text_str(n);
            let tr = txt_owned.trim();
            let pgs = node_pages(n);
            let is_early_sym_bio = pgs.iter().all(|&p| p <= 2)
                && tr.starts_with(['*', '\u{2020}', '\u{2021}', '\u{2217}', '\u{F02A}']);
            let hn = norm_furn(tr);
            let repeat_pgs = furn_page_counts.get(&hn).map_or(0, HashSet::len);
            let wc = tr.split_whitespace().count();
            let lc_words = tr
                .split_whitespace()
                .filter(|w| w.chars().any(char::is_lowercase))
                .count();
            let low = tr.to_ascii_lowercase();
            let looks_real_furn = is_early_sym_bio
                || is_footer_boilerplate(tr)
                || is_running_head(tr)
                || tr.len() < 45
                || low.contains("http://")
                || low.contains("https://")
                || low.contains("bepress")
                || low.contains("recommended citation")
                || low.starts_with("page ")
                || low.contains("vol.");
            if has_fn_call || (repeat_pgs <= 1 && !looks_real_furn && wc >= 6 && lc_words >= 3) {
                n.role = None;
            }
        } else if profile.article_frontmatter_and_titles
            && n.kind == NodeKind::Prose
            && matches!(n.role, None | Some(PrimaryRole::Text))
            && !n.id.ends_with(":quote")
            && !has_fn_call
        {
            let pgs = node_pages(n);
            let on_p01 = pgs.iter().all(|&p| p <= 1);
            let early = first_big_body_start.is_none_or(|b| n.range.end <= b)
                && pgs.iter().all(|&p| p <= 2);
            let late = pgs.iter().all(|&p| p + 1 >= max_doc_page);
            let txt_owned = node_text_str(n);
            let tr = txt_owned.trim();
            let low = tr.to_ascii_lowercase();
            let has_email = low.contains("email:")
                || low.contains("emails:")
                || low.contains("corresponding author")
                || low.contains("correspondence concerning")
                || tr.contains('@');
            if early || late || (on_p01 && has_email) {
                let affil_kws = [
                    "university",
                    "universit",
                    "faculty of law",
                    "faculté de droit",
                    "department of",
                    "département de",
                    "school of law",
                    "corresponding author",
                    "correspondence concerning",
                    "managing editor",
                    "professor",
                    "associate professor",
                    "assistant professor",
                    "ll.b.",
                    "ll.m.",
                    "b.c.l.",
                    "j.d.",
                    "ph.d.",
                ];
                let kw_hits = affil_kws.iter().filter(|kw| low.contains(**kw)).count();
                let looks_speaker = tr.split_once(':').is_some_and(|(pre, _)| {
                    let p = pre.trim();
                    (2..=35).contains(&p.len())
                        && p.bytes()
                            .all(|b| b.is_ascii_uppercase() || b == b' ' || b == b'.')
                });
                let is_strong_bio_cred = pgs.iter().all(|&p| p <= 1)
                    && (tr.starts_with(['*', '\u{2020}', '\u{2021}', '\u{2217}', '\u{F02A}'])
                        || low.starts_with("written by ")
                        || low.contains("ll.b.")
                        || low.contains("ll.m.")
                        || low.contains("b.c.l.")
                        || low.contains("j.d.")
                        || low.contains("ph.d.")
                        || low.contains("associate professor")
                        || low.contains("assistant professor")
                        || low.contains("professor of law"));
                if tr.chars().count() <= 450
                    && !looks_speaker
                    && (has_email
                        || (kw_hits >= 1 && (!tr.ends_with('.') || is_strong_bio_cred))
                        || (kw_hits >= 2 && (late || tr.ends_with('.'))))
                {
                    n.role = Some(PrimaryRole::Furniture);
                }
            }
        }
    }
}

fn is_multi_sentence_or_prose_heading(ht: &str) -> bool {
    if is_enum_head(ht) {
        return false;
    }
    const ABBREVS: &[&str] = &[
        "v.", "r.", "no.", "nos.", "st.", "dr.", "mr.", "mrs.", "ms.", "prof.", "u.s.", "c.c.",
        "c.a.", "s.c.", "s.c.c.", "j.a.", "j.", "art.", "sec.", "s.", "para.", "fig.", "ed.",
        "eds.", "vol.", "ch.", "pt.", "inc.", "ltd.", "co.", "corp.", "al.",
    ];
    let bytes = ht.as_bytes();
    let multi_sent = ht.char_indices().any(|(i, c)| {
        if i < 18 || !matches!(c, '.' | '?' | '!') {
            return false;
        }
        let rest = &ht[i + c.len_utf8()..];
        let trimmed_rest = rest.trim_start();
        if trimmed_rest.len() == rest.len()
            || !trimmed_rest.chars().next().is_some_and(char::is_uppercase)
        {
            return false;
        }
        if c == '.' {
            let tok = ht[..=i]
                .rsplit(char::is_whitespace)
                .next()
                .unwrap_or("")
                .trim_start_matches(['(', '"', '\u{201C}', '\''])
                .to_ascii_lowercase();
            if ABBREVS.contains(&tok.as_str()) {
                return false;
            }
        }
        // Avoid single initials like "J. Smith"
        i == 0 || !bytes[i - 1].is_ascii_uppercase()
    });
    if multi_sent {
        return true;
    }
    let clen = ht.chars().count();
    let words: Vec<&str> = ht.split_whitespace().collect();
    if clen < 75 || !ht.ends_with('.') || words.len() < 10 {
        return false;
    }
    const VERBS: &[&str] = &[
        "is", "are", "was", "were", "have", "has", "had", "be", "been", "being", "can", "could",
        "may", "might", "must", "shall", "should", "will", "would", "presented", "require",
        "requires", "required", "shows", "show", "showed", "demonstrates", "demonstrate",
        "provides", "provide", "illustrates", "illustrate", "suggests", "suggest", "contains",
        "contain", "includes", "include", "indicates", "indicate", "remains", "remain",
    ];
    words.iter().any(|w| {
        let low = w
            .trim_matches(|ch: char| !ch.is_alphabetic())
            .to_ascii_lowercase();
        VERBS.contains(&low.as_str())
    })
}

fn is_visual_caption_text(t: &str) -> bool {
    let trimmed = t.trim();
    let clen = trimmed.chars().count();
    if !(6..=180).contains(&clen) || is_enum_head(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let mut after_kw = None;
    for kw in ["figure ", "fig. ", "table ", "tableau ", "chart ", "diagram ", "graphique "] {
        if let Some(rest) = lower.strip_prefix(kw) {
            after_kw = Some(rest.trim_start());
            break;
        }
    }
    let Some(rest) = after_kw else {
        return false;
    };
    let num_end = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        .count();
    let label = rest[..num_end].trim_end_matches('.');
    if label.is_empty()
        || !label.chars().any(|c| c.is_ascii_digit() || matches!(c, 'i' | 'v' | 'x'))
    {
        return false;
    }
    let after_num = &rest[label.len()..];
    if after_num.starts_with([':', '.', '-', '\u{2013}', '\u{2014}']) {
        return true;
    }
    if !after_num.starts_with(char::is_whitespace) {
        return false;
    }
    let next_word = after_num
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphabetic());
    !matches!(
        next_word,
        "is" | "are"
            | "was"
            | "were"
            | "has"
            | "have"
            | "shows"
            | "illustrates"
            | "presents"
            | "summarizes"
            | "compares"
            | "lists"
            | "contains"
            | "indicates"
            | "demonstrates"
            | "provides"
            | "sets"
            | "gives"
    )
}

fn tag_visual_captions(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let st = ScalarText::new(&structure.text);
    let mut vis: Vec<usize> = structure
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            !matches!(n.kind, NodeKind::Page | NodeKind::Section | NodeKind::Row | NodeKind::Cell)
                && !matches!(
                    n.role,
                    Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
                )
                && !n.id.ends_with(":quote")
        })
        .map(|(i, _)| i)
        .collect();
    vis.sort_by_key(|&i| (structure.nodes[i].range.start, structure.nodes[i].range.end));
    let is_visual = |idx: usize, page0: Option<usize>| -> bool {
        let m = &structure.nodes[idx];
        let mp = node_pages(m, index, page_spans).first().copied();
        if page0.is_some() && mp != page0 {
            return false;
        }
        if m.kind == NodeKind::Table {
            return true;
        }
        let mt = node_text_str(&st, m);
        let tr = mt.trim();
        tr.eq_ignore_ascii_case("[Image]") || tr.eq_ignore_ascii_case("[Figure]")
    };
    let mut to_caption: Vec<usize> = Vec::new();
    for (vi, &ni) in vis.iter().enumerate() {
        let n = &structure.nodes[ni];
        if !matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            || !matches!(n.role, None | Some(PrimaryRole::Text))
        {
            continue;
        }
        let txt = node_text_str(&st, n);
        if !is_visual_caption_text(&txt) {
            continue;
        }
        let pg0 = node_pages(n, index, page_spans).first().copied();
        let prev_vis = vi > 0 && is_visual(vis[vi - 1], pg0);
        let next_vis = vi + 1 < vis.len() && is_visual(vis[vi + 1], pg0);
        if prev_vis || next_vis {
            to_caption.push(ni);
        }
    }
    for ni in to_caption {
        structure.nodes[ni].role = Some(PrimaryRole::Caption);
    }
}

fn dedup_page_labels(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
    pages: &[legal_pdf_core::model::Page],
) {
    let st = ScalarText::new(&structure.text);
    let mut by_page: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ni, n) in structure.nodes.iter().enumerate() {
        if n.role != Some(PrimaryRole::PageLabel) {
            continue;
        }
        let pgs = node_pages(n, index, page_spans);
        if let Some(&p) = pgs.first() {
            by_page.entry(p).or_default().push(ni);
        }
    }
    let clean_num = |s: &str| -> Option<i64> {
        let cleaned: String = s.chars().filter(|c| !c.is_control() && !c.is_whitespace()).collect();
        cleaned.parse::<i64>().ok()
    };
    let mut dual_shift_counts: HashMap<(i64, i64), usize> = HashMap::new();
    for (&p, idxs) in &by_page {
        if idxs.len() == 2 {
            let mut vals: Vec<i64> = idxs
                .iter()
                .filter_map(|&ni| {
                    let n = &structure.nodes[ni];
                    let raw = n.label.clone().unwrap_or_else(|| node_text_str(&st, n));
                    clean_num(&raw)
                })
                .collect();
            vals.sort_unstable();
            if vals.len() == 2 && vals[0] + 1 < vals[1] {
                *dual_shift_counts
                    .entry((vals[0] - p as i64, vals[1] - p as i64))
                    .or_default() += 1;
            }
        }
    }
    let mut demote: HashSet<usize> = HashSet::new();
    for (&p, idxs) in &by_page {
        if idxs.len() <= 1 {
            continue;
        }
        let nums: Vec<Option<i64>> = idxs
            .iter()
            .map(|&ni| {
                let n = &structure.nodes[ni];
                let raw = n.label.clone().unwrap_or_else(|| node_text_str(&st, n));
                clean_num(&raw)
            })
            .collect();
        if idxs.len() == 2 {
            if let (Some(a), Some(b)) = (nums[0], nums[1]) {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                if lo + 1 == hi {
                    continue;
                }
                if (1..=250).contains(&lo)
                    && dual_shift_counts
                        .get(&(lo - p as i64, hi - p as i64))
                        .is_some_and(|&cnt| cnt >= 3)
                {
                    continue;
                }
            }
        }
        let printed_norm = pages
            .get(p)
            .and_then(|pg| pg.printed_label.as_deref())
            .map(|s| s.chars().filter(|c| !c.is_control() && !c.is_whitespace()).collect::<String>())
            .filter(|s| !s.is_empty());
        if let Some(ref pl) = printed_norm {
            let matched: Vec<usize> = idxs
                .iter()
                .copied()
                .filter(|&ni| {
                    let n = &structure.nodes[ni];
                    let raw = n.label.clone().unwrap_or_else(|| node_text_str(&st, n));
                    let rn: String = raw.chars().filter(|c| !c.is_control() && !c.is_whitespace()).collect();
                    rn == *pl
                })
                .collect();
            if !matched.is_empty() {
                let mut kept_one = false;
                for &ni in idxs {
                    if matched.contains(&ni) && !kept_one {
                        kept_one = true;
                    } else {
                        demote.insert(ni);
                    }
                }
                continue;
            }
        }
        for (idx_pos, &ni) in idxs.iter().enumerate() {
            if let Some(v) = nums[idx_pos] {
                if (1900..=2099).contains(&v) && nums.iter().any(|o| o.is_some_and(|ov| !(1900..=2099).contains(&ov))) {
                    demote.insert(ni);
                }
            }
        }
    }
    for ni in demote {
        let n = &mut structure.nodes[ni];
        n.role = Some(PrimaryRole::Furniture);
        n.label = None;
    }
}

fn merge_stranded_marker_and_split_headings(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
    pages: &[legal_pdf_core::model::Page],
) {
    let mut line_geom: HashMap<&str, ([f64; 4], f64)> = HashMap::new();
    for pg in pages {
        for ln in &pg.lines {
            line_geom.insert(ln.id.as_str(), (ln.bbox, ln.size));
        }
    }
    let st = ScalarText::new(&structure.text);
    let (parent_ids, quote_overlay_bases) = collect_node_relations(&structure.nodes);
    let vis: Vec<usize> = structure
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
            ) && !n.id.ends_with(":quote")
        })
        .map(|(i, _)| i)
        .collect();
    let mut drop = vec![false; structure.nodes.len()];
    for pair in vis.windows(2) {
        let (ai, bi) = (pair[0], pair[1]);
        if drop[ai] || drop[bi] {
            continue;
        }
        let a = &structure.nodes[ai];
        let b = &structure.nodes[bi];
        if a.grammar.as_deref() == Some("contents")
            || b.grammar.as_deref() == Some("contents")
            || parent_ids.contains(&a.id)
            || parent_ids.contains(&b.id)
            || quote_overlay_bases.contains(&a.id)
            || quote_overlay_bases.contains(&b.id)
        {
            continue;
        }
        let pa = node_pages(a, index, page_spans);
        let pb = node_pages(b, index, page_spans);
        if pa.is_empty() || pa != pb {
            continue;
        }
        // Case 1: Same-baseline stranded outline marker prose (`"2."`, `"II."`, `"A."`, `"III"`, `"V:"`) + unnumbered Heading (`"FACTS"`).
        if matches!(a.kind, NodeKind::Prose | NodeKind::Paragraph)
            && b.kind == NodeKind::Heading
            && a.line_ids.len() == 1
        {
            let at_owned = node_text_str(&st, a);
            let at = at_owned.trim();
            let bt_owned = heading_text_str(&st, b);
            let bt = bt_owned.trim();
            let valid_marker = ((2..=7).contains(&at.chars().count())
                && at.ends_with(['.', ')'])
                && legal_structure_model::headings::classify_heading_series(&format!("{at} Heading")).is_some())
                || ((1..=6).contains(&at.chars().count())
                    && legal_structure_model::headings::is_ascii_roman(at.trim_end_matches(':'), true));
            let same_baseline = a
                .line_ids
                .first()
                .and_then(|id| line_geom.get(id.as_str()))
                .zip(b.line_ids.first().and_then(|id| line_geom.get(id.as_str())))
                .is_some_and(|((ab, _), (bb, _))| (ab[1] - bb[1]).abs() <= 8.0 && bb[0] > ab[0]);
            if valid_marker
                && !bt.is_empty()
                && !bt.chars().last().is_some_and(|c| c.is_ascii_digit())
                && legal_structure_model::headings::classify_heading_series(bt).is_none()
                && same_baseline
            {
                let (a_range, a_ranges, a_lines) = (a.range.clone(), a.ranges.clone(), a.line_ids.clone());
                let b_first = b.range.start;
                let a_start = a.range.start;
                let b_mut = &mut structure.nodes[bi];
                let mut new_ranges = if !a_ranges.is_empty() { a_ranges } else { vec![a_range.clone()] };
                if !b_mut.ranges.is_empty() {
                    new_ranges.extend(b_mut.ranges.clone());
                } else {
                    new_ranges.push(b_mut.range.clone());
                }
                b_mut.ranges = new_ranges;
                b_mut.range.start = b_mut.range.start.min(a_range.start);
                if let Some(ref mut hr) = b_mut.heading_range {
                    hr.start = hr.start.min(a_range.start);
                }
                let mut new_lines = a_lines;
                new_lines.extend(b_mut.line_ids.clone());
                b_mut.line_ids = new_lines;
                structure.joins.push(SourceJoin {
                    from: a_start,
                    to: b_first,
                    separator: " ".to_owned(),
                });
                drop[ai] = true;
                continue;
            }
        }
        // Case 2: Split multi-line case-name Heading (`III. DWH v. DJR:` + subtitle, or `III. ONTARIO (...)` + `V. CRIMINAL...`).
        if a.kind == NodeKind::Heading && b.kind == NodeKind::Heading {
            let at_owned = heading_text_str(&st, a);
            let at = at_owned.trim();
            let bt_owned = heading_text_str(&st, b);
            let bt = bt_owned.trim();
            let close_vert = a
                .line_ids
                .last()
                .and_then(|id| line_geom.get(id.as_str()))
                .zip(b.line_ids.first().and_then(|id| line_geom.get(id.as_str())))
                .is_some_and(|((ab, asz), (bb, bsz))| {
                    let gap = bb[1] - ab[3];
                    gap >= -4.0 && gap <= asz.max(*bsz).max(10.0) * 1.8 && (asz - bsz).abs() <= 1.5
                });
            let is_split_case_or_colon = (at.ends_with(':')
                && legal_structure_model::headings::classify_heading_series(bt).is_none())
                || (legal_structure_model::headings::classify_heading_series(at).is_some()
                    && (bt.starts_with("V. ") || bt.starts_with("v. ")));
            if close_vert && is_split_case_or_colon && !at.is_empty() && !bt.is_empty() {
                let (b_range, b_ranges, b_lines) = (b.range.clone(), b.ranges.clone(), b.line_ids.clone());
                let a_mut = &mut structure.nodes[ai];
                if a_mut.ranges.is_empty() && a_mut.range.end > a_mut.range.start {
                    a_mut.ranges.push(a_mut.range.clone());
                }
                if !b_ranges.is_empty() {
                    a_mut.ranges.extend(b_ranges);
                } else {
                    a_mut.ranges.push(b_range.clone());
                }
                a_mut.range.end = a_mut.range.end.max(b_range.end);
                if let Some(ref mut hr) = a_mut.heading_range {
                    hr.end = hr.end.max(b_range.end);
                }
                a_mut.line_ids.extend(b_lines);
                drop[bi] = true;
            }
        }
    }
    if drop.iter().any(|&d| d) {
        let mut di = 0usize;
        structure.nodes.retain(|_| {
            let keep = !drop[di];
            di += 1;
            keep
        });
    }
}

fn demote_furniture_headings(structure: &mut DocumentStructure, index: &PdfTextIndex, page_spans: &[(usize, usize, usize)]) {
    let st = ScalarText::new(&structure.text);
    let node_text_str = |n: &StructureNode| node_text_str(&st, n);
    let heading_text_str = |n: &StructureNode| heading_text_str(&st, n);
    let node_pages = |n: &StructureNode| node_pages(n, index, page_spans);
    let mut heading_norm_counts: HashMap<String, HashSet<usize>> = HashMap::new();
    for n in &structure.nodes {
        if n.kind == NodeKind::Heading {
            let k = norm_furn(&heading_text_str(n));
            if !k.is_empty() {
                heading_norm_counts.entry(k).or_default().extend(node_pages(n));
            }
        }
    }
    let furn_norms: HashSet<String> = structure
        .nodes
        .iter()
        .filter(|n| n.role == Some(PrimaryRole::Furniture))
        .map(|n| norm_furn(&node_text_str(n)))
        .filter(|s| s.chars().count() >= 4)
        .collect();
    let vis_for_demote: Vec<usize> = structure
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
            ) && !n.id.ends_with(":quote")
        })
        .map(|(i, _)| i)
        .collect();
    let mut to_demote: Vec<usize> = Vec::new();
    let mut to_prose: Vec<usize> = Vec::new();
    for (vi, &ni) in vis_for_demote.iter().enumerate() {
        let n = &structure.nodes[ni];
        if n.kind != NodeKind::Heading {
            continue;
        }
        let ht_owned = heading_text_str(n);
        let ht = ht_owned.trim();
        if ht.is_empty() {
            continue;
        }
        let hn = norm_furn(ht);
        let head_pgs = heading_norm_counts.get(&hn).map_or(0, HashSet::len);
        let matches_furn = ht.chars().count() >= 4
            && furn_norms.contains(&hn)
            && (!is_generic_title(&hn) || head_pgs >= 2);
        let repeated_running_head = !is_generic_title(&hn)
            && !is_enum_head(ht)
            && ht.chars().count() >= 4
            && ht.chars().count() <= 80
            && !ht.ends_with('?')
            && head_pgs >= 3;
        let hl = ht.to_ascii_lowercase();
        let mid_rubric = matches!(hl.as_str(), "book review" | "book note")
            && vi > 0
            && vi + 1 < vis_for_demote.len()
            && {
                let prev = &structure.nodes[vis_for_demote[vi - 1]];
                let next = &structure.nodes[vis_for_demote[vi + 1]];
                if matches!(prev.kind, NodeKind::Prose | NodeKind::Paragraph)
                    && matches!(next.kind, NodeKind::Prose | NodeKind::Paragraph)
                {
                    let pt_owned = node_text_str(prev);
                    let pt = pt_owned.trim();
                    let nt_owned = node_text_str(next);
                    let nt = nt_owned.trim();
                    pt.chars().count() >= 25
                        && pt
                            .chars()
                            .next_back()
                            .is_some_and(|c| c.is_ascii_alphabetic() || c == ',')
                        && nt.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                        && !nt.to_ascii_lowercase().starts_with("http")
                        && !is_enum_head(nt)
                } else {
                    false
                }
            };
        if matches_furn || is_running_head(ht) || repeated_running_head || mid_rubric {
            to_demote.push(ni);
        } else if is_multi_sentence_or_prose_heading(ht) {
            to_prose.push(ni);
        }
    }
    for ni in to_demote {
        let n = &mut structure.nodes[ni];
        n.kind = NodeKind::Prose;
        n.role = Some(PrimaryRole::Furniture);
        n.level = None;
        n.heading_range = None;
    }
    for ni in to_prose {
        let n = &mut structure.nodes[ni];
        n.kind = NodeKind::Prose;
        n.role = Some(PrimaryRole::Text);
        n.level = None;
        n.heading_range = None;
    }
}

pub(crate) fn collect_node_relations(nodes: &[StructureNode]) -> (HashSet<String>, HashSet<String>) {
    let parent_ids = nodes.iter().filter_map(|n| n.parent_id.clone()).collect();
    let quote_overlay_bases = nodes
        .iter()
        .filter_map(|n| n.id.strip_suffix(":quote").map(str::to_owned))
        .collect();
    (parent_ids, quote_overlay_bases)
}

fn merge_split_prose_nodes(structure: &mut DocumentStructure, index: &PdfTextIndex, page_spans: &[(usize, usize, usize)]) {
    let st = ScalarText::new(&structure.text);
    let fragment = |id: &str| index.line(id).map(|f| (f.range, f.page_index));
    let node_text_str = |n: &StructureNode| node_text_str(&st, n);
    let node_pages = |n: &StructureNode| node_pages(n, index, page_spans);
    let (parent_ids, quote_overlay_bases) = collect_node_relations(&structure.nodes);
    let merge_vis: Vec<usize> = structure
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            !matches!(
                n.kind,
                NodeKind::Page | NodeKind::Footnote | NodeKind::Endnote
            ) && !matches!(
                n.role,
                Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
            )
        })
        .map(|(i, _)| i)
        .collect();
    let mut merge_drop = vec![false; structure.nodes.len()];
    let mut root_idx: Option<usize> = None;
    for (vi, &ni) in merge_vis.iter().enumerate() {
        if vi == 0 {
            root_idx = Some(ni);
            continue;
        }
        let prev_raw = merge_vis[vi - 1];
        let mut pending_hyphen_join: Option<(usize, usize)> = None;
        let can_merge = if let Some(ri) = root_idx {
            let a = &structure.nodes[ri];
            let b = &structure.nodes[ni];
            let contiguous_or_only_aux = (prev_raw + 1..ni).all(|mid| {
                matches!(
                    structure.nodes[mid].kind,
                    NodeKind::Page | NodeKind::Footnote | NodeKind::Endnote
                ) || matches!(
                    structure.nodes[mid].role,
                    Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
                )
            });
            let compatible_kind = (matches!(a.kind, NodeKind::Prose | NodeKind::Paragraph)
                && matches!(b.kind, NodeKind::Prose | NodeKind::Paragraph))
                || (a.kind == b.kind && a.kind == NodeKind::Quote);
            let compatible_meta = contiguous_or_only_aux
                && compatible_kind
                && a.role == b.role
                && matches!(a.role, None | Some(PrimaryRole::Text))
                && a.grammar.is_none()
                && b.grammar.is_none()
                && a.parent_id == b.parent_id
                && !parent_ids.contains(&a.id)
                && !parent_ids.contains(&b.id)
                && !quote_overlay_bases.contains(&a.id)
                && !quote_overlay_bases.contains(&b.id)
                && !a.id.ends_with(":quote")
                && !b.id.ends_with(":quote");
            if !compatible_meta {
                false
            } else {
                let pa = node_pages(a);
                let pb = node_pages(b);
                let pg_ok = pa.last().zip(pb.first()).is_some_and(|(&al, &bf)| {
                    bf >= al && bf <= al + 1
                });
                if !pg_ok {
                    false
                } else {
                    let a_txt_owned = node_text_str(a);
                    let b_txt_owned = node_text_str(b);
                    let at = a_txt_owned.trim();
                    let bt = b_txt_owned.trim();
                    let ok = !at.is_empty()
                        && !bt.is_empty()
                        && !at.ends_with(['.', '?', '!', ':'])
                        && bt.chars().next().is_some_and(char::is_lowercase)
                        && !is_enum_head(bt);
                    if ok
                        && at.ends_with('-')
                        && at[..at.len() - 1]
                            .chars()
                            .next_back()
                            .is_some_and(char::is_lowercase)
                    {
                        pending_hyphen_join = a
                            .line_ids
                            .last()
                            .and_then(|lid| fragment(lid).map(|(r, _)| r.start))
                            .zip(
                                b.line_ids
                                    .first()
                                    .and_then(|lid| fragment(lid).map(|(r, _)| r.start)),
                            );
                    }
                    ok
                }
            }
        } else {
            false
        };
        if can_merge {
            let ri = root_idx.unwrap();
            let (b_range, b_ranges, b_pages, b_lines) = {
                let b = &structure.nodes[ni];
                (
                    b.range.clone(),
                    b.ranges.clone(),
                    b.page_indexes.clone(),
                    b.line_ids.clone(),
                )
            };
            let a = &mut structure.nodes[ri];
            if a.ranges.is_empty() && a.range.end > a.range.start {
                a.ranges.push(a.range.clone());
            }
            if let Some((fa_start, fb_start)) = pending_hyphen_join {
                if let Some(last_r) = a.ranges.last_mut() {
                    if last_r.end > last_r.start + 1 && st.slice_utf16((last_r.end - 1)..last_r.end) == Some("-") {
                        last_r.end -= 1;
                        structure.joins.push(SourceJoin {
                            from: fa_start,
                            to: fb_start,
                            separator: String::new(),
                        });
                    }
                }
            }
            if !b_ranges.is_empty() {
                a.ranges.extend(b_ranges);
            } else if b_range.end > b_range.start {
                a.ranges.push(b_range.clone());
            }
            if b_range.end > b_range.start {
                if a.range.end <= a.range.start {
                    a.range = b_range;
                } else {
                    a.range.start = a.range.start.min(b_range.start);
                    a.range.end = a.range.end.max(b_range.end);
                }
            }
            for p in b_pages {
                if !a.page_indexes.contains(&p) {
                    a.page_indexes.push(p);
                }
            }
            a.line_ids.extend(b_lines);
            merge_drop[ni] = true;
        } else {
            root_idx = Some(ni);
        }
    }
        if merge_drop.iter().any(|&d| d) {
        let mut di = 0usize;
        structure.nodes.retain(|_| {
            let keep = !merge_drop[di];
            di += 1;
            keep
        });
    }
}

/// Promotes unpromoted outline-series `Prose`/`Paragraph` nodes (`I. ...`, `A. ...`, `a. ...`, `1. ...`,
/// including letter-spaced small-caps headings) to `NodeKind::Heading` when matching an existing document
/// outline series or clear Title-Case/ALL-CAPS `UpperRoman`/`UpperAlpha` formatting.
fn promote_outline_series_headings(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    use legal_structure_model::headings::{classify_heading_series, HeadingSeries};
    const DANGLING_END_WORDS: &[&str] = &[
        "the", "a", "an", "of", "to", "in", "for", "with", "on", "at", "by", "from", "as", "or",
        "and", "any", "that", "which", "is", "are", "be", "not", "best",
    ];
    let _ = (index, page_spans);
    let st = ScalarText::new(&structure.text);
    let (parent_ids, quote_overlay_bases) = collect_node_relations(&structure.nodes);
    let mut existing_discriminants = HashSet::new();
    for n in &structure.nodes {
        if n.kind == NodeKind::Heading {
            let ht = heading_text_str(&st, n);
            if let Some((ser, _)) = classify_heading_series(ht.trim()) {
                existing_discriminants.insert(std::mem::discriminant(&ser));
            }
        }
    }
    let vis_nodes: Vec<usize> = structure
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            !matches!(
                n.kind,
                NodeKind::Page | NodeKind::Footnote | NodeKind::Endnote | NodeKind::Row | NodeKind::Cell
            ) && !matches!(
                n.role,
                Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
            ) && !n.id.ends_with(":quote")
        })
        .map(|(i, _)| i)
        .collect();
    let mut promote_idxs: Vec<usize> = Vec::new();
    for (vi, &ni) in vis_nodes.iter().enumerate() {
        let n = &structure.nodes[ni];
        if !matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            || matches!(
                n.role,
                Some(
                    PrimaryRole::Title
                        | PrimaryRole::Furniture
                        | PrimaryRole::PageLabel
                        | PrimaryRole::LineLabel
                )
            )
            || n.grammar.as_deref() == Some("contents")
            || n.grammar.as_deref() == Some("epigraph")
            || n.id.ends_with(":quote")
            || parent_ids.contains(&n.id)
            || quote_overlay_bases.contains(&n.id)
        {
            continue;
        }
        let s_owned = node_text_str(&st, n);
        let tr = s_owned.trim();
        let clen = tr.chars().count();
        if !(4..=140).contains(&clen)
            || tr.lines().count() > 2
            || tr.starts_with('(')
            || tr.ends_with([',', ';', ':'])
            || tr.to_ascii_lowercase().contains("http")
            || crate::headings::looks_like_doc_author_byline(tr)
        {
            continue;
        }
        let Some((series, tok)) = classify_heading_series(tr) else {
            continue;
        };
        let rest_after_tok = &tr[tok.len()..];
        let rest_no_delim = rest_after_tok.strip_prefix(['.', ')']).unwrap_or(rest_after_tok);
        if !rest_no_delim.chars().next().is_some_and(char::is_whitespace) {
            continue;
        }
        if matches!(tok.as_str(), "Q" | "A") && rest_after_tok.trim_start().starts_with(':') {
            continue;
        }
        if tr.ends_with('.') && (clen > 55 || tr.split_whitespace().count() > 8) {
            continue;
        }
        let after_tok = tr[tok.len()..].trim_start_matches(['.', ')', ' ', '\t']);
        if after_tok.is_empty()
            || after_tok.starts_with(['"', '\u{201C}', '\u{00AB}'])
            || after_tok.chars().filter(|c| c.is_alphabetic()).count() < 2
            || !after_tok.chars().next().is_some_and(char::is_uppercase)
            || after_tok.starts_with("v. ")
            || after_tok.starts_with("c. ")
            || after_tok.contains(", ed.,")
        {
            continue;
        }
        let alpha_words: Vec<&str> = after_tok
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphabetic))
            .collect();
        if alpha_words.is_empty() || (tr.ends_with('?') && alpha_words.len() > 8) {
            continue;
        }
        let last_word = tr
            .split_whitespace()
            .next_back()
            .unwrap_or("")
            .trim_end_matches(|c: char| !c.is_alphabetic())
            .to_ascii_lowercase();
        if DANGLING_END_WORDS.contains(&last_word.as_str()) {
            continue;
        }
        let prev_mid_sentence = vi.checked_sub(1).is_some_and(|pi| {
            let pn = &structure.nodes[vis_nodes[pi]];
            matches!(pn.kind, NodeKind::Prose | NodeKind::Paragraph) && {
                let pt = node_text_str(&st, pn);
                let ptr = pt.trim();
                !ptr.is_empty()
                    && !ptr.ends_with([
                        '.', '?', '!', ':', ';', '\u{201D}', '\u{00BB}', ')', '"',
                    ])
            }
        });
        let next_lowercase_cont = vis_nodes.get(vi + 1).is_some_and(|&nxi| {
            let nn = &structure.nodes[nxi];
            matches!(nn.kind, NodeKind::Prose | NodeKind::Paragraph)
                && node_text_str(&st, nn)
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(char::is_lowercase)
        });
        if prev_mid_sentence || next_lowercase_cont {
            continue;
        }
        let has_matching_doc_series =
            existing_discriminants.contains(&std::mem::discriminant(&series));
        let is_all_caps = !after_tok.chars().any(char::is_lowercase);
        let is_title_case = alpha_words
            .iter()
            .filter(|w| w.chars().next().is_some_and(char::is_uppercase))
            .count()
            * 2
            >= alpha_words.len();
        let heading_cased = is_all_caps
            || is_title_case
            || (clen <= 55 && alpha_words.len() <= 7 && !tr.ends_with(['.', '?', '!']));
        let is_major_styled = matches!(
            series,
            HeadingSeries::UpperRoman(_) | HeadingSeries::UpperAlpha(_)
        ) && (is_all_caps || is_title_case);
        if (has_matching_doc_series && heading_cased) || is_major_styled {
            promote_idxs.push(ni);
        }
    }
    for ni in promote_idxs {
        let n = &mut structure.nodes[ni];
        n.kind = NodeKind::Heading;
        n.role = None;
        n.heading_range = Some(n.range.clone());
        if n.level.is_none() {
            n.level = Some(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PostPassProfile;

    #[test]
    fn post_pass_profile_gates_article_rules_off_structured_non_articles() {
        let art = PostPassProfile::for_doc_type(Some("article"));
        assert!(art.rescue_non_form_furniture_prose);
        assert!(art.merge_mid_sentence_prose);
        assert!(art.article_frontmatter_and_titles);
        assert!(art.small_caps_title_repair);

        for kind in ["contract", "affidavit", "legislation", "pleading", "order", "correspondence"] {
            let p = PostPassProfile::for_doc_type(Some(kind));
            assert!(p.rescue_non_form_furniture_prose);
            assert!(p.merge_mid_sentence_prose);
            assert!(!p.article_frontmatter_and_titles, "{kind} must skip article title/byline passes");
            assert!(!p.small_caps_title_repair, "{kind} must skip small-caps title edits");
        }

        let tr = PostPassProfile::for_doc_type(Some("transcript"));
        assert!(!tr.merge_mid_sentence_prose);
        assert!(!tr.article_frontmatter_and_titles);

        let form = PostPassProfile::for_doc_type(Some("form"));
        assert!(!form.rescue_non_form_furniture_prose);
        assert!(!form.merge_mid_sentence_prose);
        assert!(!form.article_frontmatter_and_titles);

        // Unknown / generic inputs preserve the safe agnostic defaults (`None` / `"judgment"` / `"report"`).
        assert_eq!(PostPassProfile::for_doc_type(None), art);
    }
}
