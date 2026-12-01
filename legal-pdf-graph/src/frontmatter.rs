//! Front-matter passes: repository cover fingerprinting, title recovery/merging, and abstract quote stripping.

use crate::headings::looks_like_doc_author_byline;
use crate::post_passes::{collect_node_relations, is_running_head, node_pages, node_text_str};
use crate::text::text_index::PdfTextIndex;
use legal_structure_model::{DocumentStructure, NodeKind, PrimaryRole, ScalarText, StructureNode};
use std::collections::{HashMap, HashSet};

/// Strips spurious `:quote` overlays and standalone `Quote` labels from front-matter Abstract / Résumé
/// paragraphs on article pages 0..=2 (preserving real epigraph quotes).
pub(crate) fn strip_frontmatter_abstract_quotes(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let st = ScalarText::new(&structure.text);
    let max_pg = if is_repository_cover_page(&structure.nodes, &st, index, page_spans, 0) {
        2usize
    } else {
        1usize
    };
    let mut first_intro_start: Option<usize> = None;
    let mut first_abs_start: Option<usize> = None;
    let mut first_toc_start: Option<usize> = None;
    let mut first_body_head_start: Option<usize> = None;
    let is_intro_heading = |low: &str| -> bool {
        low == "introduction"
            || low.ends_with(". introduction")
            || low.ends_with(") introduction")
            || low.ends_with(": introduction")
            || (low.ends_with(" introduction") && low.split_whitespace().count() <= 3)
    };
    for n in &structure.nodes {
        let pgs = node_pages(n, index, page_spans);
        if pgs.first().is_none_or(|&p| p > 3) {
            continue;
        }
        if n.grammar.as_deref() == Some("contents") {
            first_toc_start =
                Some(first_toc_start.map_or(n.range.start, |prev| prev.min(n.range.start)));
        }
        let s = node_text_str(&st, n);
        let low = s.trim().trim_end_matches(['.', ':']).to_ascii_lowercase();
        if n.kind == NodeKind::Heading
            && !matches!(
                low.as_str(),
                "abstract" | "résumé" | "resume" | "sommaire" | "contents" | "table of contents"
            )
        {
            first_body_head_start =
                Some(first_body_head_start.map_or(n.range.start, |prev| prev.min(n.range.start)));
        }
        if n.kind == NodeKind::Heading && is_intro_heading(&low) {
            first_intro_start =
                Some(first_intro_start.map_or(n.range.start, |prev| prev.min(n.range.start)));
        } else if matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            && is_intro_heading(&low)
            && s.trim().chars().count() <= 30
        {
            first_intro_start =
                Some(first_intro_start.map_or(n.range.start, |prev| prev.min(n.range.start)));
        }
        if matches!(n.kind, NodeKind::Heading | NodeKind::Prose)
            && matches!(low.as_str(), "abstract" | "résumé" | "resume" | "sommaire")
        {
            first_abs_start =
                Some(first_abs_start.map_or(n.range.start, |prev| prev.min(n.range.start)));
        }
    }

    let mut drop_ids: HashSet<String> = HashSet::new();
    let mut convert_ids: HashSet<String> = HashSet::new();
    for n in &structure.nodes {
        if n.kind != NodeKind::Quote {
            continue;
        }
        let is_overlay = n.id.ends_with(":quote") && n.grammar.as_deref() == Some("display_quotation");
        let pgs = node_pages(n, index, page_spans);
        let raw = node_text_str(&st, n);
        let tr = raw.trim();
        let clen = tr.chars().count();
        let outer_quoted = (tr.starts_with('"') && tr.ends_with('"'))
            || (tr.starts_with('\u{201C}') && tr.ends_with('\u{201D}'))
            || (tr.starts_with('\u{00AB}') && tr.ends_with('\u{00BB}'));
        let last_line = tr.lines().next_back().unwrap_or("").trim();
        let ends_epi_attr =
            last_line.starts_with(['\u{2014}', '\u{2013}']) && last_line.chars().count() < 80;
        if clen < 120 || outer_quoted || ends_epi_attr {
            continue;
        }
        let low = tr.to_ascii_lowercase();
        let starts_abs_kw = ["abstract", "résumé", "resumé", "resume", "sommaire"]
            .iter()
            .any(|p| low.starts_with(p));
        let contains_self_ref = [
            "this article",
            "this paper",
            "this essay",
            "this comment",
            "this note",
            "cet article",
            "cette étude",
            "l'auteur",
            "l\u{2019}auteur",
            "the author argues",
            "the author examines",
        ]
        .iter()
        .any(|p| low.contains(p));
        let has_abs_cue = starts_abs_kw || contains_self_ref;
        let allowed_max_pg = if is_overlay && has_abs_cue {
            max_pg.max(2)
        } else {
            max_pg
        };
        if pgs.first().is_none_or(|&p| p > allowed_max_pg) {
            continue;
        }
        let before_intro = first_intro_start.is_some_and(|s| n.range.end <= s);
        let before_toc = first_toc_start.is_some_and(|s| n.range.end <= s);
        let before_body_head = first_body_head_start.is_some_and(|s| n.range.end <= s);
        let after_abs_hdr = first_abs_start.is_some_and(|s| n.range.start >= s)
            && first_body_head_start.is_none_or(|s| n.range.end <= s);
        if after_abs_hdr
            || ((before_intro || before_toc) && (clen >= 200 || has_abs_cue))
            || (before_body_head && clen >= 160 && has_abs_cue)
            || (is_overlay && has_abs_cue)
        {
            if is_overlay {
                drop_ids.insert(n.id.clone());
            } else {
                convert_ids.insert(n.id.clone());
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

/// Demotes short Creative Commons / journal copyright / citation boilerplate on first/last 2 article pages to `Furniture`.
pub(crate) fn demote_front_back_license_boilerplate(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let min_pg = page_spans.iter().map(|&(p, ..)| p).min().unwrap_or(0);
    let max_pg = page_spans.iter().map(|&(p, ..)| p).max().unwrap_or(0);
    let st = ScalarText::new(&structure.text);
    for n in &mut structure.nodes {
        if !matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            || matches!(
                n.role,
                Some(
                    PrimaryRole::Furniture
                        | PrimaryRole::PageLabel
                        | PrimaryRole::LineLabel
                        | PrimaryRole::Title
                )
            )
        {
            continue;
        }
        let pgs = node_pages(n, index, page_spans);
        let in_edge_band = pgs
            .iter()
            .any(|&p| p <= min_pg + 3 || p + 1 >= max_pg);
        let s = node_text_str(&st, n);
        let tr = s.trim();
        if tr.chars().count() > 450 {
            continue;
        }
        let low = tr.to_ascii_lowercase();
        let is_global_watermark = low.contains("downloaded from http")
            || low.contains("follow this and additional works at")
            || low.contains("brought to you for free and open access by")
            || low.contains("published online by cambridge university press");
        if !in_edge_band && !is_global_watermark {
            continue;
        }
        let has_year_tok = low.split_whitespace().any(|w| {
            let c = w.trim_matches(|ch: char| !ch.is_ascii_digit());
            c.len() == 4 && (c.starts_with("19") || c.starts_with("20"))
        });
        let has_copy_year = (tr.starts_with('\u{00A9}')
            || tr.starts_with('\u{F0D3}')
            || (pgs.contains(&min_pg) && low.starts_with("copyright ")))
            && tr.chars().count() <= 260
            && has_year_tok;
        let is_lic = is_global_watermark
            || has_copy_year
            || low.contains("this work is licensed under a creative commons")
            || low.contains("creative commons attribution")
            || low.contains("authors retain copyright of their work")
            || low.contains("first publication rights granted to")
            || low.contains("all rights reserved")
            || low.contains("requests for permission to reproduce")
            || low.contains("back issues prior to volume")
            || low.contains("des copies des num\u{00E9}ros ant\u{00E9}rieurs")
            || low.contains("toll free:")
            || low.contains("to be cited as:")
            || low.contains("mode de référence:")
            || low.contains("mode de reference:");
        if is_lic {
            n.role = Some(PrimaryRole::Furniture);
        }
    }
}

/// Demotes short author-bio / affiliation blocks on the first/last 2 pages to `Furniture`.
pub(crate) fn demote_front_back_author_bios(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    const BIO_MARKERS: &[&str] = &[
        "ll.b.",
        "ll.m.",
        "j.d.",
        "b.c.l.",
        "s.j.d.",
        "ph.d.",
        "professor of law",
        "associate professor",
        "assistant professor",
        "faculty of law",
        "facult\u{00E9} de droit",
        "school of law",
    ];
    let min_pg = page_spans.iter().map(|&(p, ..)| p).min().unwrap_or(0);
    let max_pg = page_spans.iter().map(|&(p, ..)| p).max().unwrap_or(0);
    let st = ScalarText::new(&structure.text);
    for n in &mut structure.nodes {
        if !matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            || matches!(
                n.role,
                Some(
                    PrimaryRole::Furniture
                        | PrimaryRole::PageLabel
                        | PrimaryRole::LineLabel
                        | PrimaryRole::Title
                )
            )
            || n.grammar.as_deref() == Some("contents")
            || n.id.ends_with(":quote")
        {
            continue;
        }
        let pgs = node_pages(n, index, page_spans);
        if !pgs.iter().any(|&p| p <= min_pg + 1 || p + 1 >= max_pg) {
            continue;
        }
        let s = node_text_str(&st, n);
        let tr = s.trim();
        let clen = tr.chars().count();
        if !(8..=450).contains(&clen) {
            continue;
        }
        let low = tr.to_ascii_lowercase();
        if low.contains("grateful")
            || low.contains("thank")
            || low.contains("remercions")
            || low.contains("this research was supported")
        {
            continue;
        }
        let has_email = tr.split_whitespace().any(|tok| {
            !tok.contains("://")
                && tok.split_once('@').is_some_and(|(u, d)| {
                    !u.is_empty() && d.contains('.') && d.chars().any(|c| c.is_ascii_alphabetic())
                })
        });
        let is_editorial = !has_email
            && [
                "let me briefly",
                "as students of",
                "please be advised of a printing error",
                "students pursuing their",
                "in this article",
            ]
            .iter()
            .any(|kw| low.contains(kw));
        let marker_hits = BIO_MARKERS.iter().filter(|m| low.contains(**m)).count();
        if has_email || (!is_editorial && marker_hits >= 2) {
            n.role = Some(PrimaryRole::Furniture);
        }
    }
}

/// Explicit Ring 3 wrapper fingerprint for digital repository/publisher cover pages.
fn is_repository_cover_page(
    nodes: &[StructureNode],
    st: &ScalarText<'_>,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
    page: usize,
) -> bool {
    const COVER_CUES: &[&str] = &[
        "digitalcommons",
        "repository",
        "bepress",
        "ssrn",
        "downloaded from",
        "editorial board",
        "frontispiece",
        "issn ",
        "recommended citation",
        "canlii",
        "érudit",
        "erudit",
        "canada-united states",
        "schulich",
        "case western",
        "tous droits",
        "note éditoriale",
        "follow this and additional works",
        "brought to you for free",
    ];
    nodes.iter().any(|n| {
        node_pages(n, index, page_spans).contains(&page) && {
            let low = node_text_str(st, n).to_ascii_lowercase();
            COVER_CUES.iter().any(|kw| low.contains(kw))
        }
    })
}

pub(crate) fn rescue_and_merge_titles(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
    first_big_body_start: Option<usize>,
) {
    let st = ScalarText::new(&structure.text);
    let node_text_str = |n: &StructureNode| node_text_str(&st, n);
    let node_pages = |n: &StructureNode| node_pages(n, index, page_spans);
    let is_all_caps = |s: &str| {
        let words: Vec<&str> = s.split_whitespace().collect();
        let alpha = s.chars().filter(|c| c.is_alphabetic()).count();
        words.len() >= 2 && alpha >= 6 && !s.chars().any(char::is_lowercase)
    };
    let is_title_case = |s: &str| {
        const MINORS: &[&str] = &[
            "a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "with", "at", "by",
            "from", "de", "du", "des", "la", "le", "les", "et", "dans", "sur", "pour",
        ];
        let words: Vec<&str> = s.split_whitespace().collect();
        if words.len() < 2 {
            return false;
        }
        let mut major = 0usize;
        let mut cap = 0usize;
        for (wi, w) in words.iter().enumerate() {
            let lw = w
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase();
            if wi > 0 && MINORS.contains(&lw.as_str()) {
                continue;
            }
            major += 1;
            if w.trim_start_matches(|c: char| !c.is_alphanumeric())
                .chars()
                .next()
                .is_some_and(char::is_uppercase)
            {
                cap += 1;
            }
        }
        major >= 2 && cap * 10 >= major * 8
    };
    let is_non_title_boilerplate = |s: &str| -> bool {
        let lower = s.to_ascii_lowercase();
        lower.starts_with("by ")
            || lower.starts_with("par ")
            || s.ends_with(['*', '\u{2020}', '\u{2021}'])
            || lower.contains("law journal")
            || lower.contains("law review")
            || lower.contains("revue de droit")
            || lower.contains("volume ")
            || lower.contains("vol.")
            || lower.contains("issue ")
            || lower.contains("issn")
            || lower.contains("doi")
            || lower.contains("http://")
            || lower.contains("https://")
            || matches!(
                lower.as_str(),
                "introduction"
                    | "abstract"
                    | "résumé"
                    | "resumé"
                    | "resume"
                    | "sommaire"
                    | "contents"
                    | "table of contents"
                    | "table des matières"
                    | "table des matieres"
                    | "book review"
                    | "book note"
            )
    };
    let is_french_sentence_title = |s: &str| -> bool {
        let clen = s.chars().count();
        if !(12..=200).contains(&clen)
            || s.ends_with(['.', '!'])
            || s.split_whitespace().count() < 3
            || !s.trim_start().chars().next().is_some_and(char::is_uppercase)
        {
            return false;
        }
        let has_french = s.chars().any(|c| {
            matches!(
                c,
                '\u{00E9}' | '\u{00E8}' | '\u{00EA}' | '\u{00E0}' | '\u{00E2}' | '\u{00E7}'
                    | '\u{00F9}' | '\u{00FB}' | '\u{00EE}' | '\u{00F4}' | '\u{0153}'
                    | '\u{00C9}' | '\u{00C8}' | '\u{00C0}'
            )
        }) || {
            let low = s.to_ascii_lowercase();
            [" l'", " d'", " de ", " des ", " du ", " la ", " le ", " les ", " au ", " aux ", " dans "]
                .iter()
                .any(|w| low.contains(w))
        };
        has_french || s.contains(':')
    };
    let first_content_pg: usize = structure
        .nodes
        .iter()
        .filter(|n| !matches!(n.kind, NodeKind::Page | NodeKind::Section))
        .flat_map(|n| node_pages(n))
        .min()
        .unwrap_or(0);
    let title_idxs: Vec<usize> = structure
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.role == Some(PrimaryRole::Title))
        .map(|(i, _)| i)
        .collect();
    let max_title_page = title_idxs
        .iter()
        .flat_map(|&i| node_pages(&structure.nodes[i]))
        .max()
        .unwrap_or(first_content_pg);
    let all_titles_on_cover = !title_idxs.is_empty() && max_title_page == first_content_pg;
    let p0_has_body = structure.nodes.iter().any(|n| {
        matches!(n.kind, NodeKind::Prose | NodeKind::Paragraph)
            && !matches!(
                n.role,
                Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel | PrimaryRole::Title)
            )
            && node_pages(n).contains(&first_content_pg)
            && {
                let s = node_text_str(n);
                let tr = s.trim();
                let low = tr.to_ascii_lowercase();
                let is_repo_blurb = [
                    "brought to you for free",
                    "follow this and additional works",
                    "digitalcommons",
                    "bepress",
                    "repository",
                    "downloaded from",
                    "creative commons",
                    "all rights reserved",
                    "tous droits",
                    "érudit",
                ]
                .iter()
                .any(|kw| low.contains(kw));
                !is_repo_blurb && tr.chars().count() >= 180 && tr.ends_with(['.', '?', '!'])
            }
    });
    let p0_has_cover_cue = is_repository_cover_page(&structure.nodes, &st, index, page_spans, first_content_pg);
    let p0_total_chars: usize = structure
        .nodes
        .iter()
        .filter(|n| !matches!(n.kind, NodeKind::Page) && node_pages(n).contains(&first_content_pg))
        .map(|n| node_text_str(n).chars().count())
        .sum();
    if title_idxs.is_empty()
        || (all_titles_on_cover
            && !p0_has_body
            && (p0_has_cover_cue || p0_total_chars < 1400))
    {
        let min_search_p = if title_idxs.is_empty() {
            first_content_pg
        } else {
            (max_title_page + 1).min(first_content_pg + 2)
        };
        let max_search_p = if title_idxs.is_empty() {
            first_content_pg + 3
        } else {
            min_search_p + 1
        };
        let mut furn_page_counts: HashMap<String, HashSet<usize>> = HashMap::new();
        for n in &structure.nodes {
            if n.role == Some(PrimaryRole::Furniture) {
                let norm = node_text_str(n)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_ascii_lowercase();
                if norm.chars().count() >= 4 {
                    furn_page_counts.entry(norm).or_default().extend(node_pages(n));
                }
            }
        }
        let mut fallback_idx: Option<usize> = None;
        for allow_furn in [false, true] {
            if fallback_idx.is_some() {
                break;
            }
            let mut skipped_long_p0 = 0usize;
            for (ni, n) in structure.nodes.iter().enumerate() {
                if matches!(
                    n.kind,
                    NodeKind::Page | NodeKind::Footnote | NodeKind::Endnote | NodeKind::Row | NodeKind::Cell | NodeKind::Section
                ) || matches!(
                    n.role,
                    Some(PrimaryRole::PageLabel | PrimaryRole::LineLabel | PrimaryRole::Title)
                ) || (!allow_furn && n.role == Some(PrimaryRole::Furniture))
                    || n.grammar.as_deref() == Some("contents")
                    || n.id.ends_with(":quote")
                {
                    continue;
                }
                let pgs = node_pages(n);
                let Some(&pg0) = pgs.first() else {
                    continue;
                };
                if pg0 < min_search_p {
                    continue;
                }
                if pg0 > max_search_p {
                    break;
                }
                let s_owned = node_text_str(n);
                let s = s_owned.trim();
                let clen = s.chars().count();
                if !allow_furn && clen >= 180 && s.ends_with(['.', '?', '!']) {
                    if title_idxs.is_empty() && pg0 == first_content_pg && skipped_long_p0 < 2 {
                        skipped_long_p0 += 1;
                        continue;
                    }
                    break;
                }
                if allow_furn
                    && first_big_body_start.is_some_and(|b| n.range.start >= b)
                {
                    break;
                }
                if looks_like_doc_author_byline(s) {
                    if fallback_idx.is_some() {
                        break;
                    }
                    continue;
                }
                let furn_norm = s
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_ascii_lowercase();
                let repeats_as_furn = furn_page_counts
                    .get(&furn_norm)
                    .is_some_and(|ps| ps.len() >= 2);
                let furn_clean_ok = !allow_furn
                    || (!s.contains(" | ")
                        && !s.starts_with(|c: char| c.is_ascii_digit())
                        && !s.ends_with(|c: char| c.is_ascii_digit()));
                let allow_caps_furn_title = allow_furn
                    && pg0 == first_content_pg
                    && pgs.len() == 1
                    && title_idxs.is_empty()
                    && ((is_all_caps(s) && s.split_whitespace().count() >= 2)
                        || (!repeats_as_furn
                            && (is_title_case(s) || is_french_sentence_title(s))));
                let low_s = s.to_ascii_lowercase();
                let is_single_caps_fm = title_idxs.is_empty()
                    && pg0 <= first_content_pg + 1
                    && !allow_furn
                    && matches!(
                        low_s.as_str(),
                        "preface" | "foreword" | "greetings" | "introduction"
                    )
                    && !s.chars().any(char::is_lowercase);
                let is_chapter_fm = title_idxs.is_empty()
                    && pg0 <= first_content_pg + 1
                    && !allow_furn
                    && (low_s.starts_with("chapter ") || low_s.starts_with("chapitre "))
                    && clen <= 40;
                let len_max = if title_idxs.is_empty() { 350 } else { 200 };
                let lines_max = if title_idxs.is_empty() { 8 } else { 4 };
                if matches!(
                    n.kind,
                    NodeKind::Prose | NodeKind::Paragraph | NodeKind::Heading
                ) && (((6..=len_max).contains(&clen)
                    && s.lines().count() <= lines_max
                    && (!s.ends_with(['.', '!']) || (title_idxs.is_empty() && clen > 200))
                    && !is_non_title_boilerplate(s)
                    && (!is_running_head(s) || allow_caps_furn_title)
                    && furn_clean_ok
                    && (is_all_caps(s) || is_title_case(s) || is_french_sentence_title(s)))
                    || is_single_caps_fm
                    || is_chapter_fm)
                {
                    fallback_idx = Some(ni);
                    break;
                }
            }
        }
        if let Some(fi) = fallback_idx {
            let n = &mut structure.nodes[fi];
            n.role = Some(PrimaryRole::Title);
            if n.kind == NodeKind::Heading {
                n.kind = NodeKind::Prose;
                n.level = None;
                n.heading_range = None;
            }
            if all_titles_on_cover {
                for &ti in &title_idxs {
                    if node_text_str(&structure.nodes[ti]).trim().to_ascii_lowercase() != node_text_str(&structure.nodes[fi]).trim().to_ascii_lowercase() {
                        structure.nodes[ti].role = Some(PrimaryRole::Furniture);
                    }
                }
            }
        }
    }
    let target_title_pages: Vec<usize> = {
        let mut ps: Vec<usize> = structure
            .nodes
            .iter()
            .filter(|n| n.role == Some(PrimaryRole::Title))
            .flat_map(|n| node_pages(n))
            .collect();
        ps.sort_unstable();
        ps.dedup();
        if ps.is_empty() {
            vec![first_content_pg]
        } else {
            ps
        }
    };
    let vis_title: Vec<usize> = structure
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
    loop {
        let mut changed = false;
        for (vi, &ni) in vis_title.iter().enumerate() {
            let n = &structure.nodes[ni];
            if n.kind != NodeKind::Prose
                || !matches!(n.role, None | Some(PrimaryRole::Text))
                || n.grammar.as_deref() == Some("contents")
            {
                continue;
            }
            let pgs = node_pages(n);
            let Some(&pg0) = pgs.first() else {
                continue;
            };
            if pgs.len() != 1 || !target_title_pages.contains(&pg0) {
                continue;
            }
            let s_owned = node_text_str(n);
            let s = s_owned.trim();
            let clen = s.chars().count();
            let is_case_line = s.contains(" V. ") || s.contains(" v. ") || s.ends_with("LTD.");
            if !(4..=200).contains(&clen)
                || s.lines().count() > 4
                || (s.ends_with(['.', '!']) && !is_case_line)
                || (looks_like_doc_author_byline(s) && !is_case_line)
                || is_non_title_boilerplate(s)
            {
                continue;
            }
            let adj_title = vi
                .checked_sub(1)
                .and_then(|pi| {
                    let pn = &structure.nodes[vis_title[pi]];
                    (pn.role == Some(PrimaryRole::Title)).then_some(pn)
                })
                .or_else(|| {
                    vis_title.get(vi + 1).and_then(|&n_idx| {
                        let nn = &structure.nodes[n_idx];
                        (nn.role == Some(PrimaryRole::Title)).then_some(nn)
                    })
                });
            let Some(tnode) = adj_title else {
                continue;
            };
            let t_owned = node_text_str(tnode);
            let t_txt = t_owned.trim();
            let last_up = s
                .split_whitespace()
                .next_back()
                .unwrap_or("")
                .to_ascii_uppercase();
            let dangling = s.ends_with([':', ',', '-', '\u{2013}', '\u{2014}'])
                || matches!(last_up.as_str(), "AND" | "OF" | "THE" | "IN" | "FOR" | "TO");
            let same_case = (is_all_caps(s) && is_all_caps(t_txt))
                || (is_title_case(s) && is_title_case(t_txt));
            if dangling || same_case {
                structure.nodes[ni].role = Some(PrimaryRole::Title);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Merge consecutive single-page PrimaryRole::Title fragments when <= 250 chars total so
    // split titles become one clean Title instead of counting toward excessive_titles.
    let (parent_ids, quote_overlay_bases) = collect_node_relations(&structure.nodes);
    let mut title_drop = vec![false; structure.nodes.len()];
    let mut prev_title_i: Option<usize> = None;
    for (vi, &ni) in vis_title.iter().enumerate() {
        let is_t = structure.nodes[ni].kind == NodeKind::Prose
            && structure.nodes[ni].role == Some(PrimaryRole::Title)
            && !parent_ids.contains(&structure.nodes[ni].id)
            && !quote_overlay_bases.contains(&structure.nodes[ni].id);
        if !is_t {
            prev_title_i = None;
            continue;
        }
        if let Some(pi) = prev_title_i {
            if vi > 0 && vis_title[vi - 1] == pi {
                let pa = node_pages(&structure.nodes[pi]);
                let pb = node_pages(&structure.nodes[ni]);
                let combined_len = node_text_str(&structure.nodes[pi]).trim().chars().count()
                    + 1
                    + node_text_str(&structure.nodes[ni]).trim().chars().count();
                if pa.len() == 1 && pa == pb && combined_len <= 250 {
                    let (b_range, b_ranges, b_lines) = {
                        let b = &structure.nodes[ni];
                        (b.range.clone(), b.ranges.clone(), b.line_ids.clone())
                    };
                    let a = &mut structure.nodes[pi];
                    if a.ranges.is_empty() && a.range.end > a.range.start {
                        a.ranges.push(a.range.clone());
                    }
                    if !b_ranges.is_empty() {
                        a.ranges.extend(b_ranges);
                    } else if b_range.end > b_range.start {
                        a.ranges.push(b_range.clone());
                    }
                    if b_range.end > b_range.start {
                        a.range.start = a.range.start.min(b_range.start);
                        a.range.end = a.range.end.max(b_range.end);
                    }
                    a.line_ids.extend(b_lines);
                    title_drop[ni] = true;
                    continue;
                }
            }
        }
        prev_title_i = Some(ni);
    }
    if title_drop.iter().any(|&d| d) {
        let mut di = 0usize;
        structure.nodes.retain(|_| {
            let keep = !title_drop[di];
            di += 1;
            keep
        });
    }
    detach_trailing_drop_cap_from_titles(structure, index, page_spans);
    merge_standalone_drop_caps(structure, index, page_spans);
}

/// Merges standalone single-uppercase-letter drop-cap `Prose` nodes into the immediately following
/// lowercase-initial body `Prose` node on the same page.
fn merge_standalone_drop_caps(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let st = ScalarText::new(&structure.text);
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
    let mut drop_ids: HashSet<String> = HashSet::new();
    for pair in vis.windows(2) {
        let (ci, pi) = (pair[0], pair[1]);
        let (c, p) = (&structure.nodes[ci], &structure.nodes[pi]);
        if !matches!(c.kind, NodeKind::Prose | NodeKind::Paragraph)
            || matches!(c.role, Some(PrimaryRole::Title))
            || c.grammar.as_deref() == Some("contents")
            || !matches!(p.kind, NodeKind::Prose | NodeKind::Paragraph)
            || matches!(p.role, Some(PrimaryRole::Title))
            || c.line_ids.len() != 1
        {
            continue;
        }
        let c_pgs = node_pages(c, index, page_spans);
        let p_pgs = node_pages(p, index, page_spans);
        if c_pgs.is_empty() || c_pgs.first() != p_pgs.first() {
            continue;
        }
        let c_txt = node_text_str(&st, c);
        let ct = c_txt.trim();
        if ct.chars().count() != 1 || !ct.chars().next().is_some_and(|ch| ch.is_ascii_uppercase()) {
            continue;
        }
        let p_txt = node_text_str(&st, p);
        if !p_txt.trim_start().chars().next().is_some_and(char::is_lowercase) {
            continue;
        }
        let Some(cap_lid) = c.line_ids.first().cloned() else { continue };
        let Some(cap_frag) = index.line(&cap_lid) else { continue };
        let cap_range = cap_frag.range;
        let cap_id = c.id.clone();
        let p_mut = &mut structure.nodes[pi];
        let p_first_start = if p_mut.ranges.is_empty() {
            p_mut.range.start
        } else {
            p_mut.ranges[0].start
        };
        p_mut.line_ids.insert(0, cap_lid);
        if p_mut.ranges.is_empty() && p_mut.range.end > p_mut.range.start {
            p_mut.ranges.push(p_mut.range.clone());
        }
        p_mut.ranges.insert(0, cap_range);
        p_mut.range.start = p_mut.range.start.min(cap_range.start);
        structure.joins.push(legal_structure_model::SourceJoin {
            from: cap_range.start,
            to: p_first_start,
            separator: String::new(),
        });
        drop_ids.insert(cap_id);
    }
    if !drop_ids.is_empty() {
        structure.nodes.retain(|n| !drop_ids.contains(&n.id));
    }
}

/// Detaches a single uppercase drop-cap letter accidentally merged onto the end of a `PrimaryRole::Title`
/// node when the immediately following body `Prose` node on the same page begins with a lowercase letter.
fn detach_trailing_drop_cap_from_titles(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let st = ScalarText::new(&structure.text);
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
    for pair in vis.windows(2) {
        let (ti, pi) = (pair[0], pair[1]);
        let (t, p) = (&structure.nodes[ti], &structure.nodes[pi]);
        if t.role != Some(PrimaryRole::Title)
            || !matches!(p.kind, NodeKind::Prose | NodeKind::Paragraph)
            || t.line_ids.len() < 2
        {
            continue;
        }
        let t_pgs = node_pages(t, index, page_spans);
        let p_pgs = node_pages(p, index, page_spans);
        if t_pgs.is_empty() || t_pgs != p_pgs {
            continue;
        }
        let p_txt = node_text_str(&st, p);
        let p_tr = p_txt.trim_start();
        if !p_tr.chars().next().is_some_and(char::is_lowercase) {
            continue;
        }
        let Some(last_lid) = t.line_ids.last() else { continue };
        let Some(last_frag) = index.line(last_lid) else { continue };
        let last_txt = st.slice_utf16(last_frag.range.start..last_frag.range.end).unwrap_or("");
        let lt = last_txt.trim();
        if lt.chars().count() == 1 && lt.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            let cap_range = last_frag.range;
            let t_mut = &mut structure.nodes[ti];
            let lid_moved = t_mut.line_ids.pop().unwrap();
            if !t_mut.ranges.is_empty() {
                t_mut.ranges.retain(|r| r.start < cap_range.start);
            }
            if let Some(last_r) = t_mut.ranges.last() {
                t_mut.range.end = last_r.end;
            } else {
                t_mut.range.end = t_mut.range.end.min(cap_range.start);
            }
            let p_mut = &mut structure.nodes[pi];
            let p_first_start = if p_mut.ranges.is_empty() {
                p_mut.range.start
            } else {
                p_mut.ranges[0].start
            };
            p_mut.line_ids.insert(0, lid_moved);
            if p_mut.ranges.is_empty() && p_mut.range.end > p_mut.range.start {
                p_mut.ranges.push(p_mut.range.clone());
            }
            p_mut.ranges.insert(0, cap_range);
            p_mut.range.start = p_mut.range.start.min(cap_range.start);
            structure.joins.push(legal_structure_model::SourceJoin {
                from: cap_range.start,
                to: p_first_start,
                separator: String::new(),
            });
        }
    }
}
