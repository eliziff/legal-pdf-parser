//! Table of contents detection and `contents` grammar tagging on early document pages.

use crate::post_passes::{heading_text_str, node_pages, node_text_str};
use crate::text::text_index::PdfTextIndex;
use legal_structure_model::{DocumentStructure, NodeKind, PrimaryRole, ScalarText, StructureNode};
use std::collections::{HashMap, HashSet};

pub(crate) fn tag_toc_blocks(
    structure: &mut DocumentStructure,
    index: &PdfTextIndex,
    page_spans: &[(usize, usize, usize)],
) {
    let st = ScalarText::new(&structure.text);
    let node_text_str = |n: &StructureNode| node_text_str(&st, n);
    let heading_text_str = |n: &StructureNode| heading_text_str(&st, n);
    let node_pages = |n: &StructureNode| node_pages(n, index, page_spans);
    let is_toc_dot_line = |line: &str| -> bool {
        let trimmed = line.trim();
        let Some(leader_pos) = trimmed
            .find(".....")
            .or_else(|| trimmed.find("\u{2026}\u{2026}"))
            .or_else(|| trimmed.find(". . . ."))
        else {
            return false;
        };
        let prefix_alpha = trimmed[..leader_pos]
            .chars()
            .filter(|c| c.is_alphabetic())
            .count();
        if prefix_alpha < 3 {
            return false;
        }
        let stripped_end =
            trimmed.trim_end_matches(|c: char| matches!(c, ',' | ';' | ')' | '.'));
        let tail = stripped_end
            .rsplit(|c: char| c.is_whitespace() || matches!(c, '.' | '\u{2026}'))
            .next()
            .unwrap_or("");
        let is_vol_page = tail.split_once(':').is_some_and(|(v, p)| {
            (1..=3).contains(&v.len())
                && (1..=4).contains(&p.len())
                && v.bytes().all(|b| b.is_ascii_digit())
                && p.bytes().all(|b| b.is_ascii_digit())
        });
        let is_supp = (2..=4).contains(&tail.len())
            && matches!(tail.as_bytes().first(), Some(b'S' | b's' | b'A' | b'a'))
            && tail[1..].bytes().all(|b| b.is_ascii_digit());
        let is_num = (1..=4).contains(&tail.len())
            && tail.bytes().all(|b| b.is_ascii_digit())
            && tail.parse::<usize>().is_ok_and(|n| (1..=3000).contains(&n));
        let is_page_list = tail
            .split(',')
            .all(|seg| {
                let s = seg.trim();
                !s.is_empty()
                    && (1..=4).contains(&s.len())
                    && s.bytes().all(|b| b.is_ascii_digit())
                    && s.parse::<usize>().is_ok_and(|n| (1..=3000).contains(&n))
            });
        let is_roman = !tail.is_empty()
            && tail.len() <= 7
            && tail.bytes().all(|b| {
                matches!(
                    b.to_ascii_lowercase(),
                    b'i' | b'v' | b'x' | b'l' | b'c' | b'd' | b'm'
                )
            });
        !tail.is_empty() && (is_num || is_page_list || is_vol_page || is_supp || is_roman)
    };
    let is_toc_hdr = |s: &str| -> bool {
        s.lines().any(|l| {
            matches!(
                l.trim().to_ascii_lowercase().as_str(),
                "table of contents"
                    | "table des matières"
                    | "table des matieres"
                    | "contents"
                    | "sommaire"
                    | "contents/sommaire"
            )
        })
    };
    let max_doc_page = page_spans.iter().map(|&(p, ..)| p).max().unwrap_or(0);
    let mut early_toc_hits: Vec<usize> = Vec::new();
    let mut later_dot_hits: Vec<(usize, usize)> = Vec::new();
    let mut early_toc_line_count = 0usize;
    let mut back_toc_hits: Vec<usize> = Vec::new();
    let mut back_toc_line_count = 0usize;
    for (ni, n) in structure.nodes.iter().enumerate() {
        if !matches!(
            n.kind,
            NodeKind::Prose | NodeKind::Paragraph | NodeKind::ListItem
        ) || n.role == Some(PrimaryRole::Furniture)
        {
            continue;
        }
        let pgs = node_pages(n);
        let txt = node_text_str(n);
        let hits = txt.lines().filter(|l| is_toc_dot_line(l)).count();
        if hits == 0 {
            continue;
        }
        if pgs.first().is_some_and(|&p| p <= 3) {
            early_toc_line_count += hits;
            early_toc_hits.push(ni);
        } else {
            if let Some(&p0) = pgs.first() {
                later_dot_hits.push((ni, p0));
            }
            if max_doc_page >= 4 && pgs.first().is_some_and(|&p| p + 2 >= max_doc_page) {
                back_toc_line_count += hits;
                back_toc_hits.push(ni);
            }
        }
    }
    if back_toc_line_count >= 3 {
        for ni in back_toc_hits {
            structure.nodes[ni].grammar = Some("contents".to_owned());
        }
    }
    if early_toc_line_count >= 3 {
        let mut prev_toc_pg = early_toc_hits
            .iter()
            .filter_map(|&ni| node_pages(&structure.nodes[ni]).into_iter().max())
            .max()
            .unwrap_or(3);
        let mut hit_set: HashSet<usize> = early_toc_hits.iter().copied().collect();
        for ni in early_toc_hits {
            structure.nodes[ni].grammar = Some("contents".to_owned());
        }
        for (ni, p0) in later_dot_hits {
            if p0 <= prev_toc_pg + 2 {
                structure.nodes[ni].grammar = Some("contents".to_owned());
                hit_set.insert(ni);
                prev_toc_pg = prev_toc_pg.max(p0);
            }
        }
        let vis_toc: Vec<usize> = structure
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
        for w in vis_toc.windows(2) {
            let (prev_i, cur_i) = (w[0], w[1]);
            if hit_set.contains(&cur_i) {
                let prev = &mut structure.nodes[prev_i];
                let pgs = node_pages(prev);
                if pgs.first().is_some_and(|&p| p <= 3) && is_toc_hdr(&node_text_str(prev)) {
                    if prev.kind == NodeKind::Heading {
                        prev.kind = NodeKind::Prose;
                        prev.level = None;
                        prev.heading_range = None;
                    }
                    prev.grammar = Some("contents".to_owned());
                }
            }
        }
    } else {
        // 2b. Tag early (p <= 3) non-dot-leader TOC blocks following a TOC header or clustered with trailing page numbers.
        let is_toc_trailing_num_line = |line: &str| -> bool {
            let tr = line.trim();
            let clen = tr.chars().count();
            if !(6..=180).contains(&clen) || tr.ends_with(['.', '?', '!', ':', ';']) {
                return false;
            }
            let tokens: Vec<&str> = tr.split_whitespace().collect();
            if tokens.len() < 2 {
                return false;
            }
            let tail = tokens[tokens.len() - 1].trim_end_matches([',', ';', ')']);
            if tail.is_empty() {
                return false;
            }
            let prefix_alpha: usize = tokens[..tokens.len() - 1]
                .iter()
                .flat_map(|t| t.chars())
                .filter(|c| c.is_alphabetic())
                .count();
            if prefix_alpha < 3 {
                return false;
            }
            let is_page_num = (1..=4).contains(&tail.len())
                && tail.bytes().all(|b| b.is_ascii_digit())
                && tail.parse::<usize>().is_ok_and(|n| (1..=1949).contains(&n));
            let is_roman = (1..=6).contains(&tail.len())
                && tail.bytes().all(|b| {
                    matches!(
                        b.to_ascii_lowercase(),
                        b'i' | b'v' | b'x' | b'l' | b'c' | b'd' | b'm'
                    )
                });
            is_page_num || is_roman
        };
        let vis_toc2: Vec<usize> = structure
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                !matches!(
                    n.kind,
                    NodeKind::Page
                        | NodeKind::Footnote
                        | NodeKind::Endnote
                        | NodeKind::Row
                        | NodeKind::Cell
                        | NodeKind::Section
                ) && !matches!(
                    n.role,
                    Some(PrimaryRole::Furniture | PrimaryRole::PageLabel | PrimaryRole::LineLabel)
                ) && !n.id.ends_with(":quote")
            })
            .map(|(i, _)| i)
            .collect();
        let hdr_pos = vis_toc2.iter().position(|&ni| {
            let n = &structure.nodes[ni];
            node_pages(n).first().is_some_and(|&p| p <= 3) && is_toc_hdr(&node_text_str(n))
        });
        if let Some(hp) = hdr_pos {
            let hdr_pg = node_pages(&structure.nodes[vis_toc2[hp]])
                .first()
                .copied()
                .unwrap_or(0);
            let mut candidates = vec![vis_toc2[hp]];
            let mut leading_non_num: Vec<usize> = Vec::new();
            let mut saw_first_num = false;
            let mut entry_count = 0usize;
            for &ni in &vis_toc2[hp + 1..] {
                let n = &structure.nodes[ni];
                let pg = node_pages(n).first().copied().unwrap_or(usize::MAX);
                if pg > hdr_pg + 1 || pg > 3 {
                    break;
                }
                let txt = node_text_str(n);
                let tr = txt.trim();
                if tr.chars().count() >= 260 && tr.ends_with(['.', '?', '!']) {
                    break;
                }
                if is_toc_hdr(tr) {
                    candidates.push(ni);
                    continue;
                }
                if tr.lines().any(is_toc_trailing_num_line) {
                    saw_first_num = true;
                    entry_count += tr.lines().count().max(1);
                    candidates.push(ni);
                } else if tr.chars().count() <= 140
                    && n.role != Some(PrimaryRole::Title)
                    && !tr.ends_with(['.', '?', '!'])
                {
                    if saw_first_num {
                        entry_count += tr.lines().count().max(1);
                        candidates.push(ni);
                    } else {
                        // Do not sweep repeating article titles/authors printed immediately below TABLE DES MATIÈRES
                        // before the first numbered TOC entry.
                        leading_non_num.push(ni);
                        if leading_non_num.len() > 3 {
                            break;
                        }
                    }
                } else {
                    break;
                }
            }
            if entry_count >= 3 {
                for ni in candidates {
                    let n = &mut structure.nodes[ni];
                    if n.kind == NodeKind::Heading {
                        n.kind = NodeKind::Prose;
                        n.level = None;
                        n.heading_range = None;
                    }
                    n.grammar = Some("contents".to_owned());
                }
            }
        } else {
            let mut toc_cluster: Vec<usize> = Vec::new();
            let mut toc_lines = 0usize;
            for &ni in &vis_toc2 {
                let n = &structure.nodes[ni];
                if !node_pages(n).first().is_some_and(|&p| p <= 3) {
                    continue;
                }
                if !matches!(
                    n.kind,
                    NodeKind::Prose | NodeKind::Paragraph | NodeKind::ListItem | NodeKind::Heading
                ) || n.role == Some(PrimaryRole::Title)
                {
                    continue;
                }
                let txt = node_text_str(n);
                let hits = txt.lines().filter(|l| is_toc_trailing_num_line(l)).count();
                if hits > 0 {
                    toc_lines += hits;
                    toc_cluster.push(ni);
                }
            }
            if toc_lines >= 4 {
                for ni in toc_cluster {
                    let n = &mut structure.nodes[ni];
                    if n.kind == NodeKind::Heading {
                        n.kind = NodeKind::Prose;
                        n.level = None;
                        n.heading_range = None;
                    }
                    n.grammar = Some("contents".to_owned());
                }
            } else {
                let mut later_head_max_pg: HashMap<String, usize> = HashMap::new();
                for &ni in &vis_toc2 {
                    let n = &structure.nodes[ni];
                    if n.kind == NodeKind::Heading {
                        let hn = heading_text_str(n)
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ")
                            .to_ascii_lowercase();
                        if hn.chars().count() >= 4 {
                            if let Some(&mp) = node_pages(n).iter().max() {
                                later_head_max_pg
                                    .entry(hn)
                                    .and_modify(|p| *p = (*p).max(mp))
                                    .or_insert(mp);
                            }
                        }
                    }
                }
                let mut unpag_cands: Vec<usize> = Vec::new();
                let mut unpag_hits = 0usize;
                let mut saw_hdr: Option<usize> = None;
                for (vi, &ni) in vis_toc2.iter().enumerate() {
                    let n = &structure.nodes[ni];
                    let Some(&pg0) = node_pages(n).first() else {
                        continue;
                    };
                    if pg0 > 3 {
                        break;
                    }
                    let txt_owned = if n.kind == NodeKind::Heading {
                        heading_text_str(n)
                    } else {
                        node_text_str(n)
                    };
                    let tr = txt_owned.trim();
                    if tr.chars().count() >= 220 {
                        if unpag_hits >= 3 {
                            // Never swallow the real body Introduction heading sitting right before the first body paragraph.
                            if let Some(&last_c) = unpag_cands.last() {
                                let last_tr = node_text_str(&structure.nodes[last_c]);
                                let last_low = last_tr.trim().to_ascii_lowercase();
                                if structure.nodes[last_c].kind == NodeKind::Heading
                                    && (last_low == "introduction"
                                        || last_low.ends_with(". introduction"))
                                    && !unpag_cands[..unpag_cands.len() - 1].is_empty()
                                {
                                    unpag_cands.pop();
                                }
                            }
                            break;
                        }
                        unpag_cands.clear();
                        unpag_hits = 0;
                        saw_hdr = None;
                        continue;
                    }
                    if is_toc_hdr(tr) {
                        saw_hdr = Some(ni);
                        unpag_cands.push(ni);
                        continue;
                    }
                    let next_is_long_body = vis_toc2.get(vi + 1).is_some_and(|&nxi| {
                        node_text_str(&structure.nodes[nxi]).trim().chars().count() >= 220
                    });
                    if matches!(
                        n.kind,
                        NodeKind::Prose | NodeKind::Paragraph | NodeKind::ListItem | NodeKind::Heading
                    ) && (n.role != Some(PrimaryRole::Title)
                        || (unpag_hits > 0
                            && tr.split_whitespace().count() <= 3
                            && matches!(tr.to_ascii_lowercase().as_str(), "conclusion" | "introduction")))
                    {
                        let nh = tr
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ")
                            .to_ascii_lowercase();
                        let matches_later =
                            later_head_max_pg.get(&nh).is_some_and(|&mp| mp > pg0);
                        if matches_later && !next_is_long_body {
                            unpag_hits += 1;
                            unpag_cands.push(ni);
                        } else if unpag_hits > 0
                            && n.kind == NodeKind::Heading
                            && tr.chars().count() <= 120
                            && !next_is_long_body
                        {
                            unpag_cands.push(ni);
                        } else if unpag_hits >= 3
                            && !tr.ends_with(['.', '?', '!'])
                            && tr.chars().count() <= 120
                            && !next_is_long_body
                        {
                            unpag_cands.push(ni);
                        } else if next_is_long_body && unpag_hits >= 3 {
                            break;
                        }
                    }
                }
                if unpag_hits >= 3 || (saw_hdr.is_some() && unpag_hits >= 2) {
                    for ni in unpag_cands {
                        let n = &mut structure.nodes[ni];
                        if n.kind == NodeKind::Heading {
                            n.kind = NodeKind::Prose;
                            n.level = None;
                            n.heading_range = None;
                        }
                        n.role = None;
                        n.grammar = Some("contents".to_owned());
                    }
                }
            }
        }
    }
    let contents_pages: HashSet<usize> = structure
        .nodes
        .iter()
        .filter(|n| n.grammar.as_deref() == Some("contents"))
        .flat_map(|n| node_pages(n))
        .collect();
    if !contents_pages.is_empty() {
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
        for n in &mut structure.nodes {
            if n.role != Some(PrimaryRole::Furniture) || n.grammar.as_deref() == Some("contents") {
                continue;
            }
            let pgs = node_pages(n);
            let Some(&pg0) = pgs.first() else { continue };
            if pgs.len() != 1 || !contents_pages.contains(&pg0) {
                continue;
            }
            let txt = node_text_str(n);
            let tr = txt.trim();
            let norm = tr
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            let repeats_elsewhere = furn_page_counts
                .get(&norm)
                .is_some_and(|ps| ps.len() >= 2);
            if repeats_elsewhere {
                continue;
            }
            let looks_roman_entry = tr
                .split_whitespace()
                .next()
                .and_then(|tok| tok.strip_suffix('.'))
                .is_some_and(|core| legal_structure_model::headings::is_ascii_roman(core, true));
            if matches!(norm.as_str(), "introduction" | "conclusion") || looks_roman_entry {
                n.role = None;
                if n.kind == NodeKind::Heading {
                    n.kind = NodeKind::Prose;
                    n.level = None;
                    n.heading_range = None;
                }
                n.grammar = Some("contents".to_owned());
            }
        }
    }

    let vis_sandwich: Vec<usize> = structure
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
    let mut sandwich_tag: Vec<usize> = Vec::new();
    for (vi, &ni) in vis_sandwich.iter().enumerate() {
        let curr = &structure.nodes[ni];
        let Some(&pg0) = node_pages(curr).first() else {
            continue;
        };
        let on_contents_pg = contents_pages.contains(&pg0);
        if curr.grammar.as_deref() == Some("contents")
            || curr.grammar.as_deref() == Some("epigraph")
            || !matches!(curr.kind, NodeKind::Prose | NodeKind::Paragraph)
            || curr.role == Some(PrimaryRole::Title)
            || !(pg0 <= 3 || on_contents_pg)
            || node_text_str(curr).trim().chars().count() > 120
        {
            continue;
        }
        let max_dist = 2usize;
        let prev_is_c = (1..=max_dist)
            .filter_map(|back| vi.checked_sub(back))
            .any(|pi| {
                let pn = &structure.nodes[vis_sandwich[pi]];
                pn.grammar.as_deref() == Some("contents")
                    && (!on_contents_pg || node_pages(pn).contains(&pg0))
            });
        let next_is_c = (1..=max_dist)
            .filter_map(|fwd| vis_sandwich.get(vi + fwd))
            .any(|&nxi| {
                let nn = &structure.nodes[nxi];
                nn.grammar.as_deref() == Some("contents")
                    && (!on_contents_pg || node_pages(nn).contains(&pg0))
            });
        if prev_is_c && next_is_c {
            sandwich_tag.push(ni);
        }
    }
    for ni in sandwich_tag {
        let n = &mut structure.nodes[ni];
        n.role = None;
        n.grammar = Some("contents".to_owned());
    }

    // Demote any `contents` node whose text matches repeating `Furniture` across >= 2 other pages.
    let mut all_furn_pages: HashMap<String, HashSet<usize>> = HashMap::new();
    for n in &structure.nodes {
        if n.role == Some(PrimaryRole::Furniture) {
            let norm = node_text_str(n)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            if norm.chars().count() >= 4 {
                all_furn_pages.entry(norm).or_default().extend(node_pages(n));
            }
        }
    }
    if !all_furn_pages.is_empty() {
        for n in &mut structure.nodes {
            if n.grammar.as_deref() != Some("contents") {
                continue;
            }
            let txt_owned = node_text_str(n);
            let tr = txt_owned.trim();
            let norm = tr
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            if legal_structure_model::headings::classify_heading_series(tr).is_some()
                || matches!(
                    norm.as_str(),
                    "introduction" | "conclusion" | "concluding remarks"
                )
            {
                continue;
            }
            let pgs = node_pages(n);
            let is_repeat_furn = all_furn_pages
                .get(&norm)
                .is_some_and(|fp| fp.iter().filter(|p| !pgs.contains(p)).count() >= 2);
            if is_repeat_furn {
                n.grammar = None;
                n.role = Some(PrimaryRole::Furniture);
            }
        }
    }
}
