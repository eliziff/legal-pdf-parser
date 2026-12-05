//! A PDF's extraction, whole: its pages' text and geometry by pdf-inspector, its page labels, outline
//! and tagged structure roles, assembled into the extracted document, which recognition reads after (`recognize_pdf`).

use crate as processor;
use crate::ExtractedPdf;
use legal_pdf_core::{profile, Result};
#[cfg(feature = "full")]
use std::collections::HashMap;

#[cfg(feature = "full")]
pub fn extract_pdf(bytes: &[u8]) -> Result<ExtractedPdf> {
    extract_pdf_pages(bytes, None, None, None)
}

#[cfg(feature = "full")]
pub fn extract_pdf_pages(
    bytes: &[u8],
    pages: Option<&[usize]>,
    target_locators: Option<&[String]>,
    target_instrument: Option<&str>,
) -> Result<ExtractedPdf> {
    let document = profile::measure("extract.load_document", || processor::load_extraction_document(bytes))?;
    let page_geometries = profile::measure("extract.page_geometry", || processor::page_geometries(&document));
    let embedded_page_labels = if pages.is_some() { Vec::new() } else { processor::embedded_page_labels(&document, page_geometries.len()) };
    let para_only = target_locators.is_some_and(|l| !l.is_empty() && l.iter().all(|s| s.starts_with("para:")));
    let outline = if pages.is_some() || para_only { Vec::new() } else { processor::embedded_outline(&document) };
    let targeted = if pages.is_some() {
        None
    } else {
        target_locators.and_then(|locators| {
            if locators.iter().all(|l| l.starts_with("para:")) {
                paragraph_target_pages(&document, page_geometries.len(), locators)
            } else {
                let by_outline = outline_target_pages(&outline, page_geometries.len(), locators, target_instrument);
                if by_outline.as_ref().is_some_and(|p| p.len() <= 24) {
                    by_outline
                } else {
                    section_target_pages(&document, page_geometries.len(), locators).or(by_outline)
                }
            }
        })
    };
    let subset = pages.or(targeted.as_deref());
    let selected = subset.map(|indices| {
        indices
            .iter()
            .filter_map(|&idx| u32::try_from(idx + 1).ok())
            .collect::<std::collections::HashSet<u32>>()
    });
    let ((items, rects, lines, painted_rules), detection) =
        profile::measure("extract.fidelity", || pdf_inspector::extract_fidelity_from_doc(&document, selected.as_ref()))
            .map_err(processor::pdf::unreadable)?;
    // Keep direct inline roles and enclosing heading/list-item roles as separate evidence; skip whole-document tag trees on targeted subset parses.
    let (roles, block_roles) = if subset.is_some() {
        (HashMap::new(), HashMap::new())
    } else {
        pdf_inspector::structure_tree::StructTree::from_doc(&document)
            .map(|tree| {
                use pdf_inspector::structure_tree::StructRole;
                let page_numbers = page_geometries.iter().map(|(&number, &(id, _))| (id, number)).collect::<HashMap<_, _>>();
                let mut roles = HashMap::<(usize, i64), StructRole>::new();
                let mut blocks = HashMap::<_, (Option<StructRole>, Option<&'static str>)>::new();
                let mut stack = Vec::<(Option<StructRole>, Option<&'static str>)>::new();
                for element in tree.flatten() {
                    stack.truncate(element.depth);
                    let inline = matches!(element.role, StructRole::Span | StructRole::Link | StructRole::Annot | StructRole::NonStruct);
                    let heading = if legal_pdf_core::is_heading_role(element.role.name()) {
                        Some(element.role.clone())
                    } else if inline {
                        stack.last().and_then(|prior| prior.0.clone())
                    } else {
                        None
                    };
                    let list = if element.role == StructRole::LI {
                        Some("LI")
                    } else if inline || matches!(element.role, StructRole::Lbl | StructRole::LBody | StructRole::P | StructRole::Div) {
                        stack.last().and_then(|prior| prior.1)
                    } else {
                        None
                    };
                    for content in element.content_refs {
                        if let Some(&page) = content.page_id.and_then(|id| page_numbers.get(&id)) {
                            let key = (page.saturating_sub(1) as usize, content.mcid);
                            roles.entry(key).or_insert_with(|| element.role.clone());
                            blocks
                                .entry(key)
                                .and_modify(|prior| {
                                    if prior.0 != heading {
                                        prior.0 = None;
                                    }
                                    if prior.1 != list {
                                        prior.1 = None;
                                    }
                                })
                                .or_insert_with(|| (heading.clone(), list));
                        }
                    }
                    stack.push((heading, list));
                }
                (roles, blocks)
            })
            .unwrap_or_default()
    };
    drop(document);
    drop(lines);
    let mut extracted =
        profile::measure("extract.assemble", || processor::assemble_pdf(&page_geometries, items, painted_rules, detection))?;
    processor::add_rect_regions(&mut extracted.pages, &page_geometries, &rects);
    extracted.metadata.embedded_page_labels = embedded_page_labels;
    extracted.outline = outline;
    for page in &mut extracted.pages {
        let block = |span: &legal_pdf_core::model::Span| span.mcid.and_then(|mcid| block_roles.get(&(page.index, mcid)));
        for line in &mut page.lines {
            for span in &mut line.spans {
                span.structure_role = span.mcid.and_then(|mcid| {
                    let key = (page.index, mcid);
                    let role = roles.get(&key)?.name();
                    // Conflicting enclosing claims cannot reappear through the direct role.
                    let valid = if legal_pdf_core::is_heading_role(role) {
                        block_roles.get(&key).and_then(|roles| roles.0.as_ref().map(|r| r.name())) == Some(role)
                    } else {
                        role != "LI" || block_roles.get(&key).and_then(|roles| roles.1) == Some("LI")
                    };
                    valid.then(|| role.to_owned())
                });
            }
            if let Some(role) = legal_pdf_core::tagged_heading(line, |span| block(span).and_then(|roles| roles.0.as_ref().map(|r| r.name()))) {
                line.source_tag = role.to_owned();
            } else if legal_pdf_core::tagged_line_role(line, |span| block(span).and_then(|roles| roles.1)).is_some() {
                line.source_tag = "LI".to_owned();
            }
        }
    }
    Ok(extracted)
}

/// Fast text-and-OCR extraction for triage/dedup: skips structure tree, outline, page labels, and rect regions.
pub fn extract_pdf_text_only(bytes: &[u8]) -> Result<ExtractedPdf> {
    let document = profile::measure("extract.load_document", || processor::load_extraction_document(bytes))?;
    let page_geometries = profile::measure("extract.page_geometry", || processor::page_geometries(&document));
    let ((items, rects, lines, painted_rules), detection) =
        profile::measure("extract.fidelity", || pdf_inspector::extract_fidelity_from_doc(&document, None))
            .map_err(processor::pdf::unreadable)?;
    drop(document);
    drop(lines);
    drop(rects);
    profile::measure("extract.assemble", || processor::assemble_pdf(&page_geometries, items, painted_rules, detection))
}

/// Native opening-page witnesses for identifying a downloaded source. No recognition or structure inference.
#[cfg(feature = "full")]
#[derive(serde::Serialize)]
#[cfg_attr(feature = "binding-types", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub struct PdfOpening {
    pub page_count: usize,
    pub pages: Vec<PdfOpeningPage>,
    pub embedded_page_labels: Vec<Option<String>>,
    pub pages_needing_ocr: Vec<usize>,
}

#[cfg(feature = "full")]
#[derive(serde::Serialize)]
#[cfg_attr(feature = "binding-types", derive(ts_rs::TS))]
#[serde(rename_all = "camelCase")]
pub struct PdfOpeningPage {
    #[serde(flatten)]
    pub page: legal_pdf_core::model::Page,
    pub margin_text: String,
}

#[cfg(feature = "full")]
pub fn pdf_opening(bytes: &[u8]) -> Result<PdfOpening> {
    use pdf_inspector::types::{ItemType, TextLine};
    use std::collections::{BTreeMap, BTreeSet, HashSet};
    let document = processor::load_extraction_document(bytes)?;
    let mut geometries = processor::page_geometries(&document);
    let page_count = geometries.len();
    let embedded_page_labels = processor::embedded_page_labels(&document, page_count);
    let selected = HashSet::from([1, 2]);
    geometries.retain(|number, _| selected.contains(number));
    let ((items, _, _, rules), detection) = pdf_inspector::extract_fidelity_from_doc(&document, Some(&selected))
        .map_err(processor::pdf::unreadable)?;
    // The same source line owns fragments of a vertical margin stamp. Its baseline and advance,
    // rather than its words, establish that it stands vertically at the page's edge.
    let mut margins = BTreeMap::<(u32, u32, u32), TextLine>::new();
    for item in &items {
        let (Some((_, geometry)), Some(source)) = (geometries.get(&item.page), item.fidelity.as_ref()) else { continue };
        let x = f64::from(source.baseline[0]) - geometry.x0;
        if !matches!(item.item_type, ItemType::Text) || source.advance[1].abs() <= source.advance[0].abs() * 4.0
            || x < 0.0 || x > geometry.raw_width || x > geometry.raw_width * 0.12 && x < geometry.raw_width * 0.88 {
            continue;
        }
        margins.entry((item.page, source.text_object, source.source_line)).or_insert_with(|| TextLine {
            items: Vec::new(), y: item.y, page: item.page, adaptive_threshold: 0.1,
        }).items.push(item.clone());
    }
    let classified_ocr = if page_count > 2 {
        Some(pdf_inspector::classify_pdf_doc(&document, page_count as u32).map_err(processor::pdf::unreadable)?.pages_needing_ocr)
    } else {
        None
    };
    drop(document);
    let extracted = processor::assemble_pdf(&geometries, items, rules, detection)?;
    let mut ocr_pages: BTreeSet<usize> = extracted.metadata.pages_needing_ocr.into_iter().collect();
    if let Some(pages) = classified_ocr {
        ocr_pages.extend(pages.into_iter().map(|page| page as usize).filter(|&page| page >= 2));
    }
    let pages = extracted.pages.into_iter().map(|page| {
        let margin_text = margins.iter().filter(|((number, ..), _)| *number == page.number)
            .map(|(_, line)| processor::pdf::assemble_line(line).text).collect::<Vec<_>>().join("\n");
        PdfOpeningPage { page, margin_text }
    }).collect();
    Ok(PdfOpening {
        page_count,
        pages,
        embedded_page_labels,
        pages_needing_ocr: ocr_pages.into_iter().collect(),
    })
}

#[cfg(feature = "full")]
type SectionKey = (u32, String);

#[cfg(feature = "full")]
fn parse_section_token(raw: &str) -> Option<(SectionKey, &str)> {
    let bytes = raw.as_bytes();
    let mut end = 0;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == 0 {
        return None;
    }
    let major = raw[..end].parse::<u32>().ok()?;
    let mut frac = String::new();
    if end < bytes.len() && bytes[end] == b'.' {
        let frac_start = end + 1;
        let mut frac_end = frac_start;
        while frac_end < bytes.len() && bytes[frac_end].is_ascii_digit() {
            frac_end += 1;
        }
        if frac_end > frac_start {
            frac = raw[frac_start..frac_end].to_owned();
            end = frac_end;
        }
    }
    Some(((major, frac), &raw[end..]))
}

#[cfg(feature = "full")]
fn parse_locator_range(locator: &str) -> Option<(SectionKey, SectionKey)> {
    let mut s = locator.trim();
    for prefix in ["sections ", "section ", "articles ", "article ", "sec. ", "sec ", "ss. ", "ss ", "s. ", "s ", "art. ", "art "] {
        if s.get(..prefix.len()).is_some_and(|head| head.eq_ignore_ascii_case(prefix)) {
            s = s[prefix.len()..].trim_start();
            break;
        }
    }
    let (start, rest) = parse_section_token(s)?;
    let mut end = start.clone();
    let after_sub = rest.split(&['-', '\u{2013}', '\u{2014}'][..]).nth(1).map(str::trim_start);
    if rest.trim_start().starts_with(['-', '\u{2013}', '\u{2014}']) {
        if let Some((upper, _)) = after_sub.and_then(parse_section_token) {
            if upper >= start {
                end = upper;
            }
        }
    }
    Some((start, end))
}

#[cfg(feature = "full")]
fn parse_outline_section(title: &str) -> Option<SectionKey> {
    let trimmed = title.trim_start();
    let (key, rest) = parse_section_token(trimmed)?;
    let ok = rest.is_empty() || rest.starts_with(|c: char| c.is_whitespace() || matches!(c, '.' | '-' | '\u{2013}' | '\u{2014}' | ':'));
    ok.then_some(key)
}

#[cfg(feature = "full")]
fn outline_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_uppercase)
        .collect()
}

#[cfg(feature = "full")]
fn collect_anchors(outline: &[legal_pdf_core::model::PdfOutlineEntry], page_count: usize, stop_on_drop: bool) -> Vec<(SectionKey, usize)> {
    let mut anchors: Vec<(SectionKey, usize)> = Vec::new();
    for entry in outline {
        let trimmed = entry.title.trim();
        let upper = trimmed.to_uppercase();
        if matches!(upper.as_str(), "FRANÇAIS" | "FRANCAIS" | "FRENCH") || trimmed.starts_with("---") {
            if !anchors.is_empty() {
                break;
            }
            continue;
        }
        let Some(key) = parse_outline_section(trimmed) else { continue };
        if entry.page_index >= page_count {
            continue;
        }
        if let Some((prev_key, prev_page)) = anchors.last() {
            if key.0 < prev_key.0 || entry.page_index < *prev_page {
                if key == *prev_key && entry.page_index == *prev_page {
                    continue;
                }
                if stop_on_drop {
                    if anchors.len() >= 10 {
                        break;
                    }
                    anchors.clear();
                } else {
                    break;
                }
            }
        }
        anchors.push((key, entry.page_index));
    }
    anchors
}

/// Returns sorted 0-based physical PDF pages for `locators` (scoped to `instrument` when present) using the already-parsed outline.
#[cfg(feature = "full")]
fn outline_target_pages(
    outline: &[legal_pdf_core::model::PdfOutlineEntry],
    page_count: usize,
    locators: &[String],
    instrument: Option<&str>,
) -> Option<Vec<usize>> {
    use std::collections::BTreeSet;
    if page_count <= 40 || locators.is_empty() || outline.is_empty() {
        return None;
    }
    let mut ranges = Vec::with_capacity(locators.len());
    for locator in locators {
        ranges.push(parse_locator_range(locator)?);
    }
    // Narrow to the named instrument subtree first (e.g. Charter within Constitution Acts 1867 to 1982).
    if let Some(inst) = instrument.map(outline_words).filter(|w| !w.is_empty()) {
        if let Some(inst_idx) = outline.iter().position(|e| {
            let words = outline_words(&e.title);
            words.len() >= inst.len() && words.windows(inst.len()).any(|w| w == inst)
        }) {
            let start_entry = &outline[inst_idx];
            if start_entry.page_index < page_count {
                let end_idx = outline[inst_idx + 1..]
                    .iter()
                    .position(|e| e.level <= start_entry.level && e.page_index >= start_entry.page_index)
                    .map_or(outline.len(), |offset| inst_idx + 1 + offset);
                let end_page = outline.get(end_idx).map_or(page_count - 1, |e| e.page_index).min(page_count - 1);
                let sub_outline = &outline[inst_idx..end_idx];
                let sub_anchors = collect_anchors(sub_outline, page_count, false);
                let mut pages = BTreeSet::<usize>::new();
                if sub_anchors.len() >= 5 {
                    let mut all_ok = true;
                    for (start_key, end_key) in &ranges {
                        let Some(anchor_idx) = sub_anchors.iter().rposition(|(key, _)| key <= start_key) else {
                            all_ok = false; break;
                        };
                        let s_page = sub_anchors[anchor_idx].1.saturating_sub(1);
                        let e_page = sub_anchors.iter().skip(anchor_idx + 1).find(|(key, _)| key > end_key)
                            .map_or(end_page, |&(_, p)| p)
                            .saturating_add(1)
                            .min(page_count - 1);
                        for p in s_page..=e_page { pages.insert(p); }
                    }
                    if all_ok && !pages.is_empty() && pages.len() * 2 < page_count && pages.len() <= 160 {
                        pages.insert(0);
                        return Some(pages.into_iter().collect());
                    }
                    pages.clear();
                }
                let s_page = start_entry.page_index.saturating_sub(1);
                let e_page = (end_page + 1).min(page_count - 1);
                if e_page >= s_page && (e_page - s_page + 1) * 2 < page_count && (e_page - s_page + 1) <= 160 {
                    let mut out = BTreeSet::from([0]);
                    for p in s_page..=e_page { out.insert(p); }
                    return Some(out.into_iter().collect());
                }
            }
        }
    }
    let anchors = collect_anchors(outline, page_count, true);
    if anchors.len() < 5 {
        return None;
    }
    let mut pages = BTreeSet::<usize>::new();
    for (start_key, end_key) in &ranges {
        let anchor_idx = anchors.iter().rposition(|(key, _)| key <= start_key)?;
        let start_page = anchors[anchor_idx].1.saturating_sub(1);
        let end_page = match anchors.iter().skip(anchor_idx + 1).find(|(key, _)| key > end_key) {
            Some((_, next_page)) => (*next_page + 1).min(page_count - 1),
            None => page_count - 1,
        };
        if end_page < start_page || end_page - start_page > 120 {
            return None;
        }
        for p in start_page..=end_page {
            pages.insert(p);
        }
    }
    if !pages.is_empty() && pages.len() * 2 < page_count && pages.len() <= 160 {
        pages.insert(0);
        Some(pages.into_iter().collect())
    } else {
        None
    }
}

#[cfg(feature = "full")]
fn para_bounds(text: &str) -> Option<(u32, u32)> {
    let bytes = text.as_bytes();
    let (mut min_p, mut max_p) = (u32::MAX, 0u32);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() { end += 1; }
            if end > start && end - start <= 4 && end < bytes.len() && bytes[end] == b']' {
                if let Ok(n) = text[start..end].parse::<u32>() {
                    if (1..=5000).contains(&n) { min_p = min_p.min(n); max_p = max_p.max(n); }
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    if max_p > 0 { return Some((min_p, max_p)); }
    // Fallback for pre-2006 SCR judgments using bare line-leading paragraph numbers ("49 In taking...").
    let mut bare: Vec<u32> = Vec::new();
    for line in text.lines() {
        let s = line.trim_start();
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        if (1..=3).contains(&digits) && s[digits..].starts_with(char::is_whitespace) {
            if let Ok(n) = s[..digits].parse::<u32>() {
                if (1..=1000).contains(&n) && !bare.contains(&n) { bare.push(n); }
            }
        }
    }
    bare.sort_unstable();
    let mut confirmed = (u32::MAX, 0u32);
    for pair in bare.windows(2) {
        if pair[1] > pair[0] && pair[1] - pair[0] <= 3 {
            confirmed.0 = confirmed.0.min(pair[0]);
            confirmed.1 = confirmed.1.max(pair[1]);
        }
    }
    (confirmed.1 > 0).then_some(confirmed)
}

#[cfg(feature = "full")]
fn parse_para_range(locator: &str) -> Option<(u32, u32)> {
    let s = locator.strip_prefix("para:")?.trim();
    let mut parts = s.split(&['-', '\u{2013}', '\u{2014}'][..]);
    let from = parts.next()?.trim().parse::<u32>().ok()?;
    let to = match parts.next() {
        Some(raw) => raw.trim().parse::<u32>().ok()?,
        None => from,
    };
    (from >= 1 && to >= from && to - from < 100).then_some((from, to))
}

/// Binary-searches bracketed `[N]` paragraphs in large born-digital judgment PDFs to extract only cited page windows.
#[cfg(feature = "full")]
fn paragraph_target_pages(document: &lopdf::Document, page_count: usize, locators: &[String]) -> Option<Vec<usize>> {
    use std::collections::{BTreeSet, HashMap};
    if page_count <= 20 || locators.is_empty() {
        return None;
    }
    let ranges: Vec<(u32, u32)> = locators.iter().map(|l| parse_para_range(l)).collect::<Option<Vec<_>>>()?;
    let mut cache: HashMap<usize, Option<(u32, u32)>> = HashMap::new();
    let mut probe = |idx: usize| -> Option<(u32, u32)> {
        *cache.entry(idx).or_insert_with(|| {
            document.extract_text(&[idx as u32 + 1]).ok().and_then(|t| para_bounds(&t))
        })
    };
    // Verify the PDF uses bracketed paragraph numbers on a sample near the middle.
    let mid = page_count / 2;
    let _ = probe(mid).or_else(|| probe(mid.saturating_sub(1))).or_else(|| probe((mid + 1).min(page_count - 1)))?;
    let mut pages = BTreeSet::<usize>::new();
    for &(from, to) in &ranges {
        let (mut lo, mut hi) = (0usize, page_count - 1);
        let mut best_lo = None;
        while lo <= hi {
            let m = lo + (hi - lo) / 2;
            match probe(m) {
                Some((mn, _)) if from < mn => {
                    if m == 0 { break; }
                    hi = m - 1;
                }
                Some((_, mx)) if from > mx => { lo = m + 1; }
                Some(_) => { best_lo = Some(m); break; }
                None => {
                    // Frontmatter or blank page before/after reasons: step inward.
                    if m < mid { lo = m + 1; } else if m > 0 { hi = m - 1; } else { break; }
                }
            }
        }
        let anchor = best_lo.or_else(|| (lo < page_count).then_some(lo))?;
        let mut end_page = anchor;
        while end_page + 1 < page_count {
            if let Some((_, mx)) = probe(end_page) {
                if mx >= to { break; }
            }
            if end_page - anchor >= 25 { return None; }
            end_page += 1;
        }
        let s_page = anchor.saturating_sub(2);
        let e_page = (end_page + 2).min(page_count - 1);
        for p in s_page..=e_page {
            pages.insert(p);
        }
    }
    (!pages.is_empty() && pages.len() * 2 < page_count && pages.len() <= 80).then(|| pages.into_iter().collect())
}

#[cfg(feature = "full")]
fn parse_header_section_bounds(text: &str) -> Option<(u32, u32)> {
    let lines: Vec<&str> = text.lines().collect();
    let check = |line: &str| -> Option<(u32, u32)> {
        let s = line.trim();
        if s.len() > 120 { return None; }
        let rest = ["sections ", "section ", "articles ", "article "]
            .into_iter()
            .find_map(|p| s.get(..p.len()).filter(|head| head.eq_ignore_ascii_case(p)).map(|_| s[p.len()..].trim_start()))?;
        let (first, after) = parse_section_token(rest)?;
        let mut last = first.0;
        let after = after.trim_start();
        if let Some(tail) = after.strip_prefix(['-', '\u{2010}', '\u{2011}', '\u{2013}', '\u{2014}']) {
            if let Some((upper, _)) = parse_section_token(tail.trim_start()) {
                if upper.0 >= first.0 && upper.0 - first.0 <= 50 {
                    last = upper.0;
                }
            }
        }
        (first.0 >= 1 && first.0 <= 20_000).then_some((first.0, last))
    };
    let head_end = lines.len().min(12);
    let tail_start = lines.len().saturating_sub(6);
    for line in lines[..head_end].iter().chain(lines[tail_start..].iter()) {
        if let Some(bounds) = check(line) {
            return Some(bounds);
        }
    }
    None
}

#[cfg(feature = "full")]
fn parse_body_section_bounds(text: &str, hyphenated: bool) -> Option<(u32, u32)> {
    if text.len() < 120 { return None; }
    let upper_head: String = text.chars().take(200).collect::<String>().to_uppercase();
    if upper_head.contains("TABLE OF CONTENTS") || upper_head.contains("TABLE OF PROVISIONS") || upper_head.contains("TABLE DES MATI") {
        return None;
    }
    let mut nums: Vec<u32> = Vec::new();
    for line in text.lines() {
        let s = line.trim_start();
        if s.contains("...") || s.contains(". . .") { continue; }
        if hyphenated {
            let d1 = s.bytes().take_while(u8::is_ascii_digit).count();
            if !(1..=3).contains(&d1) { continue; }
            let rest = s[d1..].trim_start_matches(' ');
            let Some(after_sep) = rest.strip_prefix(['-', '\u{2010}', '\u{2011}']) else { continue };
            let after_sep = after_sep.trim_start_matches(' ');
            let d2 = after_sep.bytes().take_while(u8::is_ascii_digit).count();
            if !(1..=4).contains(&d2) { continue; }
            let tail = &after_sep[d2..];
            if !(tail.is_empty() || tail.starts_with([' ', '\t', '(', '.'])) { continue; }
            if let (Ok(p), Ok(n)) = (s[..d1].parse::<u32>(), after_sep[..d2].parse::<u32>()) {
                if (1..=99).contains(&p) && (1..=9999).contains(&n) {
                    nums.push(p * 10_000 + n);
                }
            }
        } else {
            let Some(((major, _), tail)) = parse_section_token(s) else { continue };
            if !(1..=20_000).contains(&major) { continue; }
            let is_sec = tail.starts_with('(')
                || tail.starts_with(" (")
                || tail.starts_with("  ")
                || tail.starts_with(". ")
                || (tail.starts_with(' ') && tail[1..].chars().next().is_some_and(char::is_uppercase));
            if is_sec && !nums.contains(&major) {
                nums.push(major);
            }
        }
    }
    if nums.is_empty() { return None; }
    nums.sort_unstable();
    let (mut mn, mut mx) = (u32::MAX, 0u32);
    for pair in nums.windows(2) {
        let gap = if hyphenated { 25 } else { 15 };
        if pair[1] > pair[0] && pair[1] - pair[0] <= gap {
            mn = mn.min(pair[0]);
            mx = mx.max(pair[1]);
        }
    }
    if mx > 0 { Some((mn, mx)) } else if nums.len() == 1 { Some((nums[0], nums[0])) } else { None }
}

/// Binary-searches section numbers across un-bookmarked or wide-gap statute PDFs (AB, NB, NS, PE, SK, ITA, ON, QC, etc.).
#[cfg(feature = "full")]
fn section_target_pages(document: &lopdf::Document, page_count: usize, locators: &[String]) -> Option<Vec<usize>> {
    use std::collections::{BTreeSet, HashMap};
    if page_count <= 12 || locators.is_empty() {
        return None;
    }
    // Detect Saskatchewan-style hyphenated Part-Section locators (e.g. "6-4", "2-2").
    let mut hyphenated = false;
    let mut ranges: Vec<(u32, u32, bool)> = Vec::with_capacity(locators.len());
    for loc in locators {
        let s = loc.trim();
        let d1 = s.bytes().take_while(u8::is_ascii_digit).count();
        if (1..=3).contains(&d1) && s.as_bytes().get(d1) == Some(&b'-') {
            let rest = &s[d1 + 1..];
            let d2 = rest.bytes().take_while(u8::is_ascii_digit).count();
            if (1..=4).contains(&d2) {
                if let (Ok(p), Ok(n)) = (s[..d1].parse::<u32>(), rest[..d2].parse::<u32>()) {
                    let tail = &rest[d2..];
                    // If p > n or followed by subsection "(1)", it is definitely Part-Section, not a range.
                    if p > n || tail.starts_with('(') || p <= 30 && n <= 200 {
                        hyphenated = true;
                        let key = p * 10_000 + n;
                        ranges.push((key, key, tail.starts_with('.')));
                        continue;
                    }
                }
            }
        }
        if hyphenated { return None; }
        let (start, end) = parse_locator_range(loc)?;
        if (start.0 == 0 && start.1.is_empty()) || end.0 < start.0 || end.0 - start.0 > 80 { return None; }
        ranges.push((start.0, end.0, !start.1.is_empty() || !end.1.is_empty()));
    }

    let mid = page_count / 2;
    let mut text_cache: HashMap<usize, Option<String>> = HashMap::new();
    let use_headers = !hyphenated
        && [mid, mid.saturating_sub(1), (mid + 1).min(page_count - 1)]
            .into_iter()
            .any(|p| {
                text_cache
                    .entry(p)
                    .or_insert_with(|| document.extract_text(&[p as u32 + 1]).ok())
                    .as_deref()
                    .and_then(parse_header_section_bounds)
                    .is_some()
            });
    let mut cache: HashMap<usize, Option<(u32, u32)>> = HashMap::new();
    let mut probe = |idx: usize| -> Option<(u32, u32)> {
        *cache.entry(idx).or_insert_with(|| {
            let text = text_cache
                .entry(idx)
                .or_insert_with(|| document.extract_text(&[idx as u32 + 1]).ok());
            text.as_deref().and_then(|t| {
                if use_headers {
                    parse_header_section_bounds(t)
                } else {
                    parse_body_section_bounds(t, hyphenated)
                }
            })
        })
    };
    let _ = probe(mid)
        .or_else(|| probe(mid.saturating_sub(1)))
        .or_else(|| probe((mid + 1).min(page_count - 1)))
        .or_else(|| probe(page_count / 4))
        .or_else(|| probe((page_count * 3) / 4))?;

    let mut pages = BTreeSet::<usize>::new();
    for &(from, to, has_frac) in &ranges {
        let (mut lo, mut hi) = (0usize, page_count - 1);
        let mut best_lo = None;
        while lo <= hi {
            let m = lo + (hi - lo) / 2;
            let hit = probe(m).map(|b| (m, b)).or_else(|| {
                (1..=4).find_map(|d| {
                    (m >= lo + d).then(|| m - d).and_then(|p| probe(p).map(|b| (p, b)))
                        .or_else(|| (m + d <= hi).then(|| m + d).and_then(|p| probe(p).map(|b| (p, b))))
                })
            });
            match hit {
                Some((p, (mn, _))) if from < mn => {
                    if p == 0 { break; }
                    hi = p - 1;
                }
                Some((p, (_, mx))) if from > mx => { lo = p + 1; }
                Some((p, _)) => { best_lo = Some(p); break; }
                None => {
                    if m < mid { lo = m + 1; } else if m > 0 { hi = m - 1; } else { break; }
                }
            }
        }
        let anchor = best_lo.or_else(|| (lo < page_count).then_some(lo))?;
        let mut end_page = anchor;
        let max_span = if has_frac { 16 } else { 30 };
        while end_page + 1 < page_count {
            if let Some((_, mx)) = probe(end_page) {
                if if has_frac { mx > to } else { mx >= to } { break; }
            }
            if end_page - anchor >= max_span {
                if has_frac { break; } else { return None; }
            }
            end_page += 1;
        }
        let s_page = anchor.saturating_sub(2);
        let e_page = (end_page + 2).min(page_count - 1);
        for p in s_page..=e_page {
            pages.insert(p);
        }
    }
    if !pages.is_empty() && pages.len() * 2 < page_count && pages.len() <= 120 {
        pages.insert(0);
        Some(pages.into_iter().collect())
    } else {
        None
    }
}

#[cfg(all(test, feature = "full"))]
mod target_tests {
    use super::*;
    use legal_pdf_core::model::PdfOutlineEntry;

    #[test]
    fn para_bounds_reads_bracketed_and_bare_scr_paragraphs() {
        assert_eq!(para_bounds("Header\n[66] First.\n[67] Second.\n"), Some((66, 67)));
        assert_eq!(para_bounds("2005 SCC 71\n48 First.\n49 In taking this approach.\n"), Some((48, 49)));
        assert_eq!(para_bounds("Page 52\nNo paragraph numbers here.\n"), None);
    }

    #[test]
    fn outline_target_pages_scopes_charter_and_brackets_criminal_code() {
        let entry = |title: &str, level: usize, page_index: usize| PdfOutlineEntry { title: title.into(), level, page_index };
        let const_outline = vec![
            entry("CONSTITUTION ACT, 1867", 2, 1),
            entry("CONSTITUTION ACT, 1982", 2, 60),
            entry("1 PART I Canadian Charter of Rights and Freedoms", 2, 62),
            entry("32 Application of Charter", 3, 70),
            entry("35 PART II Rights of the Aboriginal Peoples of Canada", 2, 72),
        ];
        let pages = outline_target_pages(&const_outline, 115, &["8".into(), "9".into()], Some("Canadian Charter of Rights and Freedoms")).unwrap();
        assert!(pages.contains(&0) && pages.contains(&65) && !pages.contains(&36));

        let cc_outline = vec![
            entry("1 Short Title", 2, 1),
            entry("2 Interpretation", 2, 2),
            entry("21 Parties", 2, 30),
            entry("46 PART II", 2, 80),
            entry("718 Purpose", 2, 970),
            entry("718.2 Other sentencing principles", 3, 972),
            entry("726 Offender", 3, 989),
            entry("730 Discharge", 3, 995),
        ];
        let cc_pages = outline_target_pages(&cc_outline, 1453, &["718.2".into(), "726".into()], Some("Criminal Code")).unwrap();
        assert!(cc_pages.contains(&0) && cc_pages.contains(&972) && cc_pages.contains(&989) && cc_pages.len() < 40);
    }
}
