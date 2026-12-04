//! A PDF's pages assembled from pdf-inspector's items: geometry, painted text, the renderer's lines,
//! line assembly, rules, source lines, pictures and recognition, each in its own module; the
//! extracted document and its assembly are here.

use legal_pdf_core::{profile, Error, FailureKind, Result};
use legal_pdf_core::model::{Diagnostic, Page, PdfExtractionMetadata, PdfOutlineEntry};
use lopdf::Document;
use pdf_inspector::types::{ItemType, PdfLine, TextItem, TextLine};
use pdf_inspector::PdfTypeResult;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

mod geometry;
pub use geometry::*;
mod painted;
pub(crate) use painted::*;
mod renderer;
pub(crate) use renderer::*;
mod lines;
pub(crate) use lines::*;
mod rules;
pub use rules::*;
mod source_lines;
pub(crate) use source_lines::*;
mod recognition;
pub use recognition::*;
mod pictures;
pub(crate) use pictures::*;

#[derive(Serialize, Deserialize)]
pub struct ExtractedPdf {
    pub pages: Vec<Page>,
    pub separators: Vec<Option<f64>>,
    pub diagnostics: Vec<Diagnostic>,
    pub metadata: PdfExtractionMetadata,
    /// The document's own bookmarks, read by `embedded_outline`.
    pub outline: Vec<PdfOutlineEntry>,
    /// By page index, the pictures on pages with text of their own that may be pictures of text
    /// the page does not otherwise hold, `[x0, y0, x1, y1]` in points from the page's top-left.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub image_regions: BTreeMap<usize, Vec<[f64; 4]>>,
}

/// The document as pdf-inspector loads it (bytes before the header dropped, bare struct names
/// mended, broken containers repaired, encryption opened), its vast null arrays pruned.
pub fn load_extraction_document(bytes: &[u8]) -> Result<Document> {
    let (mut document, _) = pdf_inspector::load_document_from_mem(bytes).map_err(unreadable)?;
    document.objects.values_mut().for_each(prune_extraction_object);
    Ok(document)
}

/// A PDF pdf-inspector cannot read: password-protected, or else corrupt.
pub(crate) fn unreadable(error: pdf_inspector::PdfError) -> Error {
    let kind = match error {
        pdf_inspector::PdfError::Encrypted => FailureKind::Encrypted,
        _ => FailureKind::Corrupt,
    };
    Error::Message(format!("PDF extraction failed: {error}")).failure(kind)
}

pub fn page_geometries(document: &Document) -> PageGeometryMap {
    document.get_pages().into_iter().map(|(page, id)| (page, (id, page_geometry(document, id)))).collect()
}

pub fn assemble_pdf(
    geometries: &PageGeometryMap,
    mut items: Vec<TextItem>,
    painted_rules: Vec<PdfLine>,
    detection: PdfTypeResult,
) -> Result<ExtractedPdf> {
    if geometries.is_empty() {
        return Err(Error::Message("PDF has no pages".to_owned()));
    }
    let mut by_page: HashMap<u32, Vec<TextLine>> = HashMap::with_capacity(geometries.len());
    items.retain_mut(|item| {
        let is_text = matches!(&item.item_type, ItemType::Text);
        if is_text {
            if let Some((_, geometry)) = geometries.get(&item.page) {
                transform_item(item, *geometry);
            }
            unmap_symbol_text(item);
        }
        !is_text || !item.text.is_empty()
    });
    fix_font_shift_typography(&mut items);
    deduplicate_painted_text(&mut items);
    assign_renderer_layout(&mut items);
    let scanned_pages = scanned_pages(geometries, &items);
    let pictures = pictures(geometries, &items);
    items.retain(|item| matches!(&item.item_type, ItemType::Text));
    // Pages whose text is all an invisible layer behind a scan: the layer is that scan's earlier
    // recognition.
    let mut shown_pages = HashSet::with_capacity(geometries.len());
    let mut layer_pages = HashSet::new();
    for item in items.iter().filter(|item| !item.text.trim().is_empty()) {
        if item.render_mode == Some(3) { layer_pages.insert(item.page); } else { shown_pages.insert(item.page); }
    }
    layer_pages.retain(|page| !shown_pages.contains(page));
    for line in group_source_order_lines(items) {
        by_page.entry(line.page).or_default().push(line);
    }

    let (mut pages, diagnostics, mut source_offset, mut weak_pages, mut failed_layer_pages) = (
        Vec::with_capacity(geometries.len()),
        Vec::new(),
        0,
        BTreeSet::<usize>::new(),
        0usize,
    );
    for (&number, &(_, geometry)) in geometries {
        let page_index = usize::try_from(number.saturating_sub(1)).unwrap_or(usize::MAX);
        let text_lines = by_page.remove(&number).unwrap_or_default();
        let mut lines = Vec::with_capacity(text_lines.len());
        for text_line in text_lines {
            let local_index = lines.len() + 1;
            lines.extend(make_line(text_line, page_index, local_index, source_offset + local_index, geometry.height));
        }
        // A page pdf-inspector reads as decoding garbage holds no usable text, whatever prints.
        let reasons = detection.ocr_reasons_by_page.get(&number);
        let garbled = reasons.is_some_and(|reasons| reasons.iter().any(|reason| reason == pdf_inspector::OCR_REASON_SUSPECTED_GARBLED_TEXT));
        let quality = if garbled { 0.0 } else { text_quality(&lines) };
        let poor_layer = layer_pages.contains(&number) && !layer_reads_well(&lines);
        if poor_layer {
            failed_layer_pages += 1;
        }
        // A scan's invisible text layer that reads poorly is recognized again,
        // while a blank page with no image to read has nothing to recognize.
        let blank_no_image = lines.is_empty()
            && !scanned_pages.contains(&page_index)
            && !pictures.contains_key(&number)
            && reasons.is_none_or(|reasons| reasons.iter().all(|reason| reason == pdf_inspector::OCR_REASON_NO_TEXT));
        if (!blank_no_image && (lines.is_empty() || quality < 0.15)) || poor_layer {
            weak_pages.insert(page_index);
        }
        source_offset += lines.len();
        let (id, width, height) = (format!("p{number:04}"), round3(geometry.width), round3(geometry.height));
        pages.push(Page {
            id,
            index: page_index,
            number,
            width,
            height,
            lines,
            regions: vec![],
            source: "native".to_owned(),
            text_quality: quality,
            ..Default::default()
        });
    }
    let distrust_layer = should_distrust_layer(layer_pages.len(), failed_layer_pages);
    if distrust_layer {
        for &number in &layer_pages {
            if let Ok(index) = usize::try_from(number.saturating_sub(1)) {
                weak_pages.insert(index);
            }
        }
    }
    let mut rules_by_page = HashMap::<u32, Vec<PdfLine>>::new();
    for rule in painted_rules {
        rules_by_page.entry(rule.page).or_default().push(rule);
    }
    let rules = |number: &u32| rules_by_page.get(number).map_or(&[][..], Vec::as_slice);
    let separators = profile::measure("extract.separators", || {
        geometries.iter().zip(&pages).map(|((number, &(_, geometry)), page)| separator_y(geometry, &page.lines, rules(number))).collect::<Vec<_>>()
    });
    for ((number, &(_, geometry)), page) in geometries.iter().zip(&mut pages) {
        page.regions = rule_regions(geometry, page, rules(number));
    }

    for page in &detection.pages_needing_ocr {
        // A page with no text and no image to read (`no_text`: a blank page) has nothing to recognize.
        if detection.ocr_reasons_by_page.get(page).is_some_and(|reasons|
            reasons.iter().all(|reason| reason == pdf_inspector::OCR_REASON_NO_TEXT)) {
            continue;
        }
        if let Ok(index) = usize::try_from(page.saturating_sub(1)) {
            // A scan whose invisible text layer was read as its text needs no recognition when
            // that text reads well: the layer is the scan already recognized. One that reads
            // poorly, or a page needing recognition for any other reason, is recognized again.
            let layer_only = layer_pages.contains(page) && detection.ocr_reasons_by_page.get(page).is_some_and(|reasons|
                reasons.iter().all(|reason| reason == pdf_inspector::OCR_REASON_INVISIBLE_TEXT_LAYER));
            if !distrust_layer && layer_only && pages.get(index).is_some_and(|page| !page.lines.is_empty() && layer_reads_well(&page.lines)) {
                continue;
            }
            weak_pages.insert(index);
        }
    }

    // A scan whose own words are only a stamp over it is read from its image, whole: a stamp
    // over a picture of the page makes that picture no picture on a page of text.
    weak_pages.extend(scanned_pages.iter().copied().filter(|&index| {
        u32::try_from(index + 1).is_ok_and(|number| !layer_pages.contains(&number))
            && pages.get(index).is_some_and(|page| !page.lines.is_empty())
    }));
    #[cfg(feature = "full")]
    crate::paragraph_recovery::picture_numbers(&mut pages, &pictures, &weak_pages);
    let image_regions = image_regions(&pages, pictures, &weak_pages);
    let metadata = PdfExtractionMetadata { embedded_page_labels: Vec::new(), pages_needing_ocr: weak_pages.into_iter().collect(), ocr_routed_pages: Vec::new(), scanned_pages };
    Ok(ExtractedPdf { pages, separators, diagnostics, outline: Vec::new(), image_regions, metadata })
}

fn rewrite_font_shift_str(text: &str, fix_u2018: bool, fix_oe: bool) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut changed = false;
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if fix_u2018
            && c == '\u{2018}'
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_alphabetic()
            && chars[i + 1].is_ascii_lowercase()
        {
            out.push('\u{2019}');
            changed = true;
        } else if fix_oe
            && c == '\u{0153}'
            && i >= 2
            && i + 2 < chars.len()
            && chars[i - 2].is_ascii_alphanumeric()
            && chars[i - 1] == ' '
            && chars[i + 1] == ' '
            && chars[i + 2].is_ascii_alphanumeric()
        {
            out.push('\u{2014}');
            changed = true;
        } else {
            out.push(c);
        }
    }
    changed.then_some(out)
}

fn fix_font_shift_typography(items: &mut [TextItem]) {
    let mut u2018_hits = 0usize;
    let mut oe_hits = 0usize;
    for item in items.iter() {
        if !matches!(&item.item_type, ItemType::Text) {
            continue;
        }
        let chars: Vec<char> = item.text.chars().collect();
        for w in chars.windows(3) {
            if w[0].is_ascii_alphabetic() && w[1] == '\u{2018}' && w[2].is_ascii_lowercase() {
                u2018_hits += 1;
            }
        }
        for w in chars.windows(5) {
            if w[0].is_ascii_alphanumeric()
                && w[1] == ' '
                && w[2] == '\u{0153}'
                && w[3] == ' '
                && w[4].is_ascii_alphanumeric()
            {
                oe_hits += 1;
            }
        }
    }
    let fix_u2018 = u2018_hits >= 3;
    let fix_oe = oe_hits >= 2;
    if !fix_u2018 && !fix_oe {
        return;
    }
    for item in items.iter_mut() {
        if !matches!(&item.item_type, ItemType::Text) {
            continue;
        }
        if let Some(updated) = rewrite_font_shift_str(&item.text, fix_u2018, fix_oe) {
            item.text = updated;
        }
        if let Some(fidelity) = item.fidelity.as_mut() {
            if let Some(updated) = rewrite_font_shift_str(&fidelity.text, fix_u2018, fix_oe) {
                fidelity.text = updated;
            }
            let len = fidelity.glyphs.len();
            for gi in 0..len {
                let ch = fidelity.glyphs[gi].text.as_str();
                if fix_u2018 && ch == "\u{2018}" && gi > 0 && gi + 1 < len {
                    let prev_ok = fidelity.glyphs[gi - 1].text.chars().last().is_some_and(|c| c.is_ascii_alphabetic());
                    let next_ok = fidelity.glyphs[gi + 1].text.chars().next().is_some_and(|c| c.is_ascii_lowercase());
                    if prev_ok && next_ok {
                        fidelity.glyphs[gi].text = "\u{2019}".to_owned();
                    }
                } else if fix_oe && ch == "\u{0153}" && gi >= 2 && gi + 2 < len {
                    let p2 = fidelity.glyphs[gi - 2].text.chars().last().is_some_and(|c| c.is_ascii_alphanumeric());
                    let p1 = fidelity.glyphs[gi - 1].text == " ";
                    let n1 = fidelity.glyphs[gi + 1].text == " ";
                    let n2 = fidelity.glyphs[gi + 2].text.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
                    if p2 && p1 && n1 && n2 {
                        fidelity.glyphs[gi].text = "\u{2014}".to_owned();
                    }
                }
            }
        }
    }
    if fix_u2018 {
        let text_idxs: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, item)| matches!(&item.item_type, ItemType::Text) && !item.text.is_empty())
            .map(|(idx, _)| idx)
            .collect();
        let mut patches: Vec<(usize, bool, bool)> = Vec::new();
        for (pos, &idx) in text_idxs.iter().enumerate() {
            let item = &items[idx];
            let prev_alpha = pos > 0
                && items[text_idxs[pos - 1]].page == item.page
                && items[text_idxs[pos - 1]]
                    .text
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_alphabetic());
            let next_lower = pos + 1 < text_idxs.len()
                && items[text_idxs[pos + 1]].page == item.page
                && items[text_idxs[pos + 1]]
                    .text
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_lowercase());
            let head = item.text == "\u{2018}" && prev_alpha && next_lower
                || (item.text.starts_with('\u{2018}')
                    && prev_alpha
                    && item.text.chars().nth(1).is_some_and(|c| c.is_ascii_lowercase()));
            let tail = item.text != "\u{2018}"
                && item.text.ends_with('\u{2018}')
                && next_lower
                && item
                    .text
                    .chars()
                    .rev()
                    .nth(1)
                    .is_some_and(|c| c.is_ascii_alphabetic());
            if head || tail {
                patches.push((idx, head, tail));
            }
        }
        for (idx, head, tail) in patches {
            let item = &mut items[idx];
            let replace_ends = |s: &mut String| {
                if head && s.starts_with('\u{2018}') {
                    let rest = &s['\u{2018}'.len_utf8()..];
                    *s = format!("\u{2019}{rest}");
                }
                if tail && s.ends_with('\u{2018}') {
                    let prefix_len = s.len() - '\u{2018}'.len_utf8();
                    s.replace_range(prefix_len.., "\u{2019}");
                }
            };
            replace_ends(&mut item.text);
            if let Some(fidelity) = item.fidelity.as_mut() {
                replace_ends(&mut fidelity.text);
                if head {
                    if let Some(first) = fidelity.glyphs.first_mut().filter(|g| g.text == "\u{2018}") {
                        first.text = "\u{2019}".to_owned();
                    }
                }
                if tail {
                    if let Some(last) = fidelity.glyphs.last_mut().filter(|g| g.text == "\u{2018}") {
                        last.text = "\u{2019}".to_owned();
                    }
                }
            }
        }
    }
}

/// Whether an entire scanned PDF's invisible text layer should be distrusted because at least a
/// quarter of its layered pages already fail the per-page quality check.
pub(crate) fn should_distrust_layer(total_layer_pages: usize, failed_layer_pages: usize) -> bool {
    total_layer_pages > 0 && failed_layer_pages > 0 && failed_layer_pages * 4 >= total_layer_pages
}

#[cfg(test)]
mod tests {
    use super::{fix_font_shift_typography, should_distrust_layer};
    use pdf_inspector::types::{ItemType, TextItem};

    fn make_text_item(text: &str) -> TextItem {
        TextItem {
            text: text.to_owned(),
            x: 72.0,
            y: 700.0,
            width: 100.0,
            height: 10.0,
            rotation: 0.0,
            advance_known: true,
            font: "Times".to_owned(),
            font_tag: String::new(),
            legacy_symbol_rewrite: false,
            font_size: 10.0,
            page: 1,
            is_bold: false,
            is_italic: false,
            font_weight: None,
            bold_source: None,
            fixed_pitch: None,
            fill_color: None,
            stroke_color: None,
            render_mode: None,
            is_underline: false,
            is_strikeout: false,
            fidelity: None,
            item_type: ItemType::Text,
            mcid: None,
            baseline_shift: 0.0,
        }
    }

    #[test]
    fn layer_distrust_requires_quarter_of_layered_pages_to_fail() {
        assert!(!should_distrust_layer(0, 0));
        assert!(!should_distrust_layer(20, 1));
        assert!(should_distrust_layer(6, 2));
        assert!(should_distrust_layer(2, 1));
    }

    #[test]
    fn fix_font_shift_typography_requires_doc_thresholds() {
        let mut low = vec![make_text_item("It\u{2018}s A \u{0153} B c\u{0153}d")];
        fix_font_shift_typography(&mut low);
        assert_eq!(low[0].text, "It\u{2018}s A \u{0153} B c\u{0153}d");

        let mut high = vec![
            make_text_item("It\u{2018}s Canada\u{2018}s we\u{2018}ve 1 \u{0153} Title 2 \u{0153} Next and s\u{0153}ur"),
            make_text_item("We"),
            make_text_item("\u{2018}ve"),
            make_text_item("It\u{2018}"),
            make_text_item("s"),
            make_text_item("can"),
            make_text_item("\u{2018}"),
            make_text_item("t"),
        ];
        fix_font_shift_typography(&mut high);
        assert_eq!(
            high[0].text,
            "It\u{2019}s Canada\u{2019}s we\u{2019}ve 1 \u{2014} Title 2 \u{2014} Next and s\u{0153}ur"
        );
        assert_eq!(high[2].text, "\u{2019}ve");
        assert_eq!(high[3].text, "It\u{2019}");
        assert_eq!(high[6].text, "\u{2019}");
    }

    #[test]
    fn blank_page_without_images_does_not_require_ocr() {
        use super::assemble_pdf;
        use super::geometry::{PageGeometry, PageGeometryMap};
        use pdf_inspector::{PdfType, PdfTypeResult};
        use std::collections::BTreeMap;

        let mut geometries = PageGeometryMap::new();
        let letter = PageGeometry {
            x0: 0.0,
            y0: 0.0,
            raw_width: 612.0,
            raw_height: 792.0,
            rotation: 0,
            width: 612.0,
            height: 792.0,
        };
        geometries.insert(1, ((1, 0), letter));
        geometries.insert(2, ((2, 0), letter));

        let mut item = make_text_item("This Act may be cited as the Example Act.");
        item.page = 1;
        let detection = PdfTypeResult {
            pdf_type: PdfType::TextBased,
            page_count: 2,
            pages_sampled: 2,
            pages_with_text: 1,
            confidence: 1.0,
            title: None,
            author: None,
            subject: None,
            keywords: None,
            creator: None,
            producer: None,
            creation_date: None,
            mod_date: None,
            ocr_recommended: false,
            pages_needing_ocr: vec![2],
            ocr_reasons_by_page: BTreeMap::from([(2, vec![pdf_inspector::OCR_REASON_NO_TEXT.to_owned()])]),
        };

        let extracted = assemble_pdf(&geometries, vec![item], Vec::new(), detection).unwrap();
        assert!(extracted.metadata.pages_needing_ocr.is_empty());
        assert!(extracted.metadata.scanned_pages.is_empty());
    }
}
