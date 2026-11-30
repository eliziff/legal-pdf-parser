//! The page's lines in the order its source writes them, made into the model's lines.

use legal_pdf_core::union_bbox;
use legal_pdf_core::model::Line;
use pdf_inspector::types::{TextItem, TextLine};
use super::geometry::item_bbox;
use super::lines::{assemble_line, line_spans, line_words};
use super::renderer::item_baseline;

pub(crate) fn make_line(text_line: TextLine, page_index: usize, local_index: usize, source_index: usize, page_height: f64) -> Option<Line> {
    let renderer_block = text_line.items.iter().find_map(|item| item.fidelity.as_ref().map(|value| value.renderer_block as usize));
    let block_index = renderer_block.filter(|value| *value > 0).unwrap_or(local_index);
    let assembled = assemble_line(&text_line);
    if assembled.text.is_empty() {
        return None;
    }
    let id = format!("p{:04}-l{:04}", page_index + 1, local_index);
    let spans = line_spans(&text_line, &assembled, page_height, &id);
    // MuPDF's line bbox includes source whitespace and other retained runs
    // even when they do not survive as product spans.
    let bbox = union_bbox(text_line.items.iter().map(|item| item_bbox(item, page_height)));
    let words = line_words(&assembled.text, &text_line, &assembled, page_height, &id);
    Some(Line {
        id,
        page_index,
        page_number: u32::try_from(page_index + 1).unwrap_or(u32::MAX),
        source_index,
        reading_order: source_index,
        block_index,
        text: assembled.text,
        bbox,
        spans,
        words,
        detached_references: vec![],
        source_tag: "text".to_owned(),
        source: "native".to_owned(),
        ..Default::default()
    })
}

pub(crate) fn shares_source_line(line: &TextLine, item: &TextItem) -> bool {
    let Some(prior) = line.items.last().filter(|_| line.page == item.page) else {
        return false;
    };
    if let (Some(prior), Some(current)) = (prior.fidelity.as_ref(), item.fidelity.as_ref()) {
        if prior.renderer_line > 0 && current.renderer_line > 0 {
            return prior.renderer_line == current.renderer_line;
        }
    }
    // MuPDF's text-device line model uses an 0.8em maximum baseline and
    // inter-run distance. Port those renderer-level invariants here instead
    // of allowing the former five-em geometric merge. Raised note labels
    // remain on their host line; independent same-row entries and columns do
    // not become one line merely because their vertical boxes overlap.
    const BASE_MAX_DIST: f64 = 0.8;
    const SPACE_MAX_DIST: f64 = 0.8;
    let line_em = f64::from(item.font_size).max(1.0);
    if (item_baseline(prior) - item_baseline(item)).abs() > line_em * BASE_MAX_DIST {
        return false;
    }
    let rtl = pdf_inspector::text_utils::is_rtl_text(line.items.iter().map(|value| value.text.as_str()).chain(std::iter::once(item.text.as_str())));
    let gap = if rtl { f64::from(prior.x - (item.x + item.width)) } else { f64::from(item.x - (prior.x + prior.width)) };
    (-line_em..=line_em * SPACE_MAX_DIST).contains(&gap)
}

fn fold_floating_superscript_lines(lines: &mut Vec<TextLine>) {
    fn is_orphan_superscript_line(line: &TextLine) -> Option<(f64, f64, f64)> {
        let mut combined = String::new();
        let mut sup_size = 0.0f64;
        let mut min_x = f64::INFINITY;
        let mut baseline = 0.0f64;
        let mut first_non_empty = true;
        for item in &line.items {
            let trimmed = item.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            combined.push_str(trimmed);
            let sz = f64::from(item.font_size);
            if sz > sup_size {
                sup_size = sz;
            }
            min_x = min_x.min(f64::from(item.x));
            if first_non_empty {
                baseline = item_baseline(item);
                first_non_empty = false;
            }
        }
        let len = combined.chars().count();
        if !(1..=3).contains(&len) || sup_size <= 0.0 {
            return None;
        }
        let valid_call = combined.bytes().all(|b| b.is_ascii_digit())
            || matches!(combined.as_str(), "*" | "\u{2020}" | "\u{2021}");
        valid_call.then_some((sup_size, min_x, baseline))
    }

    fn host_metrics(line: &TextLine) -> Option<(f64, f64, f64, f64)> {
        let max_size = line
            .items
            .iter()
            .filter(|i| !i.text.trim().is_empty() && i.font_size > 0.0)
            .map(|i| f64::from(i.font_size))
            .fold(0.0f64, f64::max);
        if max_size <= 0.0 {
            return None;
        }
        let mut baselines: Vec<f64> = line
            .items
            .iter()
            .filter(|i| !i.text.trim().is_empty() && f64::from(i.font_size) >= max_size * 0.85)
            .map(item_baseline)
            .collect();
        if baselines.is_empty() {
            return None;
        }
        baselines.sort_by(f64::total_cmp);
        let host_baseline = baselines[baselines.len() / 2];
        let min_x = line.items.iter().map(|i| f64::from(i.x)).fold(f64::INFINITY, f64::min);
        let max_x = line
            .items
            .iter()
            .map(|i| f64::from(i.x + i.width))
            .fold(f64::NEG_INFINITY, f64::max);
        Some((max_size, host_baseline, min_x, max_x))
    }

    let mut drop_line = vec![false; lines.len()];
    let mut attachments: Vec<(usize, Vec<TextItem>)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let Some((sup_size, sup_x, sup_base)) = is_orphan_superscript_line(line) else {
            continue;
        };
        let page = line.page;
        let mut best: Option<(usize, f64)> = None;
        for (h_idx, host) in lines.iter().enumerate() {
            if h_idx == idx || drop_line[h_idx] || host.page != page {
                continue;
            }
            if is_orphan_superscript_line(host).is_some() {
                continue;
            }
            let Some((host_size, host_base, host_min_x, host_max_x)) = host_metrics(host) else {
                continue;
            };
            if host_size < sup_size * 1.15 {
                continue;
            }
            if sup_base < host_base - host_size * 0.15 || sup_base > host_base + host_size * 0.75 {
                continue;
            }
            if sup_x < host_min_x + host_size * 0.5 || sup_x > host_max_x + host_size * 1.2 {
                continue;
            }
            let dist = (sup_base - host_base).abs();
            if best.is_none_or(|(_, best_dist)| dist < best_dist) {
                best = Some((h_idx, dist));
            }
        }
        if let Some((host_idx, _)) = best {
            drop_line[idx] = true;
            attachments.push((host_idx, line.items.clone()));
        }
    }
    if attachments.is_empty() {
        return;
    }
    for (host_idx, extra) in attachments {
        let host = &mut lines[host_idx];
        host.items.extend(extra);
        let rtl = pdf_inspector::text_utils::is_rtl_text(host.items.iter().map(|i| i.text.as_str()));
        if rtl {
            host.items.sort_by(|a, b| (b.x + b.width).total_cmp(&(a.x + a.width)));
        } else {
            host.items.sort_by(|a, b| a.x.total_cmp(&b.x));
        }
    }
    let mut keep = drop_line.into_iter();
    lines.retain(|_| !keep.next().unwrap_or(false));
}

/// Group adjacent content-stream items without imposing a second reading
/// order. The legal engine's own layout stage, like the Python extractor it
/// replaces, must receive the PDF's source order intact.
pub(crate) fn group_source_order_lines(items: Vec<TextItem>) -> Vec<TextLine> {
    let mut lines = Vec::<TextLine>::new();
    for item in items {
        match lines.last_mut().filter(|line| shares_source_line(line, &item)) {
            Some(line) => line.items.push(item),
            None => lines.push(TextLine { y: item.y, page: item.page, items: vec![item], adaptive_threshold: 0.1 }),
        }
    }
    fold_floating_superscript_lines(&mut lines);
    lines
}

#[cfg(test)]
mod tests {
    use super::fold_floating_superscript_lines;
    use pdf_inspector::types::{ItemType, TextItem, TextLine};

    fn ti(text: &str, x: f32, y: f32, w: f32, sz: f32) -> TextItem {
        TextItem {
            text: text.to_owned(),
            x,
            y,
            width: w,
            height: sz,
            rotation: 0.0,
            advance_known: true,
            font: "Times".to_owned(),
            font_tag: String::new(),
            legacy_symbol_rewrite: false,
            font_size: sz,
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
    fn folds_floating_superscript_call_into_host_line_but_keeps_left_margin_label() {
        let mut lines = vec![
            TextLine {
                y: 500.0,
                page: 1,
                items: vec![
                    ti("Social media changes conflict", 100.0, 500.0, 140.0, 11.0),
                    ti("dynamics.", 245.0, 500.0, 45.0, 11.0),
                ],
                adaptive_threshold: 0.1,
            },
            TextLine {
                y: 503.0,
                page: 1,
                items: vec![ti("12", 290.5, 503.0, 8.0, 7.0)],
                adaptive_threshold: 0.1,
            },
            TextLine {
                y: 120.0,
                page: 1,
                items: vec![ti("See the treaty text.", 120.0, 120.0, 95.0, 10.0)],
                adaptive_threshold: 0.1,
            },
            TextLine {
                y: 122.0,
                page: 1,
                items: vec![ti("1", 100.0, 122.0, 4.0, 6.5)],
                adaptive_threshold: 0.1,
            },
        ];
        fold_floating_superscript_lines(&mut lines);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].items.len(), 3);
        assert_eq!(lines[0].items.last().map(|i| i.text.as_str()), Some("12"));
        assert_eq!(lines[2].items[0].text, "1");
    }
}
