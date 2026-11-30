//! Each item's line and order as the renderer lays them out, and its text normalized.

use std::borrow::Cow;
use pdf_inspector::types::{ItemType, TextItem};

/// Where the renderer's pen stands in the text block it is laying out.
#[derive(Default)]
struct Pen {
    has_text_block: bool,
    at: Option<[f64; 2]>,
    direction: Option<[f64; 2]>,
    line_start: Option<[f64; 2]>,
    line_leading_size: Option<f64>,
    line_body_size: Option<f64>,
    line_baseline: Option<[f64; 2]>,
    line_has_small_leading_run: bool,
}

pub(crate) fn assign_renderer_layout(items: &mut [TextItem]) {
    const BASE_MAX_DIST: f64 = 0.8;
    const PARAGRAPH_DIST: f64 = 1.5;
    const SPACE_DIST: f64 = 0.15;
    const SPACE_MAX_DIST: f64 = 0.8;
    let (mut page, mut block, mut line, mut pen) = (None, 0u32, 0u32, Pen::default());
    for item in items {
        if page != Some(item.page) {
            (page, block, line, pen) = (Some(item.page), 0, 0, Pen::default());
        }
        if matches!(&item.item_type, ItemType::Image) {
            block = block.saturating_add(1);
            pen = Pen::default();
            continue;
        }
        if !matches!(&item.item_type, ItemType::Text) {
            continue;
        }
        let Some(fidelity) = item.fidelity.as_ref() else {
            continue;
        };
        let point = [f64::from(fidelity.baseline[0]), f64::from(fidelity.baseline[1])];
        let advance = [f64::from(fidelity.advance[0]), f64::from(fidelity.advance[1])];
        let size = f64::from(fidelity.em[0].hypot(fidelity.em[1])).max(0.001);
        let advance_length = advance[0].hypot(advance[1]);
        let direction = if advance_length > 0.001 {
            [advance[0] / advance_length, advance[1] / advance_length]
        } else {
            pen.direction.unwrap_or([f64::from(fidelity.em[1]) / size, -f64::from(fidelity.em[0]) / size])
        };
        let (mut new_paragraph, mut new_line) = (!pen.has_text_block, pen.at.is_none());
        if let (Some(prior_pen), Some(prior_direction)) = (pen.at, pen.direction) {
            let body_size = pen.line_body_size.unwrap_or(size);
            let small_run = size < body_size * 0.85;
            let scale_size = if small_run { body_size } else { size };
            let delta = [point[0] - prior_pen[0], point[1] - prior_pen[1]];
            let spacing = (direction[0] * delta[0] + direction[1] * delta[1]) / scale_size;
            let base_ref = if small_run || pen.line_baseline.is_some() {
                pen.line_baseline.unwrap_or(prior_pen)
            } else {
                prior_pen
            };
            let base_delta = [point[0] - base_ref[0], point[1] - base_ref[1]];
            let base_offset = (-direction[1] * base_delta[0] + direction[0] * base_delta[1]) / scale_size;
            if direction[0] * prior_direction[0] + direction[1] * prior_direction[1] < 0.999 {
                (new_paragraph, new_line) = (true, true);
            } else if base_offset.abs() < BASE_MAX_DIST {
                new_line = !(spacing.abs() < SPACE_DIST || (-SPACE_MAX_DIST..0.0).contains(&spacing) || (0.0..SPACE_MAX_DIST).contains(&spacing));
            } else if base_offset.abs() <= PARAGRAPH_DIST {
                new_line = true;
                if let Some(start) = pen.line_start {
                    let indent = direction[0] * (point[0] - start[0]) + direction[1] * (point[1] - start[1]);
                    // A raised, smaller line-initial run is a label, not
                    // the paragraph's indentation anchor. Keep its
                    // hanging continuation in the same text block.
                    new_paragraph |= indent > 0.5 && !pen.line_has_small_leading_run;
                }
            } else {
                (new_paragraph, new_line) = (true, true);
            }
        }
        if new_paragraph {
            block = block.saturating_add(1);
            pen.has_text_block = true;
        }
        if new_line {
            line = line.saturating_add(1);
            (pen.line_start, pen.line_leading_size, pen.line_body_size, pen.line_baseline, pen.line_has_small_leading_run) =
                (Some(point), Some(size), Some(size), Some(point), false);
        } else {
            if pen.line_leading_size.is_some_and(|leading| size >= leading * 1.2) {
                pen.line_has_small_leading_run = true;
            }
            if pen.line_body_size.is_none_or(|body| size > body * 1.15) {
                pen.line_body_size = Some(size);
                pen.line_baseline = Some(point);
            }
        }
        if let Some(fidelity) = item.fidelity.as_mut() {
            (fidelity.renderer_line, fidelity.renderer_block) = (line, block);
        }
        (pen.at, pen.direction) = (Some([point[0] + advance[0], point[1] + advance[1]]), Some(direction));
    }
}

#[cfg(test)]
mod tests {
    use super::assign_renderer_layout;
    use pdf_inspector::types::{FidelityTextInfo, ItemType, TextItem};

    fn fidelity_item(text: &str, x: f32, y: f32, adv_x: f32, size: f32) -> TextItem {
        TextItem {
            text: text.to_owned(),
            x,
            y,
            width: adv_x,
            height: size,
            rotation: 0.0,
            advance_known: true,
            font: "Times".to_owned(),
            font_tag: String::new(),
            legacy_symbol_rewrite: false,
            font_size: size,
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
            item_type: ItemType::Text,
            mcid: None,
            baseline_shift: 0.0,
            fidelity: Some(Box::new(FidelityTextInfo {
                text: text.to_owned(),
                font: "Times".to_owned(),
                resource: String::new(),
                flags: 0,
                ascender: 0.8,
                descender: -0.2,
                text_object: 1,
                source_line: 1,
                renderer_line: 0,
                renderer_block: 0,
                text_rise: 0.0,
                baseline: [x, y],
                advance: [adv_x, 0.0],
                em: [0.0, size],
                glyphs: vec![],
            })),
        }
    }

    #[test]
    fn assign_renderer_layout_keeps_superscript_and_following_body_on_same_line() {
        let mut items = vec![
            fidelity_item("See doctrine", 100.0, 500.0, 60.0, 11.0),
            fidelity_item("12", 160.5, 505.5, 7.0, 6.5),
            fidelity_item("in context.", 168.0, 500.0, 55.0, 11.0),
        ];
        assign_renderer_layout(&mut items);
        let l0 = items[0].fidelity.as_ref().unwrap().renderer_line;
        let l1 = items[1].fidelity.as_ref().unwrap().renderer_line;
        let l2 = items[2].fidelity.as_ref().unwrap().renderer_line;
        assert_eq!(l0, l1);
        assert_eq!(l0, l2);
    }
}

pub(crate) fn item_baseline(item: &TextItem) -> f64 {
    item.fidelity.as_ref().map_or(f64::from(item.y), |fidelity| f64::from(item.y - fidelity.descender.min(0.0) * item.font_size))
}

pub(crate) fn normalize_text(value: &str) -> Cow<'_, str> {
    use unicode_normalization::{is_nfc, UnicodeNormalization};
    let needs_zero_width = value.contains('\u{feff}') || value.contains('\u{200b}');
    let needs_nfc = !value.is_ascii() && !is_nfc(value);
    if !needs_zero_width && !needs_nfc {
        return Cow::Borrowed(value);
    }
    if !needs_zero_width {
        return Cow::Owned(value.nfc().collect());
    }
    let mut result = String::with_capacity(value.len());
    let mut characters = value.chars().filter(|character| *character != '\u{feff}').peekable();
    while let Some(character) = characters.next() {
        if character != '\u{200b}' {
            result.push(character);
            continue;
        }
        let mut count = 1;
        while characters.next_if_eq(&'\u{200b}').is_some() {
            count += 1;
        }
        if count >= 2 {
            result.push(' ');
        }
    }
    if needs_nfc {
        Cow::Owned(result.nfc().collect())
    } else {
        Cow::Owned(result)
    }
}
