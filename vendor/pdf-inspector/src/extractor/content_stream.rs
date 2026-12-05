//! PDF content-stream operator state machine.
//!
//! Walks the page's content stream, tracking the graphics state and text
//! matrix, and emits `TextItem`s and `PdfRect`s.

use crate::detector::{analyze_page_content_streams, PageDetectionEvidence};
use crate::text_utils::{decode_text_string, effective_font_size, expand_ligatures};
use crate::tounicode::FontCMaps;
use crate::types::{
    attach_run_coverage, BoldSource, FidelityGlyph, FidelityTextInfo, FontWidthInfo,
    ItemCoverage, ItemType, PageExtraction, PdfLine, PdfRect, RunCoverage, TextItem,
};
use crate::PdfError;
use log::trace;
use lopdf::{Document, Encoding, Object, ObjectId};
use std::borrow::Cow;
use std::collections::HashMap;

use super::fonts::{
    build_font_encodings, build_font_fidelity, build_font_kinds, build_font_widths,
    build_type3_scales, build_type3_y_flips, compute_string_width_ts, extract_fidelity_glyphs,
    extract_text_from_operand, extract_text_from_operand_fidelity, font_style,
    get_font_file2_obj_num, get_operand_bytes, CMapDecisionCache, FontFidelity, FontStyle,
    FontStyleCache,
};
use super::geometry::{
    advanced_tm, estimated_advance_for_glyphs, estimated_advance_ts, normalize_degrees,
    reading_direction, rise_adjusted, scaled_run_geometry, PageRotation, RunGeometry,
};
use super::text_paint::{PaintResources, TextPaint};
use super::underline::UnderlineLine;
use super::word_gaps::{
    is_dependent_sign, offset_takes_spacing_back, tj_gap_thresholds, tj_tracking,
    word_gap_candidate, word_gap_threshold, PenHighWater, PendingWordGaps, WordGapCandidate,
};
use super::xobjects::{expand_page_content, FormWalkBudget, MAX_EXPANDED_OPERATIONS};
use super::{get_number, image_bbox_from_ctm, multiply_matrices};

#[derive(Clone)]
struct FontProducts {
    encodings: crate::types::PageFontEncodings,
    has_gid_fonts: bool,
    widths: crate::types::PageFontWidths,
    kinds: crate::types::PageFontKinds,
    type3_scales: HashMap<String, f32>,
    type3_y_flips: std::collections::HashSet<String>,
    base_names: HashMap<String, String>,
    tounicode_refs: HashMap<String, u32>,
    inline_cmaps: HashMap<String, crate::tounicode::CMapEntry>,
    style_flags: HashMap<String, FontStyle>,
    fidelity: Option<HashMap<String, FontFidelity>>,
}

type FontSetKey = (bool, Vec<(Vec<u8>, usize)>);
type FontIdentity = (usize, Option<Vec<u8>>);

pub(crate) struct FontProductCache {
    style: FontStyleCache,
    sets: HashMap<FontSetKey, FontProducts>,
    /// The first set built from the same fonts, by font and not by resource
    /// name, with a name it gave each font: a producer that names a font
    /// afresh each time it is set (pdf-lib does, with a random suffix) shares
    /// one set of fonts across every page under ever different names.
    by_fonts: HashMap<(bool, Vec<FontIdentity>), (FontSetKey, HashMap<FontIdentity, String>)>,
}

/// A font's resource name reaches its products only as their key, unless the
/// font has no `BaseFont` name: then the resource name stands in for it.
fn font_identity(name: &[u8], font: &lopdf::Dictionary) -> FontIdentity {
    let named = font
        .get(b"BaseFont")
        .ok()
        .is_some_and(|value| value.as_name().is_ok());
    (
        std::ptr::from_ref(font) as usize,
        (!named).then(|| name.to_vec()),
    )
}

/// Each page name's entry, read from the entry its font has under `from`.
fn projected<V: Clone>(map: &HashMap<String, V>, names: &[(String, &String)]) -> HashMap<String, V> {
    names
        .iter()
        .filter_map(|(name, from)| Some((name.clone(), map.get(*from)?.clone())))
        .collect()
}

impl FontProducts {
    /// The same fonts' products under another page's resource names.
    fn projected(&self, names: &[(String, &String)]) -> Self {
        Self {
            encodings: projected(&self.encodings, names),
            has_gid_fonts: self.has_gid_fonts,
            widths: projected(&self.widths, names),
            kinds: projected(&self.kinds, names),
            type3_scales: projected(&self.type3_scales, names),
            type3_y_flips: names
                .iter()
                .filter(|(_, from)| self.type3_y_flips.contains(*from))
                .map(|(name, _)| name.clone())
                .collect(),
            base_names: projected(&self.base_names, names),
            tounicode_refs: projected(&self.tounicode_refs, names),
            inline_cmaps: projected(&self.inline_cmaps, names),
            style_flags: projected(&self.style_flags, names),
            fidelity: self
                .fidelity
                .as_ref()
                .map(|fidelity| projected(fidelity, names)),
        }
    }
}

impl FontProductCache {
    pub(crate) fn new() -> Self {
        Self {
            style: FontStyleCache::new(),
            sets: HashMap::new(),
            by_fonts: HashMap::new(),
        }
    }

    fn get(
        &mut self,
        doc: &Document,
        fonts: &std::collections::BTreeMap<Vec<u8>, &lopdf::Dictionary>,
        cmaps: &FontCMaps,
        fidelity: bool,
    ) -> &FontProducts {
        let key = (
            fidelity,
            fonts
                .iter()
                .map(|(name, font)| (name.clone(), std::ptr::from_ref(*font) as usize))
                .collect::<Vec<_>>(),
        );
        if self.sets.contains_key(&key) {
            return &self.sets[&key];
        }
        let identities = fonts
            .iter()
            .map(|(name, font)| (font_identity(name, font), String::from_utf8_lossy(name).into_owned()))
            .collect::<Vec<_>>();
        let mut distinct = identities.iter().map(|(identity, _)| identity.clone()).collect::<Vec<_>>();
        distinct.sort();
        distinct.dedup();
        let fonts_key = (fidelity, distinct);
        if let Some((first, first_names)) = self.by_fonts.get(&fonts_key) {
            let names = identities
                .iter()
                .map(|(identity, name)| (name.clone(), &first_names[identity]))
                .collect::<Vec<_>>();
            let products = self.sets[first].projected(&names);
            return self.sets.entry(key).or_insert(products);
        }
        self.by_fonts.insert(fonts_key, (key.clone(), identities.into_iter().collect()));

        let (encodings, has_gid_fonts) = build_font_encodings(doc, fonts, cmaps, &mut self.style);
        let widths = build_font_widths(doc, fonts, &mut self.style);
        let kinds = build_font_kinds(fonts);
        let type3_scales = build_type3_scales(doc, fonts);
        let type3_y_flips = build_type3_y_flips(doc, fonts);
        let mut base_names = HashMap::new();
        let mut tounicode_refs = HashMap::new();
        let mut inline_cmaps = HashMap::new();
        let mut style_flags = HashMap::new();
        for (font_name, font) in fonts {
            let resource = String::from_utf8_lossy(font_name).into_owned();
            if let Some(name) = font
                .get(b"BaseFont")
                .ok()
                .and_then(|value| value.as_name().ok())
            {
                base_names.insert(resource.clone(), String::from_utf8_lossy(name).into_owned());
            }
            // Descriptor style flags rescue subset fonts whose BaseFont names
            // are opaque tags the name heuristics can't read. The name (the
            // resource tag for a font without one, which is what an item's
            // `font` falls back to) and the width table are read once here
            // rather than for every run.
            let style = font_style(doc, font, &mut self.style)
                .with_name(base_names.get(&resource).unwrap_or(&resource))
                .with_measured_pitch(widths.get(&resource));
            if style != FontStyle::default() {
                style_flags.insert(resource.clone(), style);
            }
            match font.get(b"ToUnicode") {
                Ok(value) => {
                    if let Ok(reference) = value.as_reference() {
                        tounicode_refs.insert(resource, reference.0);
                    } else if let Object::Stream(stream) = value {
                        let data = stream
                            .decompressed_content()
                            .unwrap_or_else(|_| stream.content.clone());
                        if let Some(entry) =
                            crate::tounicode::build_cmap_entry_from_stream(&data, font, doc, 0)
                        {
                            inline_cmaps.insert(resource, entry);
                        }
                    }
                }
                Err(_) => {
                    if let Some(reference) = get_font_file2_obj_num(doc, font) {
                        tounicode_refs.insert(resource, reference);
                    }
                }
            }
        }
        let font_fidelity = fidelity.then(|| build_font_fidelity(doc, fonts, &mut self.style));
        let products = FontProducts {
            encodings,
            has_gid_fonts,
            widths,
            kinds,
            type3_scales,
            type3_y_flips,
            base_names,
            tounicode_refs,
            inline_cmaps,
            style_flags,
            fidelity: font_fidelity,
        };
        self.sets.entry(key).or_insert(products)
    }
}

fn fidelity_info(
    fonts: Option<&HashMap<String, FontFidelity>>,
    resource: &str,
    text: String,
    text_object: u32,
    source_line: u32,
    text_rise: f32,
    mut glyphs: Vec<FidelityGlyph>,
    combined: [f32; 6],
    font_size: f32,
    type3_scale: f32,
    advance_ts: f32,
) -> Option<Box<FidelityTextInfo>> {
    let fonts = fonts?;
    let font = fonts.get(resource);
    let ascender = font.map_or(1.0, |value| value.ascender);
    let descender = font.map_or(-0.2, |value| value.descender);
    let axis = [combined[0], combined[1]];
    let axis_length = axis[0].hypot(axis[1]);
    let em = [
        combined[2] * font_size * type3_scale,
        combined[3] * font_size * type3_scale,
    ];
    for glyph in &mut glyphs {
        let start = glyph.x0;
        let end = glyph.x1;
        let points = [
            [
                combined[4] + start * axis[0] + descender * em[0],
                combined[5] + start * axis[1] + descender * em[1],
            ],
            [
                combined[4] + start * axis[0] + ascender * em[0],
                combined[5] + start * axis[1] + ascender * em[1],
            ],
            [
                combined[4] + end * axis[0] + descender * em[0],
                combined[5] + end * axis[1] + descender * em[1],
            ],
            [
                combined[4] + end * axis[0] + ascender * em[0],
                combined[5] + end * axis[1] + ascender * em[1],
            ],
        ];
        glyph.x0 = start * axis_length;
        glyph.x1 = end * axis_length;
        glyph.bbox = [
            points
                .iter()
                .map(|point| point[0])
                .fold(f32::INFINITY, f32::min),
            points
                .iter()
                .map(|point| point[1])
                .fold(f32::INFINITY, f32::min),
            points
                .iter()
                .map(|point| point[0])
                .fold(f32::NEG_INFINITY, f32::max),
            points
                .iter()
                .map(|point| point[1])
                .fold(f32::NEG_INFINITY, f32::max),
        ];
    }
    Some(Box::new(FidelityTextInfo {
        text,
        font: font
            .map(|value| value.name.clone())
            .unwrap_or_else(|| resource.to_owned()),
        resource: resource.to_owned(),
        flags: font.map_or(0, |value| value.flags),
        ascender,
        descender,
        text_object,
        source_line,
        renderer_line: 0,
        renderer_block: 0,
        text_rise,
        baseline: [combined[4], combined[5]],
        advance: [advance_ts * axis[0], advance_ts * axis[1]],
        em,
        glyphs,
    }))
}

fn positioned_fidelity_glyphs(
    glyphs: Vec<(String, f32)>,
    horizontal_scale: f32,
) -> Vec<FidelityGlyph> {
    let mut cursor = 0.0;
    glyphs
        .into_iter()
        .map(|(text, advance)| {
            let advance = advance * horizontal_scale;
            let glyph = FidelityGlyph {
                text,
                x0: cursor,
                x1: cursor + advance,
                bbox: [0.0; 4],
            };
            cursor += advance;
            glyph
        })
        .collect()
}

pub(super) fn append_tj_text(current: &mut String, pending_space: &mut bool, text: &str) {
    let Some(first) = text.chars().next() else {
        return;
    };
    let current_has_space = current.chars().next_back().is_some_and(char::is_whitespace);
    let text_has_space = first.is_whitespace();
    if *pending_space && !current_has_space && !text_has_space {
        current.push(' ');
    }
    *pending_space = false;
    if current_has_space && text_has_space {
        current.push_str(&text[first.len_utf8()..]);
    } else {
        current.push_str(text);
    }
}

/// Strip PDF comments (% to end of line) from content stream bytes.
///
/// Some PDF generators (e.g. PD4ML) embed comments in content streams that
/// confuse lopdf's `Content::decode` parser.  Comments inside string literals
/// (parentheses) are NOT stripped — only top-level comments.
pub(super) fn strip_pdf_comments(data: &[u8]) -> Cow<'_, [u8]> {
    // Quick check: if no '%' present, return as-is (common case)
    if !data.contains(&b'%') {
        return Cow::Borrowed(data);
    }

    let mut result = Vec::with_capacity(data.len());
    let mut i = 0;
    let mut in_string = 0i32; // parenthesis nesting depth
    let mut in_hex_string = false;

    while i < data.len() {
        let b = data[i];
        match b {
            // Inside a string literal, a backslash escapes the next byte —
            // `\(`, `\)`, and `\\` must not touch the nesting depth, or a
            // later `%` glyph inside a string gets stripped as a comment,
            // corrupting the stream.
            b'\\' if in_string > 0 => {
                result.push(b);
                if let Some(&next) = data.get(i + 1) {
                    result.push(next);
                    i += 1;
                }
            }
            b'(' if !in_hex_string => {
                in_string += 1;
                result.push(b);
            }
            b')' if !in_hex_string && in_string > 0 => {
                in_string -= 1;
                result.push(b);
            }
            b'<' if in_string == 0 && !in_hex_string => {
                in_hex_string = true;
                result.push(b);
            }
            b'>' if in_hex_string => {
                in_hex_string = false;
                result.push(b);
            }
            b'%' if in_string == 0 && !in_hex_string => {
                // Skip until end of line
                while i < data.len() && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
                // Replace comment with a space to preserve token separation
                result.push(b' ');
                continue; // Don't increment i again
            }
            _ => {
                result.push(b);
            }
        }
        i += 1;
    }

    Cow::Owned(result)
}

fn transform_path_point(x: f32, y: f32, ctm: &[f32; 6]) -> (f32, f32) {
    (
        x * ctm[0] + y * ctm[2] + ctm[4],
        x * ctm[1] + y * ctm[3] + ctm[5],
    )
}

type RuleSegment = ((f32, f32), (f32, f32));
type RuleRect = (f32, f32, f32, f32, [f32; 6]);

/// A thin horizontal or vertical rule between two corners of painted ink,
/// laid on its center line.
fn push_rule(rules: &mut Vec<PdfLine>, page: u32, from: (f32, f32), to: (f32, f32)) {
    if (to.1 - from.1).abs() <= 1.5 {
        rules.push(PdfLine {
            x1: from.0,
            y1: (from.1 + to.1) / 2.0,
            x2: to.0,
            y2: (from.1 + to.1) / 2.0,
            page,
        });
    } else if (to.0 - from.0).abs() <= 1.5 {
        rules.push(PdfLine {
            x1: (from.0 + to.0) / 2.0,
            y1: from.1,
            x2: (from.0 + to.0) / 2.0,
            y2: to.1,
            page,
        });
    }
}

fn paint_rule_strokes(
    rules: &mut Vec<PdfLine>,
    page: u32,
    segments: &mut Vec<RuleSegment>,
    rectangles: &mut Vec<RuleRect>,
    ctm: &[f32; 6],
) {
    for (from, to) in segments.drain(..) {
        push_rule(
            rules,
            page,
            transform_path_point(from.0, from.1, ctm),
            transform_path_point(to.0, to.1, ctm),
        );
    }
    for (x, y, width, height, matrix) in rectangles.drain(..) {
        push_rule(
            rules,
            page,
            transform_path_point(x, y, &matrix),
            transform_path_point(x + width, y + height, &matrix),
        );
    }
}

/// Thin filled shapes are rules; a white fill paints nothing a reader sees.
fn paint_rule_fills(
    rules: &mut Vec<PdfLine>,
    page: u32,
    segments: &mut Vec<RuleSegment>,
    rectangles: &mut Vec<RuleRect>,
    ctm: &[f32; 6],
    white: bool,
) {
    if white {
        segments.clear();
        rectangles.clear();
        return;
    }
    let mut first = 0;
    for end in 1..=segments.len() {
        let path_ends = end == segments.len() || segments[end - 1].1 != segments[end].0;
        if !path_ends {
            continue;
        }
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for &(from, to) in &segments[first..end] {
            for (x, y) in [from, to] {
                let (x, y) = transform_path_point(x, y, ctm);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        if end - first >= 2 {
            push_rule(rules, page, (x0, y0), (x1, y1));
        }
        first = end;
    }
    segments.clear();
    for (x, y, width, height, matrix) in rectangles.drain(..) {
        push_rule(
            rules,
            page,
            transform_path_point(x, y, &matrix),
            transform_path_point(x + width, y + height, &matrix),
        );
    }
}

fn transformed_stroke_width(
    line_width: f32,
    ctm: &[f32; 6],
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
) -> f32 {
    let user_width = line_width.abs();
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len = (dx * dx + dy * dy).sqrt();
    if len <= f32::EPSILON {
        return user_width;
    }

    // PDF stroke width scales perpendicular to the path direction.
    let nx = -dy / len;
    let ny = dx / len;
    let ndx = nx * ctm[0] + ny * ctm[2];
    let ndy = nx * ctm[1] + ny * ctm[3];
    user_width * (ndx * ndx + ndy * ndy).sqrt()
}

/// Number of glyphs a show operand paints: one per code, two bytes per code
/// for CID fonts. Sizes the box of an ActualText span whose font carries no
/// width metrics — the replacement string's length says nothing about what
/// was painted.
pub(crate) fn shown_glyph_count(raw: Option<&[u8]>, font: Option<&FontWidthInfo>) -> usize {
    let code_size = if font.is_some_and(|f| f.is_cid) { 2 } else { 1 };
    raw.map_or(0, |bytes| bytes.len().div_ceil(code_size))
}

/// Advance estimate, in unscaled text-space units, for a string shown with a
/// font that carries no width metrics: half an em per painted code, plus the
/// character spacing per code and the word spacing per single-byte space
/// (code 32), the way the width formula applies them. `em_ts` is the `Tf`
/// size times the Type3 scale where one applies.
pub(crate) fn estimated_string_advance_ts(
    raw: Option<&[u8]>,
    font: Option<&FontWidthInfo>,
    em_ts: f32,
    char_spacing: f32,
    word_spacing: f32,
) -> f32 {
    let Some(bytes) = raw else {
        return 0.0;
    };
    let glyphs = shown_glyph_count(raw, font);
    let spaces = if font.is_some_and(|f| f.is_cid) {
        0
    } else {
        bytes.iter().filter(|&&b| b == b' ').count()
    };
    estimated_advance_for_glyphs(glyphs, em_ts)
        + glyphs as f32 * char_spacing
        + spaces as f32 * word_spacing
}

/// A whitespace-only run painted right after the previous item, waiting for
/// the run that follows it.
///
/// Word-per-`Tj` producers paint the separating space as its own operator,
/// often squeezed with a negative `Tc` until the gap it leaves falls under
/// the word-space thresholds, and whitespace runs never become items. Once
/// the next visible run arrives and both neighbours prove to be same-size
/// alphanumeric text, the previous item gets the trailing space `(for ) Tj`
/// would have carried. Its box is left alone, so the gap stays measurable.
/// Superscripts, signs, joining punctuation and right-to-left runs keep the
/// items other stages already handle. The state belongs to one content
/// stream: a run at a Form XObject boundary is dropped, as before.
#[derive(Clone)]
pub(crate) struct PendingSpace {
    /// Index of the item the run follows.
    after: usize,
    /// Where the run ends on the baseline, and that baseline.
    x_end: f32,
    y: f32,
    em: f32,
}

/// Space runs narrower than this many em are invisible to gap detection:
/// the widest word-space threshold in item merging is 0.13 em for
/// lowercase junctions, and line assembly uses 0.15–0.18 em. Wider runs
/// leave gaps that are detected there, and their items stay untouched.
const SQUEEZED_SPACE_EM: f32 = 0.2;

/// Whether a junction character can take a rescued word space: letters and
/// digits of a left-to-right script.
fn takes_word_space(c: char) -> bool {
    c.is_alphanumeric() && !crate::text_utils::is_rtl_char(c)
}

impl PendingSpace {
    /// Note a whitespace-only run painted at `run` on `page`, when it is a
    /// squeezed space right after the last item. A run continuing a pending
    /// space extends it: several squeezed runs are still one space.
    pub(crate) fn note(
        pending: Option<Self>,
        items: &[TextItem],
        run: &RunGeometry,
        page: u32,
    ) -> Option<Self> {
        let after = items.len().checked_sub(1)?;
        if let Some(mut pending) = pending {
            if pending.after == after
                && run.is_upright()
                && (run.y - pending.y).abs() <= pending.em * 0.2
                && (run.x - pending.x_end).abs() <= pending.em * 0.1
            {
                pending.x_end = pending.x_end.max(run.x + run.width);
                return Some(pending);
            }
        }
        let last = &items[after];
        if last.page != page || !matches!(last.item_type, ItemType::Text) || !last.is_upright() {
            return None;
        }
        if !last.text.chars().last().is_some_and(takes_word_space) {
            return None;
        }
        let em = last.font_size.abs();
        if em <= 0.0 || !run.is_upright() || run.width <= 0.0 {
            return None;
        }
        if run.width >= em * SQUEEZED_SPACE_EM || (run.y - last.y).abs() > em * 0.2 {
            return None;
        }
        // The run must start where the previous item ends: a space painted
        // a column away is layout, not this item's word space.
        let gap = run.x - (last.x + last.width);
        if !(-em * 0.1..=em * 0.5).contains(&gap) {
            return None;
        }
        Some(Self {
            after,
            x_end: run.x + run.width,
            y: run.y,
            em,
        })
    }

    /// The next visible run is about to become an item: give the previous
    /// item its space when the two runs are same-size alphanumeric text
    /// with nothing but the space between them.
    pub(crate) fn resolve(self, items: &mut [TextItem], next: &RunGeometry, text: &str, size: f32) {
        if self.after + 1 != items.len() || !next.is_upright() {
            return;
        }
        if !text.chars().next().is_some_and(takes_word_space) {
            return;
        }
        let em = self.em;
        // A smaller run on a shifted baseline is a script, whose fusion
        // with its body deliberately refuses a spaced edge.
        let ratio = size.abs() / em;
        if !(0.85..=1.0 / 0.85).contains(&ratio) || (next.y - self.y).abs() > em * 0.2 {
            return;
        }
        if !(-em * 0.1..=em * 0.3).contains(&(next.x - self.x_end)) {
            return;
        }
        let last = &mut items[self.after];
        if !last.text.ends_with(char::is_whitespace) {
            last.text.push(' ');
        }
    }
}

/// Reflections from `Tf` or `Tz` inside ActualText can walk the cursor back
/// over painted text or flip its glyph-up axis. Keep those run bounds so
/// cancelled advances cannot hide the replacement item's footprint. Spans
/// without reflection changes retain the existing displacement geometry.
#[derive(Default)]
struct ActualTextBounds {
    first_advance_reflection: Option<bool>,
    first_up_reflection: Option<bool>,
    changed_reflection: bool,
    bounds: Option<[f32; 4]>,
}

impl ActualTextBounds {
    fn reflection_changed(first: &mut Option<bool>, reflection: bool) -> bool {
        if let Some(first) = first {
            *first != reflection
        } else {
            *first = Some(reflection);
            false
        }
    }

    fn include(&mut self, geometry: RunGeometry, scale: f32, font_size: f32, render_mode: i32) {
        // Tf reflects both axes; Tz reflects only the advance axis. Track
        // both: flipping Tf and Tz together still flips glyph-up. A zero
        // scale has no advance direction. Its collapsed outline has no
        // fill area, but stroking it can still paint along the glyph-up axis.
        if scale == 0.0 && !matches!(render_mode, 1 | 2 | 5 | 6) {
            return;
        }
        if font_size != 0.0 {
            if scale != 0.0 {
                self.changed_reflection |= Self::reflection_changed(
                    &mut self.first_advance_reflection,
                    font_size.is_sign_negative() ^ scale.is_sign_negative(),
                );
            }
            self.changed_reflection |= Self::reflection_changed(
                &mut self.first_up_reflection,
                font_size.is_sign_negative(),
            );
        }
        let run = [
            geometry.x,
            geometry.y,
            geometry.x + geometry.width,
            geometry.y + geometry.height,
        ];
        self.bounds = Some(match self.bounds {
            Some(bounds) => [
                bounds[0].min(run[0]),
                bounds[1].min(run[1]),
                bounds[2].max(run[2]),
                bounds[3].max(run[3]),
            ],
            None => run,
        });
    }

    fn apply_to(&self, geometry: &mut RunGeometry) {
        if self.changed_reflection {
            if let Some([x1, y1, x2, y2]) = self.bounds {
                geometry.x = x1;
                geometry.y = y1;
                geometry.width = x2 - x1;
                geometry.height = y2 - y1;
            }
        }
    }
}

/// Switches of one page's text extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextExtractionOptions {
    /// Keep invisible (Tr 3) text instead of skipping it.
    pub(crate) include_invisible: bool,
    /// Read bold from the weight class too — see
    /// `PositionOptions::bold_from_weight`.
    pub(crate) bold_from_weight: bool,
    /// The weight class from which `bold_from_weight` reads bold — see
    /// `PositionOptions::bold_weight_threshold`.
    pub(crate) bold_weight_threshold: u16,
    /// Return, per run, the codes shown through each font's CMap and how
    /// many of them the CMap had no entry for (see `RunCoverage`). Off for
    /// the passes whose caller discards it — the region and position
    /// readers, a document-wide pass gathering folio evidence — which then
    /// neither gather the runs nor sum them.
    pub(crate) cmap_coverage: bool,
}

impl Default for TextExtractionOptions {
    fn default() -> Self {
        Self {
            include_invisible: false,
            bold_from_weight: false,
            bold_weight_threshold: DEFAULT_BOLD_WEIGHT_THRESHOLD,
            cmap_coverage: false,
        }
    }
}

/// Weight class from which `bold_from_weight` reads `is_bold` unless told
/// otherwise: SemiBold and heavier.
pub(crate) const DEFAULT_BOLD_WEIGHT_THRESHOLD: u16 = 600;

/// `PositionOptions::bold_from_weight`: every item whose weight class is
/// `threshold` or more is bold, on the weight class's account unless the
/// font's name or flags already said so. Runs are merged after this, so a
/// run the weight makes bold stays apart from its plain neighbours the way
/// a run whose name says bold does, and runs of different weight that agree
/// on the verdict merge as usual.
pub(crate) fn read_bold_from_weight(items: &mut [TextItem], threshold: u16) {
    for item in items {
        if item.font_weight.is_some_and(|weight| weight >= threshold) {
            item.is_bold = true;
            item.bold_source = BoldSource::first(item.bold_source, Some(BoldSource::WeightClass));
        }
    }
}

/// The page reading without its run coverage — the shape the extraction
/// tests take apart.
#[cfg(test)]
type TestPageReading = (
    PageExtraction,
    bool,
    PageRotation,
    bool,
    PageDetectionEvidence,
);

#[cfg(test)]
fn drop_run_coverage(
    (extraction, has_gid_fonts, rotation, skipped_invisible, _coverage, detection): (
        PageExtraction,
        bool,
        PageRotation,
        bool,
        Vec<RunCoverage>,
        PageDetectionEvidence,
    ),
) -> TestPageReading {
    (extraction, has_gid_fonts, rotation, skipped_invisible, detection)
}

/// [`extract_page_text_items_with_options`] with only `include_invisible`
/// set — the shape the extraction tests drive pages through.
#[cfg(test)]
pub(crate) fn extract_page_text_items(
    doc: &Document,
    page_id: ObjectId,
    page_num: u32,
    font_cmaps: &FontCMaps,
    include_invisible: bool,
    font_cache: &mut FontProductCache,
    form_budget: &mut FormWalkBudget,
) -> Result<
    (
        PageExtraction,
        bool,
        PageRotation,
        bool,
        PageDetectionEvidence,
    ),
    PdfError,
> {
    extract_page_text_items_impl(
        doc,
        page_id,
        page_num,
        font_cmaps,
        TextExtractionOptions {
            include_invisible,
            ..TextExtractionOptions::default()
        },
        font_cache,
        form_budget,
        true,
        true,
        false,
    )
    .map(drop_run_coverage)
}

#[cfg(test)]
pub(crate) fn extract_page_text_items_raw(
    doc: &Document,
    page_id: ObjectId,
    page_num: u32,
    font_cmaps: &FontCMaps,
    include_invisible: bool,
    font_cache: &mut FontProductCache,
    form_budget: &mut FormWalkBudget,
) -> Result<
    (
        PageExtraction,
        bool,
        PageRotation,
        bool,
        PageDetectionEvidence,
    ),
    PdfError,
> {
    extract_page_text_items_impl(
        doc,
        page_id,
        page_num,
        font_cmaps,
        TextExtractionOptions {
            include_invisible,
            ..TextExtractionOptions::default()
        },
        font_cache,
        form_budget,
        false,
        false,
        false,
    )
    .map(drop_run_coverage)
}

#[cfg(test)]
pub(crate) fn extract_page_text_items_fidelity(
    doc: &Document,
    page_id: ObjectId,
    page_num: u32,
    font_cmaps: &FontCMaps,
    include_invisible: bool,
    font_cache: &mut FontProductCache,
    form_budget: &mut FormWalkBudget,
) -> Result<
    (
        PageExtraction,
        bool,
        PageRotation,
        bool,
        PageDetectionEvidence,
    ),
    PdfError,
> {
    extract_page_text_items_impl(
        doc,
        page_id,
        page_num,
        font_cmaps,
        TextExtractionOptions {
            include_invisible,
            ..TextExtractionOptions::default()
        },
        font_cache,
        form_budget,
        false,
        false,
        true,
    )
    .map(drop_run_coverage)
}

/// Returns `(page_extraction, has_gid_fonts, page_rotation, skipped_invisible,
/// run_coverage)` where `has_gid_fonts` indicates the page uses fonts with
/// unresolvable gid-encoded glyphs, `page_rotation` says whether (and which
/// way) the coordinate frame was turned so predominantly rotated text reads
/// along +x — region boxes must follow it (see `PageRotation`) —
/// `skipped_invisible` reports that invisible (Tr 3) text was present but
/// suppressed — callers can use it to decide whether an `include_invisible`
/// retry could recover anything at all — and `run_coverage` gives, per run
/// of text, the codes the run showed through its font's CMap and how many
/// of them the CMap had no entry for, with the run's geometry in the
/// items' frame so a caller that leaves runs out can leave their codes
/// out too.
pub(crate) fn extract_page_text_items_with_options(
    doc: &Document,
    page_id: ObjectId,
    page_num: u32,
    font_cmaps: &FontCMaps,
    options: TextExtractionOptions,
    font_cache: &mut FontProductCache,
    form_budget: &mut FormWalkBudget,
) -> Result<(PageExtraction, bool, PageRotation, bool, Vec<RunCoverage>), PdfError> {
    extract_page_text_items_impl(
        doc,
        page_id,
        page_num,
        font_cmaps,
        options,
        font_cache,
        form_budget,
        true,
        true,
        false,
    )
    .map(
        |(extraction, has_gid_fonts, rotation, skipped_invisible, coverage, _)| {
            (extraction, has_gid_fonts, rotation, skipped_invisible, coverage)
        },
    )
}

#[derive(Default, Clone)]
struct ItemStream {
    items: Vec<TextItem>,
    clips: Vec<Option<super::clip_boundaries::ClipRect>>,
    pending_space: Option<PendingSpace>,
    pending_word_gaps: Option<PendingWordGaps>,
    rtl_visual_candidates: Vec<usize>,
    rtl_logical_runs: Vec<usize>,
    rtl_visual_runs: Vec<usize>,
    logical_text_items: Vec<usize>,
}

impl ItemStream {
    fn resolve_word_gaps(&mut self, tm: &[f32; 6], ctm: &[f32; 6]) {
        if let Some(pending) = self.pending_word_gaps.take() {
            pending.resolve(&mut self.items, tm, ctm);
        }
    }

    fn finalize_clipped_and_rtl(
        &mut self,
        coverage: &mut ItemCoverage,
        page_num: u32,
    ) -> (bool, Vec<bool>) {
        // Decide the storage order of the page's RTL runs while candidate
        // indexes are still valid; merge_text_items below reads visual-order
        // lines back into logical order as it merges them. Runs painted
        // wholly outside their clip do not decide storage order.
        let (rtl_visual_candidates, rtl_logical_ops, rtl_visual_ops) = {
            let on_page = |index: usize| {
                !super::clip_boundaries::excluded_by_clip(&self.items[index], self.clips[index])
            };
            (
                self.rtl_visual_candidates
                    .iter()
                    .copied()
                    .filter(|&index| on_page(index))
                    .collect::<Vec<usize>>(),
                self.rtl_logical_runs
                    .iter()
                    .filter(|&&index| on_page(index))
                    .count() as u32,
                self.rtl_visual_runs
                    .iter()
                    .filter(|&&index| on_page(index))
                    .count() as u32,
            )
        };
        let visual_rtl = crate::text_utils::fix_visual_order_rtl(
            &mut self.items,
            &rtl_visual_candidates,
            rtl_logical_ops,
            rtl_visual_ops,
            &self.logical_text_items,
        );
        let mut replaced_text = vec![false; self.items.len()];
        for &index in &self.logical_text_items {
            if let Some(flag) = replaced_text.get_mut(index) {
                *flag = true;
            }
        }
        let dropped = super::clip_boundaries::drop_clipped_away_runs(
            &mut self.items,
            &mut self.clips,
            &mut replaced_text,
            coverage,
        );
        if dropped > 0 {
            log::debug!("page {page_num}: {dropped} text run(s) painted outside their clip left out");
        }
        (visual_rtl, replaced_text)
    }
}

fn sync_visible_push(
    visible: &ItemStream,
    inv: &mut Option<(ItemStream, CMapDecisionCache)>,
    has_confirmed_visible_text: &mut bool,
    shown_clip: Option<super::clip_boundaries::ClipRect>,
    from_len: usize,
    is_logical_text: bool,
) {
    let added = &visible.items[from_len..];
    if added.iter().any(|item| {
        !matches!(item.item_type, ItemType::Image)
            && !item.text.trim().is_empty()
            && !super::clip_boundaries::excluded_by_clip(item, shown_clip)
    }) {
        *has_confirmed_visible_text = true;
        *inv = None;
        return;
    }
    if let Some((inv_stream, _)) = inv {
        for item in added {
            if is_logical_text {
                inv_stream.logical_text_items.push(inv_stream.items.len());
            }
            inv_stream.items.push(item.clone());
        }
    }
}

fn apply_post_merges(
    items: Vec<TextItem>,
    clips: &[Option<super::clip_boundaries::ClipRect>],
    visual_rtl: bool,
    replaced_text: &[bool],
    merge_text: bool,
    merge_scripts: bool,
    page_rotation: PageRotation,
) -> Vec<TextItem> {
    let items = if merge_text {
        if page_rotation == PageRotation::Upright {
            super::merge_text_items_with_clips(items, clips, visual_rtl, replaced_text)
        } else {
            // Clips use the original page frame; rotated-page correction is an
            // intentionally unsupported provenance case.
            super::merge_text_items_with_clips(items, &[], visual_rtl, replaced_text)
        }
    } else {
        items
    };
    if merge_scripts {
        super::merge_subscript_items(items)
    } else {
        items
    }
}

/// [`extract_page_text_items_with_options`] with the page's run coverage
/// and, for `fidelity`, its detection evidence from the same decoded
/// content. `merge_text` and `merge_scripts` select the layout merges; the
/// fidelity reading keeps runs as shown.
pub(crate) fn extract_page_text_items_impl(
    doc: &Document,
    page_id: ObjectId,
    page_num: u32,
    font_cmaps: &FontCMaps,
    options: TextExtractionOptions,
    font_cache: &mut FontProductCache,
    form_budget: &mut FormWalkBudget,
    merge_text: bool,
    merge_scripts: bool,
    fidelity: bool,
) -> Result<
    (
        PageExtraction,
        bool,
        PageRotation,
        bool,
        Vec<RunCoverage>,
        PageDetectionEvidence,
    ),
    PdfError,
> {
    let mut lopdf_encodings = HashMap::new();
    let shared_encodings = HashMap::new();
    extract_page_text_items_with_caches(
        doc,
        page_id,
        page_num,
        font_cmaps,
        options,
        font_cache,
        &shared_encodings,
        &mut lopdf_encodings,
        form_budget,
        merge_text,
        merge_scripts,
        fidelity,
        fidelity,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_page_text_items_with_caches<'a>(
    doc: &'a Document,
    page_id: ObjectId,
    page_num: u32,
    font_cmaps: &FontCMaps,
    options: TextExtractionOptions,
    font_cache: &mut FontProductCache,
    shared_encodings: &HashMap<usize, Option<Encoding<'a>>>,
    lopdf_encodings: &mut HashMap<usize, Option<Encoding<'a>>>,
    form_budget: &mut FormWalkBudget,
    merge_text: bool,
    merge_scripts: bool,
    fidelity: bool,
    need_detection: bool,
) -> Result<
    (
        PageExtraction,
        bool,
        PageRotation,
        bool,
        Vec<RunCoverage>,
        PageDetectionEvidence,
    ),
    PdfError,
> {
    let include_invisible = options.include_invisible;
    let mut visible = ItemStream::default();
    let mut inv: Option<(ItemStream, CMapDecisionCache)> = None;
    let mut has_confirmed_visible_text = false;
    let mut rects: Vec<PdfRect> = Vec::new();
    let mut clip_rects: Vec<PdfRect> = Vec::new();
    let mut lines: Vec<PdfLine> = Vec::new();
    let mut painted_rules: Vec<PdfLine> = Vec::new();
    let mut underline_lines: Vec<UnderlineLine> = Vec::new();

    // Path construction state for m/l/h → S/s line extraction
    let mut path_subpath_start: Option<(f32, f32)> = None;
    let mut path_current: Option<(f32, f32)> = None;
    let mut pending_lines: Vec<(f32, f32, f32, f32)> = Vec::new();
    // Completed subpaths (each a vec of line segments) for f/f* rect extraction
    let mut pending_subpaths: Vec<Vec<(f32, f32, f32, f32)>> = Vec::new();
    let mut fill_rects: Vec<PdfRect> = Vec::new();
    // `re` rects awaiting a paint operator. Underline detection must only
    // see painted rects: a `re W n` clip path or `re n` no-op draws nothing
    // on the page, so treating every `re` as ink would underline text that
    // merely sits near an invisible clip boundary.
    let mut pending_re_rects: Vec<PdfRect> = Vec::new();
    let mut painted_rects: Vec<PdfRect> = Vec::new();
    // Separator detection consumes the same decoded/expanded operation stream.
    // Keep its path semantics independent from the table/underline machinery.
    let mut rule_current = None;
    let mut rule_start = None;
    let mut rule_segments: Vec<RuleSegment> = Vec::new();
    let mut rule_rectangles: Vec<RuleRect> = Vec::new();

    // Decode page and nested Form content before building font state. Form
    // resources are qualified while their operations are inlined, so every
    // text-show operation below travels through this one interpreter.
    let page_fonts = doc.get_page_fonts(page_id).unwrap_or_default();
    let mut raw_content = Vec::new();
    let mut stream_ranges = Vec::new();
    for content_id in doc.get_page_contents(page_id) {
        let Ok(Object::Stream(stream)) = doc.get_object(content_id) else {
            continue;
        };
        let content = stream.get_plain_content_with_limit(
            super::content_decode::MAX_PAGE_CONTENT_BYTES.saturating_sub(raw_content.len()),
        )?;
        let start = raw_content.len();
        raw_content.extend_from_slice(&content);
        stream_ranges.push(start..raw_content.len());
        raw_content.push(b'\n');
    }
    let detection = (fidelity && need_detection)
        .then(|| {
            analyze_page_content_streams(
                doc,
                page_id,
                stream_ranges
                    .iter()
                    .map(|range| &raw_content[range.clone()]),
            )
        })
        .unwrap_or_default();
    let content_data = strip_pdf_comments(&raw_content);
    let content = match super::content_decode::decode_content_bounded(
        &content_data,
        super::content_decode::MAX_PAGE_OPERATIONS,
    )? {
        Some(content) => content,
        None => {
            log::warn!(
                "page {page_num}: skipping extraction because content exceeds the operation limit"
            );
            return Ok((
                (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
                false,
                PageRotation::Upright,
                false,
                Vec::new(),
                detection,
            ));
        }
    };
    drop(content_data);
    drop(raw_content);
    let expanded = expand_page_content(doc, page_id, content.operations, page_fonts, form_budget);
    if expanded.exceeded_limit {
        log::warn!(
            "page {}: skipping extraction — expanded content exceeds {} operations",
            page_num,
            MAX_EXPANDED_OPERATIONS
        );
        return Ok((
            (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            false,
            PageRotation::Upright,
            false,
            Vec::new(),
            detection,
        ));
    }
    if expanded.form_truncated {
        log::warn!("page {page_num}: Form XObject expansion was truncated");
    }
    let fonts = expanded.fonts;
    let font_names = expanded.font_names;
    let xobjects = expanded.images;
    let operations = expanded.operations;

    let products = font_cache.get(doc, &fonts, font_cmaps, fidelity);
    let font_encodings = &products.encodings;
    let has_gid_fonts = products.has_gid_fonts;
    let font_widths = &products.widths;
    let font_kinds = &products.kinds;
    let type3_scales = &products.type3_scales;
    let type3_y_flips = &products.type3_y_flips;
    let mut paint_resources = PaintResources::default();
    paint_resources.add(doc, &expanded.paint_resources);
    let paintable_fonts: std::collections::HashSet<String> = fonts
        .iter()
        .filter(|(_, font)| {
            font.get(b"Subtype")
                .ok()
                .and_then(|o| o.as_name().ok())
                .is_some_and(|subtype| {
                    matches!(subtype, b"Type0" | b"Type1" | b"MMType1" | b"TrueType")
                })
        })
        .map(|(name, _)| String::from_utf8_lossy(name).into_owned())
        .collect();
    let font_base_names = &products.base_names;
    let font_tounicode_refs = &products.tounicode_refs;
    let inline_cmaps = &products.inline_cmaps;
    let font_styles = &products.style_flags;
    let font_fidelity = &products.fidelity;

    // Reuse document-level pre-resolved encodings first, falling back to the
    // worker-local map for any Form XObject fonts not in page resources.
    for font_dict in fonts.values() {
        let ptr = std::ptr::from_ref(*font_dict) as usize;
        if !shared_encodings.contains_key(&ptr) {
            lopdf_encodings
                .entry(ptr)
                .or_insert_with(|| font_dict.get_font_encoding(doc).ok());
        }
    }
    let encoding_cache = super::fonts::BorrowedEncodings(
        fonts
            .iter()
            .filter_map(|(font_name, font_dict)| {
                let ptr = std::ptr::from_ref(*font_dict) as usize;
                let enc = shared_encodings
                    .get(&ptr)
                    .or_else(|| lopdf_encodings.get(&ptr))?
                    .as_ref()?;
                Some((String::from_utf8_lossy(font_name).into_owned(), enc))
            })
            .collect(),
    );

    let mut cmap_decisions = CMapDecisionCache::new();

    // Graphics state tracking
    let mut ctm = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0]; // Current Transformation Matrix
    let mut text_rendering_mode: i32 = 0; // 0=fill, 1=stroke, 2=fill+stroke, 3=invisible
                                          // Invisible (Tr 3) text was present but suppressed — reported to callers
                                          // so an include_invisible retry is attempted only when it can recover.
    let mut skipped_invisible = false;
    let mut line_width: f32 = 1.0;
    let mut text_paint = TextPaint::default();
    // The fill colour is graphics state too: white text on the page shows
    // nothing, and a form invoked under it inherits the white.
    let mut fill_is_white = false;
    #[derive(Clone)]
    struct SavedGraphicsState {
        ctm: [f32; 6],
        text_rendering_mode: i32,
        line_width: f32,
        text_paint: TextPaint,
        fill_is_white: bool,
        char_spacing: f32,
        word_spacing: f32,
        horizontal_scale: f32,
        text_rise: f32,
        text_leading: f32,
        current_font: String,
        current_font_name: String,
        current_font_size: f32,
    }
    let mut gstate_stack: Vec<SavedGraphicsState> = Vec::new();

    // Text state tracking
    let mut current_font = String::new();
    let mut current_font_name = String::new();
    let mut current_font_size: f32 = 12.0;
    let mut cur_font_width: Option<&FontWidthInfo> = None;
    let mut cur_type3_scale: f32 = 1.0;
    let mut cur_type3_y_flip: bool = false;
    let mut cur_font_base_name: Option<&str> = None;
    let mut text_leading: f32 = 0.0; // TL parameter (in text-space units)
    let mut char_spacing: f32 = 0.0; // Tc parameter (extra spacing per character, unscaled)
    let mut word_spacing: f32 = 0.0; // Tw parameter (extra spacing per space char, unscaled)
    let mut horizontal_scale: f32 = 1.0; // Tz, stored as a ratio
    let mut text_rise: f32 = 0.0; // Ts parameter (baseline shift for super/subscripts, unscaled)
    let mut text_matrix = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut line_matrix = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut in_text_block = false;
    let mut text_object_index = 0u32;
    let mut source_line_index = 0u32;
    let mut source_line_has_text = false;

    // Track text direction votes. For each shown run, if |combined[0]| >=
    // |combined[1]| the text runs horizontally (normal); otherwise it is
    // rotated ~90°, one way or the other (see `RotationVotes::cast`).
    let mut rotation_votes = RotationVotes::default();

    // Marked content tracking: (ActualText, MCID) per nesting level
    struct MarkedContentEntry {
        actual_text: Option<String>,
        mcid: Option<i64>,
    }
    let mut marked_content_stack: Vec<MarkedContentEntry> = Vec::new();
    let mut suppress_glyph_extraction = false;
    let mut actual_text_start_tm: Option<[f32; 6]> = None; // text matrix at BDC entry
    let mut actual_text_glyph_tm: Option<[f32; 6]> = None; // text matrix at first glyph inside BDC
                                                           // Text rise in effect at each captured matrix — the item must render at
                                                           // the rise of its GLYPHS, not whatever rise is set by EMC time.
    let mut actual_text_start_scale: f32 = 1.0;
    let mut actual_text_glyph_scale: Option<f32> = None;
    let mut actual_text_start_rise: f32 = 0.0;
    let mut actual_text_glyph_rise: Option<f32> = None;
    let mut actual_text_glyph_font: Option<String> = None; // font that painted the span's first glyph
    let mut actual_text_glyph_font_size: Option<f32> = None; // `Tf` size in force for that glyph, sign included
    let mut actual_text_glyph_paint: Option<TextPaint> = None; // paint state in force for that glyph
    let mut actual_text_glyphs_measured: bool = true; // every painted font had width metrics
    let mut actual_text_estimate_ts: f32 = 0.0; // estimate accumulated per painted run, its own size and spacing
                                                // Glyphs painted inside the current ActualText span: sizes the span's box
                                                // when its font has no width metrics.
    let mut actual_text_glyph_count: usize = 0;
    let mut actual_text_bounds = ActualTextBounds::default();
    /// Get the innermost MCID from the marked content stack.
    fn current_mcid(stack: &[MarkedContentEntry]) -> Option<i64> {
        stack.iter().rev().find_map(|e| e.mcid)
    }

    let mut clips = super::clip_boundaries::ClipTracker::default();
    // The CMap coverage of each item, parallel to `visible.items` like its clip.
    let mut item_coverage: ItemCoverage = Vec::new();
    let mut shown_clip = None;
    for op in &operations {
        visible.clips.resize(visible.items.len(), shown_clip);
        if let Some((inv_stream, _)) = &mut inv {
            inv_stream.clips.resize(inv_stream.items.len(), shown_clip);
        }
        attach_run_coverage(&mut item_coverage, visible.items.len(), || {
            cmap_decisions.take_run_coverage()
        });
        clips.observe(&op.operator, &op.operands, ctm);
        shown_clip = match op.operator.as_str() {
            "Tj" | "TJ" | "'" | "\"" => clips.rect(),
            _ => None,
        };
        text_paint.observe(&op.operator, &op.operands, &paint_resources);
        trace!("{} {:?}", op.operator, op.operands);
        let mut operator = op.operator.as_str();
        let mut quote_operand = None;
        if operator == "\"" && !in_text_block {
            // Outside a text object `"` is ignored, spacing and all, as
            // `Tj` and `TJ` are.
            continue;
        }
        if operator == "\"" && op.operands.len() >= 3 {
            word_spacing = get_number(&op.operands[0]).unwrap_or(word_spacing);
            char_spacing = get_number(&op.operands[1]).unwrap_or(char_spacing);
            quote_operand = op.operands.get(2);
            operator = "'";
        }
        match operator {
            "_FormBoundary" => {
                // Inlined forms have their own word-gap provenance, including empty forms.
                visible.pending_word_gaps = None;
                if let Some((inv_stream, _)) = &mut inv {
                    inv_stream.pending_word_gaps = None;
                }
            }
            "q" => {
                // Save graphics state
                gstate_stack.push(SavedGraphicsState {
                    ctm,
                    text_rendering_mode,
                    line_width,
                    text_paint: text_paint.clone(),
                    fill_is_white,
                    char_spacing,
                    word_spacing,
                    horizontal_scale,
                    text_rise,
                    text_leading,
                    current_font: current_font.clone(),
                    current_font_name: current_font_name.clone(),
                    current_font_size,
                });
            }
            "Q" => {
                // Restore graphics state
                if let Some(saved) = gstate_stack.pop() {
                    ctm = saved.ctm;
                    text_rendering_mode = saved.text_rendering_mode;
                    line_width = saved.line_width;
                    text_paint = saved.text_paint;
                    fill_is_white = saved.fill_is_white;
                    char_spacing = saved.char_spacing;
                    word_spacing = saved.word_spacing;
                    horizontal_scale = saved.horizontal_scale;
                    text_rise = saved.text_rise;
                    text_leading = saved.text_leading;
                    current_font = saved.current_font;
                    current_font_name = saved.current_font_name;
                    current_font_size = saved.current_font_size;
                    cur_font_width = font_widths.get(&current_font);
                    cur_type3_scale = type3_scales.get(&current_font).copied().unwrap_or(1.0);
                    cur_type3_y_flip = type3_y_flips.contains(&current_font);
                    cur_font_base_name = font_base_names.get(&current_font).map(String::as_str);
                }
            }
            "cm" => {
                // Concatenate matrix to CTM
                if op.operands.len() >= 6 {
                    let new_matrix = [
                        get_number(&op.operands[0]).unwrap_or(1.0),
                        get_number(&op.operands[1]).unwrap_or(0.0),
                        get_number(&op.operands[2]).unwrap_or(0.0),
                        get_number(&op.operands[3]).unwrap_or(1.0),
                        get_number(&op.operands[4]).unwrap_or(0.0),
                        get_number(&op.operands[5]).unwrap_or(0.0),
                    ];
                    ctm = multiply_matrices(&new_matrix, &ctm);
                }
            }
            "w" => {
                if let Some(width) = op.operands.first().and_then(get_number) {
                    line_width = width;
                }
            }
            "g" => {
                if let Some(gray) = op.operands.first().and_then(get_number) {
                    fill_is_white = gray > 0.95;
                }
            }
            "rg" => {
                if op.operands.len() >= 3 {
                    let r = get_number(&op.operands[0]).unwrap_or(0.0);
                    let g = get_number(&op.operands[1]).unwrap_or(0.0);
                    let b = get_number(&op.operands[2]).unwrap_or(0.0);
                    fill_is_white = r > 0.95 && g > 0.95 && b > 0.95;
                }
            }
            "k" => {
                if op.operands.len() >= 4 {
                    let c = get_number(&op.operands[0]).unwrap_or(1.0);
                    let m = get_number(&op.operands[1]).unwrap_or(1.0);
                    let y = get_number(&op.operands[2]).unwrap_or(1.0);
                    let k = get_number(&op.operands[3]).unwrap_or(1.0);
                    fill_is_white = c < 0.05 && m < 0.05 && y < 0.05 && k < 0.05;
                }
            }
            "sc" | "scn" => {
                let nums: Vec<f32> = op.operands.iter().filter_map(get_number).collect();
                match nums.len() {
                    3 => {
                        fill_is_white = nums[0] > 0.95 && nums[1] > 0.95 && nums[2] > 0.95;
                    }
                    4 => {
                        fill_is_white =
                            nums[0] < 0.05 && nums[1] < 0.05 && nums[2] < 0.05 && nums[3] < 0.05;
                    }
                    _ => fill_is_white = false,
                }
            }
            "BT" => {
                // Begin text block
                in_text_block = true;
                text_object_index = text_object_index.saturating_add(1);
                source_line_index = source_line_index.saturating_add(1);
                source_line_has_text = false;
                text_matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
                line_matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            }
            "ET" => {
                // End text block. A wide-spaced boundary string is continued
                // within its text object; a later object's geometry is
                // unrelated to it.
                in_text_block = false;
                visible.pending_word_gaps = None;
                if let Some((inv_stream, _)) = &mut inv {
                    inv_stream.pending_word_gaps = None;
                }
            }
            "Tf" => {
                // Set font and size
                if op.operands.len() >= 2 {
                    if let Ok(name) = op.operands[0].as_name() {
                        current_font = String::from_utf8_lossy(name).to_string();
                        current_font_name = font_names
                            .get(&current_font)
                            .cloned()
                            .unwrap_or_else(|| current_font.clone());
                        cur_font_width = font_widths.get(&current_font);
                        cur_type3_scale = type3_scales.get(&current_font).copied().unwrap_or(1.0);
                        cur_type3_y_flip = type3_y_flips.contains(&current_font);
                        cur_font_base_name = font_base_names.get(&current_font).map(String::as_str);
                    }
                    if let Ok(size) = op.operands[1].as_f32() {
                        current_font_size = size;
                    } else if let Ok(size) = op.operands[1].as_i64() {
                        current_font_size = size as f32;
                    }
                }
            }
            "TL" => {
                // Set text leading (used by T*, ', and " operators)
                if let Some(tl) = op.operands.first().and_then(get_number) {
                    text_leading = tl;
                }
            }
            "Tr" => {
                // Set text rendering mode (3 = invisible / OCR overlay)
                if let Some(mode) = op.operands.first().and_then(get_number) {
                    text_rendering_mode = mode as i32;
                }
            }
            "Tc" => {
                // Set character spacing (extra space added after each character)
                if let Some(tc) = op.operands.first().and_then(get_number) {
                    char_spacing = tc;
                }
            }
            "Tw" => {
                // Set word spacing (extra space added for each space character)
                if let Some(tw) = op.operands.first().and_then(get_number) {
                    word_spacing = tw;
                }
            }
            "Tz" => {
                if let Some(scale) = op.operands.first().and_then(get_number) {
                    if scale.is_finite() {
                        horizontal_scale = scale / 100.0;
                    }
                }
            }
            "Ts" => {
                // Set text rise (baseline shift for superscripts/subscripts)
                if let Some(ts) = op.operands.first().and_then(get_number) {
                    text_rise = ts;
                }
            }
            "Td" | "TD" => {
                // Move text position: TLM = T(tx,ty) × TLM; Tm = TLM
                // tx,ty are in text space — must be scaled by the text line matrix
                if op.operands.len() >= 2 {
                    if source_line_has_text {
                        source_line_index = source_line_index.saturating_add(1);
                        source_line_has_text = false;
                    }
                    let tx = get_number(&op.operands[0]).unwrap_or(0.0);
                    let ty = get_number(&op.operands[1]).unwrap_or(0.0);
                    line_matrix[4] += tx * line_matrix[0] + ty * line_matrix[2];
                    line_matrix[5] += tx * line_matrix[1] + ty * line_matrix[3];
                    text_matrix = line_matrix;
                    if op.operator == "TD" {
                        text_leading = -ty;
                    }
                }
            }
            "Tm" => {
                // Set text matrix
                if op.operands.len() >= 6 {
                    if source_line_has_text {
                        source_line_index = source_line_index.saturating_add(1);
                        source_line_has_text = false;
                    }
                    for (i, operand) in op.operands.iter().take(6).enumerate() {
                        text_matrix[i] =
                            get_number(operand).unwrap_or(if i == 0 || i == 3 { 1.0 } else { 0.0 });
                    }
                    line_matrix = text_matrix;
                }
            }
            "T*" => {
                // Move to start of next line: equivalent to 0 -TL Td
                source_line_index = source_line_index.saturating_add(1);
                source_line_has_text = false;
                let tl = text_leading;
                line_matrix[4] += (-tl) * line_matrix[2]; // Usually 0 for non-rotated text
                line_matrix[5] += (-tl) * line_matrix[3];
                text_matrix = line_matrix;
            }
            "Tj" => {
                // Show text string
                if in_text_block && !op.operands.is_empty() {
                    source_line_has_text = true;
                    // Where this run starts says whether the run before it, a
                    // wide-spaced boundary string, had its spacing taken back.
                    // An empty show paints nothing and decides nothing.
                    if get_operand_bytes(&op.operands[0]).is_some_and(|raw| !raw.is_empty()) {
                        visible.resolve_word_gaps(&text_matrix, &ctm);
                        if let Some((inv_stream, _)) = &mut inv {
                            inv_stream.resolve_word_gaps(&text_matrix, &ctm);
                        }
                    }
                    // Advance text matrix regardless of visibility
                    let w_ts_opt = cur_font_width.and_then(|fi| {
                        get_operand_bytes(&op.operands[0]).map(|raw| {
                            compute_string_width_ts(
                                raw,
                                fi,
                                current_font_size,
                                char_spacing,
                                word_spacing,
                            )
                        })
                    });
                    let glyph_count = shown_glyph_count(
                        get_operand_bytes(&op.operands[0]),
                        cur_font_width,
                    );
                    let em_ts = current_font_size * cur_type3_scale;
                    // Without width metrics the cursor moves by the same
                    // estimate the run's box carries, so following runs do
                    // not pile up on one origin.
                    let estimate_ts = estimated_string_advance_ts(
                        get_operand_bytes(&op.operands[0]),
                        cur_font_width,
                        em_ts,
                        char_spacing,
                        word_spacing,
                    );
                    // ActualText: suppress glyph extraction, just advance text matrix.
                    // Capture the FIRST glyph's text matrix as the rendering position
                    // for the ActualText item. Td ops between BDC and the first Tj
                    // may have moved the position to the correct line — the BDC-entry
                    // position (actual_text_start_tm) can be on the previous line.
                    if suppress_glyph_extraction {
                        // The first *painted* glyph decides the span's position
                        // and state; an empty show is not it.
                        if actual_text_glyph_tm.is_none() && glyph_count > 0 {
                            actual_text_glyph_tm = Some(text_matrix);
                            actual_text_glyph_rise = Some(text_rise);
                            actual_text_glyph_font = Some(current_font.clone());
                            actual_text_glyph_paint = Some(text_paint.clone());
                            actual_text_glyph_font_size = Some(current_font_size);
                            actual_text_glyph_scale = Some(horizontal_scale);
                        }
                        actual_text_glyph_count += glyph_count;
                        actual_text_glyphs_measured &= w_ts_opt.is_some();
                        actual_text_estimate_ts += estimate_ts * horizontal_scale;
                        if glyph_count > 0 {
                            let combined =
                                multiply_matrices(&rise_adjusted(&text_matrix, text_rise), &ctm);
                            let rendered_size = effective_font_size(current_font_size, &combined)
                                * cur_type3_scale;
                            actual_text_bounds.include(
                                scaled_run_geometry(
                                    &combined,
                                    w_ts_opt,
                                    estimate_ts,
                                    rendered_size.copysign(current_font_size),
                                    cur_type3_y_flip,
                                    horizontal_scale,
                                ),
                                horizontal_scale,
                                current_font_size,
                                text_rendering_mode,
                            );
                        }
                        let cursor_ts = w_ts_opt.unwrap_or(estimate_ts);
                        text_matrix[4] += cursor_ts * horizontal_scale * text_matrix[0];
                        text_matrix[5] += cursor_ts * horizontal_scale * text_matrix[1];
                        continue;
                    }
                    // Skip invisible (Tr=3) text unless fidelity mode is lazily
                    // capturing the fallback layer in a single pass.
                    let tr3_hidden = text_rendering_mode == 3 && !include_invisible;
                    if tr3_hidden {
                        if op
                            .operands
                            .first()
                            .and_then(get_operand_bytes)
                            .is_some_and(|raw| !raw.is_empty())
                        {
                            skipped_invisible = true;
                        }
                        if !(fidelity && !include_invisible && !has_confirmed_visible_text) {
                            let cursor_ts = w_ts_opt.unwrap_or(estimate_ts);
                            text_matrix[4] += cursor_ts * horizontal_scale * text_matrix[0];
                            text_matrix[5] += cursor_ts * horizontal_scale * text_matrix[1];
                            continue;
                        }
                    }
                    let capture_inv = tr3_hidden;
                    let from_len = visible.items.len();
                    let (stream, decisions) = if capture_inv {
                        let (inv_s, inv_d) = inv.get_or_insert_with(|| {
                            let mut d = cmap_decisions.clone();
                            d.take_run_coverage();
                            (visible.clone(), d)
                        });
                        (inv_s, inv_d)
                    } else {
                        (&mut visible, &mut cmap_decisions)
                    };
                    let (decoded_text, fidelity_glyphs): (Option<String>, Vec<_>) = if fidelity {
                        let (text, glyphs) = extract_fidelity_glyphs(
                            &op.operands[0],
                            &current_font,
                            cur_font_base_name,
                            font_cmaps,
                            &font_tounicode_refs,
                            &inline_cmaps,
                            &font_encodings,
                            &encoding_cache,
                            decisions,
                            &font_widths,
                            &font_kinds,
                            current_font_size,
                            char_spacing,
                            word_spacing,
                        );
                        (text, positioned_fidelity_glyphs(glyphs, horizontal_scale))
                    } else {
                        (None, Vec::new())
                    };
                    let fidelity_text = (!fidelity_glyphs.is_empty()).then(|| {
                        fidelity_glyphs
                            .iter()
                            .map(|glyph| glyph.text.as_str())
                            .collect()
                    });
                    if let Some((text, legacy_symbol_rewrite)) =
                        decoded_text.map(|text| (text, false)).or_else(|| {
                            extract_text_from_operand(
                                &op.operands[0],
                                &current_font,
                                cur_font_base_name,
                                font_cmaps,
                                &font_tounicode_refs,
                                &inline_cmaps,
                                &font_encodings,
                                &encoding_cache,
                                decisions,
                                &font_widths,
                                &font_kinds,
                            )
                        })
                    {
                        let combined =
                            multiply_matrices(&rise_adjusted(&text_matrix, text_rise), &ctm);
                        let rendered_size = effective_font_size(current_font_size, &combined)
                            * type3_scales.get(&current_font).copied().unwrap_or(1.0);
                        let geometry = scaled_run_geometry(
                            &combined,
                            w_ts_opt,
                            if glyph_count > 0 {
                                estimate_ts
                            } else {
                                estimated_advance_ts(&text, em_ts)
                            },
                            rendered_size.copysign(current_font_size),
                            type3_y_flips.contains(&current_font),
                            horizontal_scale,
                        );
                        let cursor_ts = w_ts_opt.unwrap_or(estimate_ts);
                        text_matrix[4] += cursor_ts * horizontal_scale * text_matrix[0];
                        text_matrix[5] += cursor_ts * horizontal_scale * text_matrix[1];
                        // Only create text item for non-whitespace; whitespace
                        // still advances the text matrix above so gap detection
                        // works, and a space run hands its word space to the
                        // item it follows.
                        if !fidelity && text.trim().is_empty() {
                            stream.pending_space = PendingSpace::note(
                                stream.pending_space.take(),
                                &stream.items,
                                &geometry,
                                page_num,
                            );
                        } else {
                            if let Some(pending) = stream.pending_space.take() {
                                pending.resolve(&mut stream.items, &geometry, &text, rendered_size);
                            }
                            rotation_votes.cast_direction(reading_direction(
                                &combined,
                                current_font_size * horizontal_scale,
                            ));
                            let base_font = font_base_names
                                .get(&current_font)
                                .map(|s| s.as_str())
                                .unwrap_or(&current_font);
                            let style = font_styles.get(&current_font).copied().unwrap_or_default();
                            if crate::text_utils::is_visual_rtl_candidate(&text) {
                                // combined[0] is the device-space advance
                                // direction: forward paint order means the
                                // string may be stored in visual order, a
                                // mirrored matrix already paints right-to-left
                                // (logical storage). Rotated matrices carry no
                                // horizontal evidence and stay neutral — same
                                // dominance test as the rotation votes above.
                                if combined[0].abs() > combined[1].abs() {
                                    if combined[0] * horizontal_scale > 0.0 {
                                        stream.rtl_visual_candidates.push(stream.items.len());
                                        if !crate::text_utils::white_fill_hides(
                                            text_rendering_mode,
                                            fill_is_white,
                                        ) && crate::text_utils::render_mode_paints(
                                            text_rendering_mode,
                                        ) && crate::text_utils::is_visual_rtl_run(&text)
                                        {
                                            stream.rtl_visual_runs.push(stream.items.len());
                                        }
                                    } else {
                                        stream.rtl_logical_runs.push(stream.items.len());
                                    }
                                }
                            }
                            let painted_bold = paintable_fonts.contains(&current_font)
                                && text_paint.adds_bold(&text, rendered_size, base_font, &ctm);
                            let paint = text_paint.run_paint();
                            stream.items.push(TextItem {
                                text: expand_ligatures(&text),
                                x: geometry.x,
                                y: geometry.y,
                                width: geometry.width,
                                height: geometry.height,
                                font: crate::extractor::fonts::item_font_name(
                                    &current_font,
                                    base_font,
                                )
                                .to_string(),
                                font_tag: font_names
                                    .get(&current_font)
                                    .cloned()
                                    .unwrap_or_else(|| current_font.clone()),
                                legacy_symbol_rewrite,
                                font_size: rendered_size,
                                page: page_num,
                                is_bold: style.bold || painted_bold,
                                is_italic: style.italic,
                                font_weight: style.weight,
                                bold_source: style
                                    .bold_source
                                    .or(painted_bold.then_some(BoldSource::Painted)),
                                fixed_pitch: style.fixed_pitch,
                                fill_color: paint.fill_color,
                                stroke_color: paint.stroke_color,
                                render_mode: Some(paint.render_mode),
                                is_underline: false,
                                is_strikeout: false,
                                fidelity: fidelity_info(
                                    font_fidelity.as_ref(),
                                    &current_font,
                                    fidelity_text.unwrap_or_else(|| text.clone()),
                                    text_object_index,
                                    source_line_index,
                                    text_rise,
                                    fidelity_glyphs,
                                    combined,
                                    current_font_size,
                                    type3_scales.get(&current_font).copied().unwrap_or(1.0),
                                    w_ts_opt.unwrap_or(0.0) * horizontal_scale,
                                ),
                                rotation: geometry.rotation,
                                advance_known: geometry.advance_known,
                                item_type: ItemType::Text,
                                mcid: current_mcid(&marked_content_stack),
                                baseline_shift: 0.0,
                            });
                            // A short string with word-gap character spacing
                            // shows its spaces once the next run proves the
                            // spacing after it was taken back (see `word_gaps`).
                            stream.pending_word_gaps = op
                                .operands
                                .last()
                                .and_then(get_operand_bytes)
                                .and_then(|raw| {
                                    PendingWordGaps::for_shown_string(
                                        stream.items.len() - 1,
                                        raw,
                                        &text,
                                        font_widths.get(&current_font),
                                        current_font_size,
                                        char_spacing,
                                        word_spacing,
                                        &text_matrix,
                                        &ctm,
                                        horizontal_scale,
                                        |code| {
                                            decisions.without_coverage(|decisions| {
                                                extract_text_from_operand(
                                                    code,
                                                    &current_font,
                                                    font_base_names
                                                        .get(&current_font)
                                                        .map(|s| s.as_str()),
                                                    font_cmaps,
                                                    &font_tounicode_refs,
                                                    &inline_cmaps,
                                                    &font_encodings,
                                                    &encoding_cache,
                                                    decisions,
                                                    &font_widths,
                                                    &font_kinds,
                                                )
                                            })
                                        },
                                    )
                                });
                        }
                        if !capture_inv
                            && fidelity
                            && !include_invisible
                            && !has_confirmed_visible_text
                        {
                            sync_visible_push(
                                &visible,
                                &mut inv,
                                &mut has_confirmed_visible_text,
                                shown_clip,
                                from_len,
                                false,
                            );
                        }
                    } else if tr3_hidden {
                        let cursor_ts = w_ts_opt.unwrap_or(estimate_ts);
                        text_matrix[4] += cursor_ts * horizontal_scale * text_matrix[0];
                        text_matrix[5] += cursor_ts * horizontal_scale * text_matrix[1];
                    }
                }
            }
            "TJ" => {
                // Show text with positioning — split at column-sized gaps
                if in_text_block && !op.operands.is_empty() {
                    source_line_has_text = true;
                    if let Ok(array) = op.operands[0].as_array() {
                        let font_info = font_widths.get(&current_font);
                        // Numeric-only TJ arrays (pure kerning) show no
                        // text — they must not trigger the invisible retry.
                        if text_rendering_mode == 3
                            && !include_invisible
                            && array
                                .iter()
                                .any(|el| get_operand_bytes(el).is_some_and(|raw| !raw.is_empty()))
                        {
                            skipped_invisible = true;
                        }
                        let tr3_hidden = text_rendering_mode == 3 && !include_invisible;
                        let capture_inv = tr3_hidden
                            && fidelity
                            && !include_invisible
                            && !has_confirmed_visible_text
                            && !suppress_glyph_extraction;
                        let is_invisible = (tr3_hidden && !capture_inv) || suppress_glyph_extraction;
                        let from_len = visible.items.len();
                        let (stream, decisions, mut inv_other): (
                            &mut ItemStream,
                            &mut CMapDecisionCache,
                            Option<&mut ItemStream>,
                        ) = if !is_invisible && capture_inv {
                            let (inv_s, inv_d) = inv.get_or_insert_with(|| {
                                let mut d = cmap_decisions.clone();
                                d.take_run_coverage();
                                (visible.clone(), d)
                            });
                            (inv_s, inv_d, Some(&mut visible))
                        } else {
                            (&mut visible, &mut cmap_decisions, inv.as_mut().map(|(s, _)| s))
                        };
                        // Word-space threshold for `TJ` offsets and character
                        // spacing alike, from the font metrics when available.
                        let space_threshold = word_gap_threshold(font_info);
                        // A tracked display run — one glyph per string, the
                        // letter spacing as the offset between them — is
                        // judged over its own tracking (see `tj_tracking`
                        // and `tj_gap_thresholds`); a run that shows nothing
                        // is not read for it. The reader decodes the glyphs
                        // of a run in the tracking band — to weigh its
                        // letters against its punctuation, and to check the
                        // case of a widely spaced one — on a copy of the
                        // CMap decisions, so the glyphs it samples do not
                        // count twice when the loop below decodes them.
                        let tracking = if is_invisible {
                            None
                        } else {
                            let mut probe_decisions: Option<CMapDecisionCache> = None;
                            tj_tracking(array, font_info, space_threshold, |element| {
                                extract_text_from_operand(
                                    element,
                                    &current_font,
                                    font_base_names.get(&current_font).map(|s| s.as_str()),
                                    font_cmaps,
                                    &font_tounicode_refs,
                                    &inline_cmaps,
                                    &font_encodings,
                                    &encoding_cache,
                                    probe_decisions.get_or_insert_with(|| decisions.clone()),
                                    &font_widths,
                                    &font_kinds,
                                )
                            })
                        };
                        let baseline_horizontal = {
                            let combined = multiply_matrices(&text_matrix, &ctm);
                            combined[0].abs() >= combined[1].abs()
                        };
                        let (word_gap, split_gap) =
                            tj_gap_thresholds(space_threshold, tracking, baseline_horizontal);

                        // Track sub-items for column-gap splitting:
                        // (text, start_width_ts, end_width_ts)
                        let mut sub_items: Vec<(
                            String,
                            String,
                            Vec<FidelityGlyph>,
                            f32,
                            f32,
                            f32,
                            bool,
                        )> = Vec::new();
                        let mut current_text = String::new();
                        let mut current_fidelity_text = String::new();
                        let mut current_fidelity_glyphs = Vec::new();
                        let mut pending_tj_space = false;
                        let mut current_symbol_rewrite = false;
                        let mut current_estimate_ts: f32 = 0.0;
                        let mut sub_start_width_ts: f32 = 0.0;
                        let mut total_width_ts: f32 = 0.0;
                        // A sub-run's box starts at its first painted glyph.
                        // Positioning ahead of that glyph — `[-2973 (oduction)]
                        // TJ` rejoining a word whose head was painted first
                        // from another `Tm` — carries the pen from the `Tm`
                        // origin, not the box.
                        let mut sub_run_painted = false;
                        // Positive TJ offsets beyond a space width move the pen
                        // backward past painted glyphs — logical-order RTL
                        // producers position runs right-to-left this way.
                        let mut backward_jump = false;
                        // The farthest the pen has been, for a return from a
                        // zero-advance sign placed behind it: no gap opens on
                        // the page until the pen is past the mark again (see
                        // `PenHighWater`).
                        let mut pen_high_water = PenHighWater::new();
                        // The array's last string, when it is a wide-spaced
                        // boundary string, and the sub-run text before it.
                        let mut deferred_word_gaps: Option<(String, WordGapCandidate)> = None;
                        // Only positioning may follow the array's last string;
                        // the next run decides for a candidate there.
                        let last_string_index = array.iter().rposition(|el| {
                            get_operand_bytes(el).is_some_and(|raw| !raw.is_empty())
                        });
                        for (index, element) in array.iter().enumerate() {
                            match element {
                                Object::Integer(n) => {
                                    let n_val = *n as f32;
                                    let displacement = -n_val / 1000.0 * current_font_size;
                                    // The offset as the thresholds judge it:
                                    // itself, or on a return from a sign placed
                                    // behind the high-water mark only the
                                    // travel beyond the mark.
                                    let judged = pen_high_water.judge_offset(
                                        n_val,
                                        total_width_ts,
                                        total_width_ts + displacement,
                                        current_font_size,
                                    );
                                    // A true backtrack puts the pen behind the
                                    // current segment's start — plain positive
                                    // kerning never does.
                                    if n_val > space_threshold
                                        && !current_text.is_empty()
                                        && total_width_ts + displacement < sub_start_width_ts
                                    {
                                        backward_jump = true;
                                    }
                                    if !is_invisible
                                        && judged < -split_gap
                                        && !current_text.is_empty()
                                    {
                                        // Column gap: flush current segment
                                        pending_tj_space = false;
                                        sub_items.push((
                                            std::mem::take(&mut current_text),
                                            std::mem::take(&mut current_fidelity_text),
                                            std::mem::take(&mut current_fidelity_glyphs),
                                            sub_start_width_ts,
                                            total_width_ts,
                                            std::mem::take(&mut current_estimate_ts),
                                            std::mem::take(&mut current_symbol_rewrite),
                                        ));
                                        total_width_ts += displacement;
                                        sub_start_width_ts = total_width_ts;
                                        sub_run_painted = false;
                                    } else {
                                        total_width_ts += displacement;
                                        if !is_invisible
                                            && judged < -word_gap
                                            && !current_text.is_empty()
                                            && !current_text.ends_with(' ')
                                        {
                                            pending_tj_space = true;
                                        }
                                    }
                                    continue;
                                }
                                Object::Real(n) => {
                                    let n_val = *n;
                                    let displacement = -n_val / 1000.0 * current_font_size;
                                    // The offset as the thresholds judge it:
                                    // itself, or on a return from a sign placed
                                    // behind the high-water mark only the
                                    // travel beyond the mark.
                                    let judged = pen_high_water.judge_offset(
                                        n_val,
                                        total_width_ts,
                                        total_width_ts + displacement,
                                        current_font_size,
                                    );
                                    // A true backtrack puts the pen behind the
                                    // current segment's start — plain positive
                                    // kerning never does.
                                    if n_val > space_threshold
                                        && !current_text.is_empty()
                                        && total_width_ts + displacement < sub_start_width_ts
                                    {
                                        backward_jump = true;
                                    }
                                    if !is_invisible
                                        && judged < -split_gap
                                        && !current_text.is_empty()
                                    {
                                        pending_tj_space = false;
                                        sub_items.push((
                                            std::mem::take(&mut current_text),
                                            std::mem::take(&mut current_fidelity_text),
                                            std::mem::take(&mut current_fidelity_glyphs),
                                            sub_start_width_ts,
                                            total_width_ts,
                                            std::mem::take(&mut current_estimate_ts),
                                            std::mem::take(&mut current_symbol_rewrite),
                                        ));
                                        total_width_ts += displacement;
                                        sub_start_width_ts = total_width_ts;
                                        sub_run_painted = false;
                                    } else {
                                        total_width_ts += displacement;
                                        if !is_invisible
                                            && judged < -word_gap
                                            && !current_text.is_empty()
                                            && !current_text.ends_with(' ')
                                        {
                                            pending_tj_space = true;
                                        }
                                    }
                                    continue;
                                }
                                _ => {}
                            }
                            if !sub_run_painted
                                && get_operand_bytes(element).is_some_and(|raw| !raw.is_empty())
                            {
                                sub_start_width_ts = total_width_ts;
                                sub_run_painted = true;
                                let gap_tm = advanced_tm(
                                    &text_matrix,
                                    total_width_ts,
                                    horizontal_scale,
                                );
                                stream.resolve_word_gaps(&gap_tm, &ctm);
                                if let Some(other) = inv_other.as_deref_mut() {
                                    other.resolve_word_gaps(&gap_tm, &ctm);
                                }
                                // An ActualText span starts at its first
                                // painted glyph too.
                                if suppress_glyph_extraction && actual_text_glyph_tm.is_none() {
                                    actual_text_glyph_tm = Some(advanced_tm(
                                        &text_matrix,
                                        total_width_ts,
                                        horizontal_scale,
                                    ));
                                    actual_text_glyph_rise = Some(text_rise);
                                    actual_text_glyph_font = Some(current_font.clone());
                                    actual_text_glyph_paint = Some(text_paint.clone());
                                    actual_text_glyph_font_size = Some(current_font_size);
                                    actual_text_glyph_scale = Some(horizontal_scale);
                                }
                            }
                            let element_glyphs =
                                shown_glyph_count(get_operand_bytes(element), font_info);
                            let element_start_width_ts = total_width_ts;
                            // The estimate this element would carry without
                            // metrics: its own size, scale, and spacing.
                            let element_estimate_ts = estimated_string_advance_ts(
                                get_operand_bytes(element),
                                font_info,
                                current_font_size
                                    * type3_scales.get(&current_font).copied().unwrap_or(1.0),
                                char_spacing,
                                word_spacing,
                            );
                            if let Some(fi) = font_info {
                                if let Some(raw_bytes) = get_operand_bytes(element) {
                                    total_width_ts += compute_string_width_ts(
                                        raw_bytes,
                                        fi,
                                        current_font_size,
                                        char_spacing,
                                        word_spacing,
                                    );
                                }
                            } else {
                                // No width metrics: the cursor moves by the
                                // estimate the sub-run's box will carry.
                                total_width_ts += element_estimate_ts;
                                current_estimate_ts += element_estimate_ts;
                            }
                            if let Some(raw) =
                                get_operand_bytes(element).filter(|raw| !raw.is_empty())
                            {
                                pen_high_water
                                    .painted(total_width_ts, is_dependent_sign(raw, font_info));
                            }
                            if suppress_glyph_extraction {
                                actual_text_glyph_count += element_glyphs;
                                actual_text_glyphs_measured &= font_info.is_some();
                                actual_text_estimate_ts += element_estimate_ts * horizontal_scale;
                                if element_glyphs > 0 {
                                    let offset_tm = advanced_tm(
                                        &text_matrix,
                                        element_start_width_ts,
                                        horizontal_scale,
                                    );
                                    let combined = multiply_matrices(
                                        &rise_adjusted(&offset_tm, text_rise),
                                        &ctm,
                                    );
                                    let rendered_size =
                                        effective_font_size(current_font_size, &combined)
                                            * type3_scales
                                                .get(&current_font)
                                                .copied()
                                                .unwrap_or(1.0);
                                    actual_text_bounds.include(
                                        scaled_run_geometry(
                                            &combined,
                                            font_info
                                                .map(|_| total_width_ts - element_start_width_ts),
                                            element_estimate_ts,
                                            rendered_size.copysign(current_font_size),
                                            type3_y_flips.contains(&current_font),
                                            horizontal_scale,
                                        ),
                                        horizontal_scale,
                                        current_font_size,
                                        text_rendering_mode,
                                    );
                                }
                            }
                            if !is_invisible {
                                let mut decoded_text = None;
                                if fidelity {
                                    let (text, glyphs) = extract_fidelity_glyphs(
                                        element,
                                        &current_font,
                                        font_base_names.get(&current_font).map(String::as_str),
                                        font_cmaps,
                                        &font_tounicode_refs,
                                        &inline_cmaps,
                                        &font_encodings,
                                        &encoding_cache,
                                        decisions,
                                        &font_widths,
                                        &font_kinds,
                                        current_font_size,
                                        char_spacing,
                                        word_spacing,
                                    );
                                    decoded_text = text;
                                    if !glyphs.is_empty() {
                                        if pending_tj_space
                                            && !current_fidelity_text.ends_with(char::is_whitespace)
                                            && !glyphs[0].0.starts_with(char::is_whitespace)
                                        {
                                            current_fidelity_text.push(' ');
                                            let x = (element_start_width_ts - sub_start_width_ts)
                                                * horizontal_scale;
                                            current_fidelity_glyphs.push(FidelityGlyph {
                                                text: " ".to_owned(),
                                                x0: x,
                                                x1: x,
                                                bbox: [0.0; 4],
                                            });
                                        }
                                        let mut glyph_cursor =
                                            element_start_width_ts * horizontal_scale;
                                        for (text, advance) in glyphs {
                                            let advance = advance * horizontal_scale;
                                            current_fidelity_text.push_str(&text);
                                            current_fidelity_glyphs.push(FidelityGlyph {
                                                text,
                                                x0: glyph_cursor
                                                    - sub_start_width_ts * horizontal_scale,
                                                x1: glyph_cursor + advance
                                                    - sub_start_width_ts * horizontal_scale,
                                                bbox: [0.0; 4],
                                            });
                                            glyph_cursor += advance;
                                        }
                                    } else if let Some(text) = extract_text_from_operand_fidelity(
                                        element,
                                        &current_font,
                                        font_base_names.get(&current_font).map(String::as_str),
                                        font_cmaps,
                                        &font_tounicode_refs,
                                        &inline_cmaps,
                                        &font_encodings,
                                        &encoding_cache,
                                        decisions,
                                        &font_widths,
                                        &font_kinds,
                                    ) {
                                        current_fidelity_text.push_str(&text);
                                    }
                                }
                                if let Some((text, legacy_symbol_rewrite)) =
                                    decoded_text.map(|text| (text, false)).or_else(|| {
                                        extract_text_from_operand(
                                            element,
                                            &current_font,
                                            font_base_names.get(&current_font).map(|s| s.as_str()),
                                            font_cmaps,
                                            &font_tounicode_refs,
                                            &inline_cmaps,
                                            &font_encodings,
                                            &encoding_cache,
                                            decisions,
                                            &font_widths,
                                            &font_kinds,
                                        )
                                    })
                                {
                                    // A short string with word-gap character
                                    // spacing shows its spaces once the spacing
                                    // after it is taken back: by the positive
                                    // offset that follows it here, or — for the
                                    // array's last string — by where the next
                                    // run starts (see `word_gaps`).
                                    let candidate = get_operand_bytes(element).and_then(|raw| {
                                        word_gap_candidate(
                                            raw,
                                            &text,
                                            font_info,
                                            current_font_size,
                                            char_spacing,
                                            word_spacing,
                                            space_threshold,
                                            |code| {
                                                decisions.without_coverage(|decisions| {
                                                    extract_text_from_operand(
                                                        code,
                                                        &current_font,
                                                        font_base_names
                                                            .get(&current_font)
                                                            .map(|s| s.as_str()),
                                                        font_cmaps,
                                                        &font_tounicode_refs,
                                                        &inline_cmaps,
                                                        &font_encodings,
                                                        &encoding_cache,
                                                        decisions,
                                                        &font_widths,
                                                        &font_kinds,
                                                    )
                                                })
                                            },
                                        )
                                    });
                                    let strings_follow =
                                        last_string_index.is_some_and(|last| index < last);
                                    let text = match (candidate, array.get(index + 1)) {
                                        (Some(candidate), Some(next))
                                            if offset_takes_spacing_back(
                                                next,
                                                candidate.trailing_spacing_ts,
                                                current_font_size,
                                            ) =>
                                        {
                                            candidate.spaced_text
                                        }
                                        (Some(candidate), _) if !strings_follow => {
                                            deferred_word_gaps =
                                                Some((current_text.clone(), candidate));
                                            text
                                        }
                                        _ => text,
                                    };
                                    append_tj_text(&mut current_text, &mut pending_tj_space, &text);
                                    current_symbol_rewrite |= legacy_symbol_rewrite;
                                }
                            }
                        }
                        // Flush remaining text
                        if !is_invisible && (fidelity || !current_text.trim().is_empty()) {
                            sub_items.push((
                                current_text,
                                current_fidelity_text,
                                current_fidelity_glyphs,
                                sub_start_width_ts,
                                total_width_ts,
                                current_estimate_ts,
                                current_symbol_rewrite,
                            ));
                        } else if !is_invisible && sub_items.is_empty() && !current_text.is_empty()
                        {
                            // A whitespace-only array is a space run like a
                            // whitespace-only `Tj`: it may be the word space
                            // of the item before it.
                            let offset_tm =
                                advanced_tm(&text_matrix, sub_start_width_ts, horizontal_scale);
                            let combined =
                                multiply_matrices(&rise_adjusted(&offset_tm, text_rise), &ctm);
                            let rendered_size = effective_font_size(current_font_size, &combined)
                                * type3_scales.get(&current_font).copied().unwrap_or(1.0);
                            let geometry = scaled_run_geometry(
                                &combined,
                                font_info.map(|_| total_width_ts - sub_start_width_ts),
                                current_estimate_ts,
                                rendered_size.copysign(current_font_size),
                                type3_y_flips.contains(&current_font),
                                horizontal_scale,
                            );
                            stream.pending_space = PendingSpace::note(
                                stream.pending_space.take(),
                                &stream.items,
                                &geometry,
                                page_num,
                            );
                        }
                        // Emit one TextItem per sub-item
                        if !sub_items.is_empty() {
                            let combined = multiply_matrices(&text_matrix, &ctm);
                            rotation_votes.cast_direction(reading_direction(
                                &combined,
                                current_font_size * horizontal_scale,
                            ));
                            let rendered_size = effective_font_size(current_font_size, &combined)
                                * type3_scales.get(&current_font).copied().unwrap_or(1.0);
                            let base_font = font_base_names
                                .get(&current_font)
                                .map(|s| s.as_str())
                                .unwrap_or(&current_font);
                            let style = font_styles.get(&current_font).copied().unwrap_or_default();
                            let scale_x = (text_matrix[0] * ctm[0] + text_matrix[1] * ctm[2])
                                * horizontal_scale;
                            // Rotated matrices carry no horizontal evidence:
                            // stay neutral unless the advance is x-dominant.
                            let scale_y = (text_matrix[0] * ctm[1] + text_matrix[1] * ctm[3])
                                * horizontal_scale;
                            let horizontal_advance = scale_x.abs() > scale_y.abs();
                            // The op-wide backtrack marker votes once per op —
                            // per-sub-run geometry (mirrored matrices) still
                            // votes per sub-run, symmetric with candidates.
                            let mut op_backtrack_voted = false;
                            for (
                                text,
                                fidelity_text,
                                fidelity_glyphs,
                                start_w,
                                end_w,
                                estimate_ts,
                                legacy_symbol_rewrite,
                            ) in &sub_items
                            {
                                let offset_tm =
                                    advanced_tm(&text_matrix, *start_w, horizontal_scale);
                                let combined =
                                    multiply_matrices(&rise_adjusted(&offset_tm, text_rise), &ctm);
                                let geometry = scaled_run_geometry(
                                    &combined,
                                    font_info.map(|_| end_w - start_w),
                                    // A measured sub-run's advance is the `Some`
                                    // above and this fallback goes unused. Without
                                    // metrics the accumulated width IS the sub-run's
                                    // estimate, kerning included — signed, since a
                                    // negative `Tf` size reads backwards; if kerning
                                    // walked it past zero the painted codes' own
                                    // estimate stands.
                                    if font_info.is_some()
                                        || (end_w - start_w != 0.0
                                            && ((end_w - start_w > 0.0) == (*estimate_ts > 0.0)))
                                    {
                                        end_w - start_w
                                    } else if *estimate_ts != 0.0 {
                                        *estimate_ts
                                    } else {
                                        estimated_advance_ts(
                                            text,
                                            current_font_size
                                                * type3_scales
                                                    .get(&current_font)
                                                    .copied()
                                                    .unwrap_or(1.0),
                                        )
                                    },
                                    rendered_size.copysign(current_font_size),
                                    type3_y_flips.contains(&current_font),
                                    horizontal_scale,
                                );
                                if horizontal_advance
                                    && crate::text_utils::is_visual_rtl_candidate(&text)
                                {
                                    if scale_x < 0.0 {
                                        stream.rtl_logical_runs.push(stream.items.len());
                                    } else if backward_jump {
                                        if !op_backtrack_voted {
                                            stream.rtl_logical_runs.push(stream.items.len());
                                            op_backtrack_voted = true;
                                        }
                                    } else {
                                        stream.rtl_visual_candidates.push(stream.items.len());
                                        if !crate::text_utils::white_fill_hides(
                                            text_rendering_mode,
                                            fill_is_white,
                                        ) && crate::text_utils::render_mode_paints(
                                            text_rendering_mode,
                                        ) && crate::text_utils::is_visual_rtl_run(text)
                                        {
                                            stream.rtl_visual_runs.push(stream.items.len());
                                        }
                                    }
                                }
                                if let Some(pending) = stream.pending_space.take() {
                                    pending.resolve(
                                        &mut stream.items,
                                        &geometry,
                                        text,
                                        rendered_size,
                                    );
                                }
                                let painted_bold = paintable_fonts.contains(&current_font)
                                    && text_paint.adds_bold(text, rendered_size, base_font, &ctm);
                                let paint = text_paint.run_paint();
                                stream.items.push(TextItem {
                                    text: expand_ligatures(text),
                                    x: geometry.x,
                                    y: geometry.y,
                                    width: geometry.width,
                                    height: geometry.height,
                                    font: crate::extractor::fonts::item_font_name(
                                        &current_font,
                                        base_font,
                                    )
                                    .to_string(),
                                    font_tag: font_names
                                        .get(&current_font)
                                        .cloned()
                                        .unwrap_or_else(|| current_font.clone()),
                                    legacy_symbol_rewrite: *legacy_symbol_rewrite,
                                    font_size: rendered_size,
                                    page: page_num,
                                    is_bold: style.bold || painted_bold,
                                    is_italic: style.italic,
                                    font_weight: style.weight,
                                    bold_source: style
                                        .bold_source
                                        .or(painted_bold.then_some(BoldSource::Painted)),
                                    fixed_pitch: style.fixed_pitch,
                                    fill_color: paint.fill_color,
                                    stroke_color: paint.stroke_color,
                                    render_mode: Some(paint.render_mode),
                                    is_underline: false,
                                    is_strikeout: false,
                                    fidelity: fidelity_info(
                                        font_fidelity.as_ref(),
                                        &current_font,
                                        if fidelity_text.is_empty() {
                                            text.clone()
                                        } else {
                                            fidelity_text.clone()
                                        },
                                        text_object_index,
                                        source_line_index,
                                        text_rise,
                                        fidelity_glyphs.clone(),
                                        combined,
                                        current_font_size,
                                        type3_scales.get(&current_font).copied().unwrap_or(1.0),
                                        (end_w - start_w) * horizontal_scale,
                                    ),
                                    rotation: geometry.rotation,
                                    advance_known: geometry.advance_known,
                                    item_type: ItemType::Text,
                                    mcid: current_mcid(&marked_content_stack),
                                    baseline_shift: 0.0,
                                });
                            }
                        }
                        // Always advance the text matrix by the total width —
                        // measured, or estimated for a font without metrics.
                        text_matrix[4] += total_width_ts * horizontal_scale * text_matrix[0];
                        text_matrix[5] += total_width_ts * horizontal_scale * text_matrix[1];
                        // The array's last string was a candidate: the next
                        // run decides, against the pen it left.
                        if let Some((prefix, candidate)) = deferred_word_gaps {
                            if !sub_items.is_empty() {
                                stream.pending_word_gaps = Some(PendingWordGaps::new(
                                    stream.items.len() - 1,
                                    expand_ligatures(&format!("{prefix}{}", candidate.spaced_text)),
                                    &text_matrix,
                                    &ctm,
                                    horizontal_scale,
                                    candidate.trailing_spacing_ts,
                                    current_font_size,
                                ));
                            }
                        }
                        if !capture_inv
                            && fidelity
                            && !include_invisible
                            && !has_confirmed_visible_text
                        {
                            sync_visible_push(
                                &visible,
                                &mut inv,
                                &mut has_confirmed_visible_text,
                                shown_clip,
                                from_len,
                                false,
                            );
                        }
                    }
                }
            }
            "'" => {
                // Move to next line and show text (equivalent to T* then Tj).
                // `aw ac string "` arrives here with its spacing already set
                // and its string as `quote_operand`.
                let show_operand = quote_operand.or_else(|| op.operands.first());
                source_line_index = source_line_index.saturating_add(1);
                source_line_has_text = true;
                let tl = text_leading;
                line_matrix[4] += (-tl) * line_matrix[2];
                line_matrix[5] += (-tl) * line_matrix[3];
                text_matrix = line_matrix;
                // A new line never continues a wide-spaced boundary string;
                // the geometry says so. An empty show decides nothing.
                if show_operand
                    .and_then(get_operand_bytes)
                    .is_some_and(|raw| !raw.is_empty())
                {
                    visible.resolve_word_gaps(&text_matrix, &ctm);
                    if let Some((inv_stream, _)) = &mut inv {
                        inv_stream.resolve_word_gaps(&text_matrix, &ctm);
                    }
                }
                // Capture first-glyph position for ActualText AFTER the
                // line move — the BDC-entry matrix is on the previous line.
                if suppress_glyph_extraction
                    && actual_text_glyph_tm.is_none()
                    && show_operand
                        .and_then(get_operand_bytes)
                        .is_some_and(|raw| !raw.is_empty())
                {
                    actual_text_glyph_tm = Some(text_matrix);
                    actual_text_glyph_rise = Some(text_rise);
                    actual_text_glyph_font = Some(current_font.clone());
                    actual_text_glyph_paint = Some(text_paint.clone());
                    actual_text_glyph_font_size = Some(current_font_size);
                    actual_text_glyph_scale = Some(horizontal_scale);
                }
                if suppress_glyph_extraction {
                    actual_text_glyph_count += shown_glyph_count(
                        show_operand.and_then(get_operand_bytes),
                        font_widths.get(&current_font),
                    );
                    actual_text_glyphs_measured &= font_widths.contains_key(&current_font);
                    actual_text_estimate_ts += estimated_string_advance_ts(
                        show_operand.and_then(get_operand_bytes),
                        font_widths.get(&current_font),
                        current_font_size * type3_scales.get(&current_font).copied().unwrap_or(1.0),
                        char_spacing,
                        word_spacing,
                    ) * horizontal_scale;
                }
                // Advance width, as for Tj — without it the item stays
                // zero-width and geometric underline/strikeout detection
                // rejects it (`is_underline_candidate` needs width > 0).
                let w_ts_opt = font_widths.get(&current_font).and_then(|fi| {
                    show_operand.and_then(get_operand_bytes).map(|raw| {
                        compute_string_width_ts(
                            raw,
                            fi,
                            current_font_size,
                            char_spacing,
                            word_spacing,
                        )
                    })
                });
                let glyph_count = shown_glyph_count(
                    show_operand.and_then(get_operand_bytes),
                    font_widths.get(&current_font),
                );
                let em_ts =
                    current_font_size * type3_scales.get(&current_font).copied().unwrap_or(1.0);
                let estimate_ts = estimated_string_advance_ts(
                    show_operand.and_then(get_operand_bytes),
                    font_widths.get(&current_font),
                    em_ts,
                    char_spacing,
                    word_spacing,
                );
                if suppress_glyph_extraction && glyph_count > 0 {
                    let combined = multiply_matrices(&rise_adjusted(&text_matrix, text_rise), &ctm);
                    let rendered_size = effective_font_size(current_font_size, &combined)
                        * type3_scales.get(&current_font).copied().unwrap_or(1.0);
                    actual_text_bounds.include(
                        scaled_run_geometry(
                            &combined,
                            w_ts_opt,
                            estimate_ts,
                            rendered_size.copysign(current_font_size),
                            type3_y_flips.contains(&current_font),
                            horizontal_scale,
                        ),
                        horizontal_scale,
                        current_font_size,
                        text_rendering_mode,
                    );
                }
                let tr3_hidden = text_rendering_mode == 3 && !include_invisible;
                if tr3_hidden
                    && show_operand
                        .and_then(get_operand_bytes)
                        .is_some_and(|raw| !raw.is_empty())
                {
                    skipped_invisible = true;
                }
                let capture_inv = tr3_hidden
                    && fidelity
                    && !include_invisible
                    && !has_confirmed_visible_text
                    && !suppress_glyph_extraction;
                if let Some(show_operand) = show_operand.filter(|_| {
                    !((tr3_hidden && !capture_inv) || suppress_glyph_extraction)
                }) {
                    let from_len = visible.items.len();
                    let mut note_pending_geom = None;
                    {
                        let (stream, decisions) = if capture_inv {
                            let (inv_s, inv_d) = inv.get_or_insert_with(|| {
                                let mut d = cmap_decisions.clone();
                                d.take_run_coverage();
                                (visible.clone(), d)
                            });
                            (inv_s, inv_d)
                        } else {
                            (&mut visible, &mut cmap_decisions)
                        };
                        let (decoded_text, fidelity_glyphs): (Option<String>, Vec<_>) = if fidelity
                        {
                            let (text, glyphs) = extract_fidelity_glyphs(
                                show_operand,
                                &current_font,
                                font_base_names.get(&current_font).map(String::as_str),
                                font_cmaps,
                                &font_tounicode_refs,
                                &inline_cmaps,
                                &font_encodings,
                                &encoding_cache,
                                decisions,
                                &font_widths,
                                &font_kinds,
                                current_font_size,
                                char_spacing,
                                word_spacing,
                            );
                            (text, positioned_fidelity_glyphs(glyphs, horizontal_scale))
                        } else {
                            (None, Vec::new())
                        };
                        let fidelity_text = fidelity.then(|| {
                            if fidelity_glyphs.is_empty() {
                                extract_text_from_operand_fidelity(
                                    show_operand,
                                    &current_font,
                                    font_base_names.get(&current_font).map(String::as_str),
                                    font_cmaps,
                                    &font_tounicode_refs,
                                    &inline_cmaps,
                                    &font_encodings,
                                    &encoding_cache,
                                    decisions,
                                    &font_widths,
                                    &font_kinds,
                                )
                            } else {
                                Some(
                                    fidelity_glyphs
                                        .iter()
                                        .map(|glyph| glyph.text.as_str())
                                        .collect(),
                                )
                            }
                        });
                        if let Some((text, legacy_symbol_rewrite)) =
                            decoded_text.map(|text| (text, false)).or_else(|| {
                                extract_text_from_operand(
                                    show_operand,
                                    &current_font,
                                    font_base_names.get(&current_font).map(|s| s.as_str()),
                                    font_cmaps,
                                    &font_tounicode_refs,
                                    &inline_cmaps,
                                    &font_encodings,
                                    &encoding_cache,
                                    decisions,
                                    &font_widths,
                                    &font_kinds,
                                )
                            })
                        {
                            let combined =
                                multiply_matrices(&rise_adjusted(&text_matrix, text_rise), &ctm);
                            let rendered_size = effective_font_size(current_font_size, &combined)
                                * type3_scales.get(&current_font).copied().unwrap_or(1.0);
                            let geometry = scaled_run_geometry(
                                &combined,
                                w_ts_opt,
                                if glyph_count > 0 {
                                    estimate_ts
                                } else {
                                    estimated_advance_ts(&text, em_ts)
                                },
                                rendered_size.copysign(current_font_size),
                                type3_y_flips.contains(&current_font),
                                horizontal_scale,
                            );
                            if text.trim().is_empty() {
                                stream.pending_space = PendingSpace::note(
                                    stream.pending_space.take(),
                                    &stream.items,
                                    &geometry,
                                    page_num,
                                );
                                if !capture_inv
                                    && fidelity
                                    && !include_invisible
                                    && !has_confirmed_visible_text
                                {
                                    note_pending_geom = Some(geometry);
                                }
                            } else {
                                if let Some(pending) = stream.pending_space.take() {
                                    pending.resolve(
                                        &mut stream.items,
                                        &geometry,
                                        &text,
                                        rendered_size,
                                    );
                                }
                                rotation_votes.cast_direction(reading_direction(
                                    &combined,
                                    current_font_size * horizontal_scale,
                                ));
                                let base_font = font_base_names
                                    .get(&current_font)
                                    .map(|s| s.as_str())
                                    .unwrap_or(&current_font);
                                let style =
                                    font_styles.get(&current_font).copied().unwrap_or_default();
                                if crate::text_utils::is_visual_rtl_candidate(&text)
                                    && combined[0].abs() > combined[1].abs()
                                {
                                    if combined[0] * horizontal_scale > 0.0 {
                                        stream.rtl_visual_candidates.push(stream.items.len());
                                        if !crate::text_utils::white_fill_hides(
                                            text_rendering_mode,
                                            fill_is_white,
                                        ) && crate::text_utils::render_mode_paints(
                                            text_rendering_mode,
                                        ) && crate::text_utils::is_visual_rtl_run(&text)
                                        {
                                            stream.rtl_visual_runs.push(stream.items.len());
                                        }
                                    } else {
                                        stream.rtl_logical_runs.push(stream.items.len());
                                    }
                                }
                                let painted_bold = paintable_fonts.contains(&current_font)
                                    && text_paint.adds_bold(&text, rendered_size, base_font, &ctm);
                                let paint = text_paint.run_paint();
                                stream.items.push(TextItem {
                                    text: expand_ligatures(&text),
                                    x: geometry.x,
                                    y: geometry.y,
                                    width: geometry.width,
                                    height: geometry.height,
                                    font: crate::extractor::fonts::item_font_name(
                                        &current_font,
                                        base_font,
                                    )
                                    .to_string(),
                                    font_tag: font_names
                                        .get(&current_font)
                                        .cloned()
                                        .unwrap_or_else(|| current_font.clone()),
                                    legacy_symbol_rewrite,
                                    font_size: rendered_size,
                                    page: page_num,
                                    is_bold: style.bold || painted_bold,
                                    is_italic: style.italic,
                                    font_weight: style.weight,
                                    bold_source: style
                                        .bold_source
                                        .or(painted_bold.then_some(BoldSource::Painted)),
                                    fixed_pitch: style.fixed_pitch,
                                    fill_color: paint.fill_color,
                                    stroke_color: paint.stroke_color,
                                    render_mode: Some(paint.render_mode),
                                    is_underline: false,
                                    is_strikeout: false,
                                    fidelity: fidelity_info(
                                        font_fidelity.as_ref(),
                                        &current_font,
                                        fidelity_text.flatten().unwrap_or_else(|| text.clone()),
                                        text_object_index,
                                        source_line_index,
                                        text_rise,
                                        fidelity_glyphs,
                                        combined,
                                        current_font_size,
                                        type3_scales.get(&current_font).copied().unwrap_or(1.0),
                                        w_ts_opt.unwrap_or(0.0) * horizontal_scale,
                                    ),
                                    rotation: geometry.rotation,
                                    advance_known: geometry.advance_known,
                                    item_type: ItemType::Text,
                                    mcid: current_mcid(&marked_content_stack),
                                    baseline_shift: 0.0,
                                });
                                // A short string with word-gap character spacing
                                // shows its spaces once the next run proves the
                                // spacing after it was taken back (see `word_gaps`).
                                stream.pending_word_gaps =
                                    get_operand_bytes(show_operand).and_then(|raw| {
                                        PendingWordGaps::for_shown_string(
                                            stream.items.len() - 1,
                                            raw,
                                            &text,
                                            font_widths.get(&current_font),
                                            current_font_size,
                                            char_spacing,
                                            word_spacing,
                                            &advanced_tm(
                                                &text_matrix,
                                                w_ts_opt.unwrap_or(estimate_ts),
                                                horizontal_scale,
                                            ),
                                            &ctm,
                                            horizontal_scale,
                                            |code| {
                                                decisions.without_coverage(|decisions| {
                                                    extract_text_from_operand(
                                                        code,
                                                        &current_font,
                                                        font_base_names
                                                            .get(&current_font)
                                                            .map(|s| s.as_str()),
                                                        font_cmaps,
                                                        &font_tounicode_refs,
                                                        &inline_cmaps,
                                                        &font_encodings,
                                                        &encoding_cache,
                                                        decisions,
                                                        &font_widths,
                                                        &font_kinds,
                                                    )
                                                })
                                            },
                                        )
                                    });
                            }
                        }
                    }
                    if !capture_inv && fidelity && !include_invisible && !has_confirmed_visible_text
                    {
                        sync_visible_push(
                            &visible,
                            &mut inv,
                            &mut has_confirmed_visible_text,
                            shown_clip,
                            from_len,
                            false,
                        );
                        if let Some(geom) = note_pending_geom {
                            if let Some((inv_stream, _)) = &mut inv {
                                inv_stream.pending_space = PendingSpace::note(
                                    inv_stream.pending_space.take(),
                                    &inv_stream.items,
                                    &geom,
                                    page_num,
                                );
                            }
                        }
                    }
                }
                // Advance regardless of visibility so later show-text
                // operators on the same line stay positioned (as for Tj).
                let cursor_ts = w_ts_opt.unwrap_or(estimate_ts);
                text_matrix[4] += cursor_ts * horizontal_scale * text_matrix[0];
                text_matrix[5] += cursor_ts * horizontal_scale * text_matrix[1];
            }
            "Do" => {
                visible.pending_word_gaps = None;
                if let Some((inv_stream, _)) = &mut inv {
                    inv_stream.pending_word_gaps = None;
                }
                // Forms were expanded before interpretation, so any remaining
                // XObject invocation is an image in the resolved resource scope.
                if !suppress_glyph_extraction {
                    if let Some(name) = op.operands.first().and_then(|value| value.as_name().ok()) {
                        let resource_name = String::from_utf8_lossy(name);
                        if let Some(display_name) = xobjects.get(resource_name.as_ref()) {
                            let (x, y, width, height) = image_bbox_from_ctm(&ctm);
                            let from_len = visible.items.len();
                            visible.items.push(TextItem {
                                text: format!("[Image: {}]", display_name),
                                x,
                                y,
                                width,
                                height,
                                font: String::new(),
                                font_tag: String::new(),
                                font_size: 0.0,
                                page: page_num,
                                is_bold: false,
                                is_italic: false,
                                is_underline: false,
                                is_strikeout: false,
                                font_weight: None,
                                bold_source: None,
                                fixed_pitch: None,
                                fill_color: None,
                                stroke_color: None,
                                render_mode: None,
                                fidelity: None,
                                rotation: 0.0,
                                advance_known: true,
                                baseline_shift: 0.0,
                                legacy_symbol_rewrite: false,
                                item_type: ItemType::Image,
                                mcid: current_mcid(&marked_content_stack),
                            });
                            if fidelity && !include_invisible && !has_confirmed_visible_text {
                                sync_visible_push(
                                    &visible,
                                    &mut inv,
                                    &mut has_confirmed_visible_text,
                                    shown_clip,
                                    from_len,
                                    false,
                                );
                            }
                        }
                    }
                }
            }
            "BMC" => {
                // Begin Marked Content (no properties)
                marked_content_stack.push(MarkedContentEntry {
                    actual_text: None,
                    mcid: None,
                });
            }
            "BDC" => {
                // Begin Marked Content with properties — extract ActualText and MCID
                let mut actual_text: Option<String> = None;
                let mut mcid: Option<i64> = None;
                if op.operands.len() >= 2 {
                    let dict = match &op.operands[1] {
                        Object::Dictionary(d) => Some(d.clone()),
                        Object::Reference(id) => doc.get_dictionary(*id).ok().cloned(),
                        _ => None,
                    };
                    if let Some(d) = dict {
                        if let Ok(val) = d.get(b"ActualText") {
                            actual_text = match val {
                                Object::String(bytes, _) => Some(decode_text_string(bytes)),
                                _ => None,
                            };
                            // An ActualText holding the replacement character
                            // is not a transcription: InDesign writes tab
                            // leaders as U+0009 followed by one U+FFFD per
                            // dot. The painted glyphs decode better than that.
                            if actual_text
                                .as_deref()
                                .is_some_and(|text| text.contains('\u{FFFD}'))
                            {
                                log::debug!(
                                    "ActualText contains U+FFFD; decoding the glyphs instead"
                                );
                                actual_text = None;
                            }
                        }
                        if let Ok(Object::Integer(id)) = d.get(b"MCID") {
                            mcid = Some(*id);
                        }
                    }
                }
                if actual_text.is_some() {
                    suppress_glyph_extraction = true;
                    actual_text_start_tm = Some(text_matrix);
                    actual_text_start_scale = horizontal_scale;
                    actual_text_glyph_scale = None;
                    actual_text_start_rise = text_rise;
                    actual_text_glyph_tm = None; // reset — will be captured at first Tj/TJ
                    actual_text_glyph_rise = None;
                    actual_text_glyph_font = None;
                    actual_text_glyph_paint = None;
                    actual_text_glyph_font_size = None;
                    actual_text_glyphs_measured = true;
                    actual_text_estimate_ts = 0.0;
                    actual_text_glyph_count = 0;
                    actual_text_bounds = ActualTextBounds::default();
                }
                marked_content_stack.push(MarkedContentEntry { actual_text, mcid });
            }
            "EMC" => {
                // End Marked Content — emit ActualText item with correct width
                if let Some(entry) = marked_content_stack.pop() {
                    if let Some(at) = entry.actual_text {
                        // Use the first-glyph position (if available) instead of the
                        // BDC-entry position. Td operators between BDC and the first
                        // Tj may have moved the text position to the correct line —
                        // the BDC-entry position can be on the previous line.
                        let glyph_tm = actual_text_glyph_tm.take();
                        let glyph_rise = actual_text_glyph_rise.take();
                        let entry_tm = actual_text_start_tm.take();
                        if let Some(start_tm) = glyph_tm.or(entry_tm) {
                            let rise = glyph_rise.unwrap_or(actual_text_start_rise);
                            let combined = multiply_matrices(&rise_adjusted(&start_tm, rise), &ctm);
                            // The font and `Tf` size in force when the span's
                            // first glyph was painted decide its size, its turn,
                            // and its vote — not whatever `Tf` selected before EMC.
                            let paint_font = actual_text_glyph_font
                                .take()
                                .unwrap_or_else(|| current_font.clone());
                            let paint_size = actual_text_glyph_font_size
                                .take()
                                .unwrap_or(current_font_size);
                            // So does the paint: the item reports the colours
                            // and render mode its first glyph was shown with,
                            // and weight added by painting is read from the
                            // same state, so paint set later in the span
                            // changes neither.
                            let glyph_paint = actual_text_glyph_paint
                                .take()
                                .unwrap_or_else(|| text_paint.clone());
                            let paint = glyph_paint.run_paint();
                            let rendered_size = effective_font_size(paint_size, &combined)
                                * type3_scales.get(&paint_font).copied().unwrap_or(1.0);
                            // Advance in text-space units: the text matrix
                            // travelled from `start_tm` along its own x axis.
                            // Project the displacement onto that axis — a
                            // rotated run advances through tm[5], and a
                            // scaled matrix ([12 0 0 12] with `/F 1 Tf`)
                            // carries the scale in tm[0], so the raw tm[4]
                            // delta is neither the advance nor device width.
                            // Without width metrics the matrix only moved by
                            // this parser's own estimate, so the displacement
                            // is no measurement. The fonts that painted the
                            // glyphs decide — all of them — not one selected
                            // after them; a span that painted nothing has only
                            // its displacement.
                            let advance_ts =
                                if actual_text_glyph_count > 0 && !actual_text_glyphs_measured {
                                    None
                                } else {
                                    let dx = text_matrix[4] - start_tm[4];
                                    let dy = text_matrix[5] - start_tm[5];
                                    let axis_len_sq =
                                        start_tm[0] * start_tm[0] + start_tm[1] * start_tm[1];
                                    if axis_len_sq > f32::EPSILON {
                                        Some((dx * start_tm[0] + dy * start_tm[1]) / axis_len_sq)
                                    } else {
                                        None
                                    }
                                };
                            // The cursor displacement and accumulated estimate
                            // already include each painted run's Tz. Only its
                            // sign is needed here to preserve glyph orientation.
                            let paint_scale = actual_text_glyph_scale
                                .take()
                                .unwrap_or(actual_text_start_scale);
                            let reflection = if paint_scale < 0.0 { -1.0 } else { 1.0 };
                            let mut geometry = scaled_run_geometry(
                                &combined,
                                advance_ts.map(|advance| advance * reflection),
                                // Size the estimate from what was painted, each
                                // run at its own size and spacing; the
                                // replacement text is only what gets emitted.
                                actual_text_estimate_ts * reflection,
                                rendered_size.copysign(paint_size),
                                type3_y_flips.contains(&paint_font),
                                reflection,
                            );
                            actual_text_bounds.apply_to(&mut geometry);
                            if fidelity || !at.trim().is_empty() {
                                rotation_votes.cast_direction(reading_direction(
                                    &combined,
                                    paint_size * paint_scale,
                                ));
                                let base_font = font_base_names
                                    .get(&paint_font)
                                    .map(|s| s.as_str())
                                    .unwrap_or(&paint_font);
                                let style =
                                    font_styles.get(&paint_font).copied().unwrap_or_default();
                                let painted_bold = actual_text_glyph_count > 0
                                    && paintable_fonts.contains(&paint_font)
                                    && glyph_paint.adds_bold(&at, rendered_size, base_font, &ctm);
                                let from_len = visible.items.len();
                                visible.logical_text_items.push(visible.items.len());
                                visible.items.push(TextItem {
                                    text: expand_ligatures(&at),
                                    x: geometry.x,
                                    y: geometry.y,
                                    width: geometry.width,
                                    height: geometry.height,
                                    font: crate::extractor::fonts::item_font_name(
                                        &paint_font,
                                        base_font,
                                    )
                                    .to_string(),
                                    font_tag: font_names
                                        .get(&paint_font)
                                        .cloned()
                                        .unwrap_or_else(|| paint_font.clone()),
                                    legacy_symbol_rewrite: false,
                                    font_size: rendered_size,
                                    page: page_num,
                                    is_bold: style.bold || painted_bold,
                                    is_italic: style.italic,
                                    font_weight: style.weight,
                                    bold_source: style
                                        .bold_source
                                        .or(painted_bold.then_some(BoldSource::Painted)),
                                    fixed_pitch: style.fixed_pitch,
                                    fill_color: paint.fill_color,
                                    stroke_color: paint.stroke_color,
                                    render_mode: Some(paint.render_mode),
                                    is_underline: false,
                                    is_strikeout: false,
                                    fidelity: fidelity_info(
                                        font_fidelity.as_ref(),
                                        &paint_font,
                                        at.clone(),
                                        text_object_index,
                                        source_line_index,
                                        rise,
                                        Vec::new(),
                                        combined,
                                        paint_size,
                                        type3_scales.get(&paint_font).copied().unwrap_or(1.0),
                                        advance_ts.unwrap_or(actual_text_estimate_ts),
                                    ),
                                    rotation: geometry.rotation,
                                    advance_known: geometry.advance_known,
                                    item_type: ItemType::Text,
                                    mcid: entry
                                        .mcid
                                        .or_else(|| current_mcid(&marked_content_stack)),
                                    baseline_shift: 0.0,
                                });
                                if fidelity && !include_invisible && !has_confirmed_visible_text {
                                    sync_visible_push(
                                        &visible,
                                        &mut inv,
                                        &mut has_confirmed_visible_text,
                                        shown_clip,
                                        from_len,
                                        true,
                                    );
                                }
                            }
                        }
                        suppress_glyph_extraction =
                            marked_content_stack.iter().any(|e| e.actual_text.is_some());
                    }
                }
            }
            "re" => {
                // Rectangle operator: collect for table-grid detection
                if op.operands.len() >= 4 {
                    let rx = get_number(&op.operands[0]).unwrap_or(0.0);
                    let ry = get_number(&op.operands[1]).unwrap_or(0.0);
                    let rw = get_number(&op.operands[2]).unwrap_or(0.0);
                    let rh = get_number(&op.operands[3]).unwrap_or(0.0);
                    rule_rectangles.push((rx, ry, rw, rh, ctm));
                    // Transform origin to device space
                    let x_dev = rx * ctm[0] + ry * ctm[2] + ctm[4];
                    let y_dev = rx * ctm[1] + ry * ctm[3] + ctm[5];
                    let w_dev = rw * ctm[0];
                    let h_dev = rh * ctm[3];
                    let rect = PdfRect {
                        x: x_dev,
                        y: y_dev,
                        width: w_dev,
                        height: h_dev,
                        page: page_num,
                    };
                    // Underline detection must only see rects that are
                    // actually painted — a `re` used purely as a clip path
                    // (`re W n`) or discarded (`re n`) draws nothing. Hold
                    // the rect as pending until a paint operator confirms it.
                    pending_re_rects.push(rect.clone());
                    rects.push(rect);
                }
            }
            // ── Path construction operators ──────────────────────
            "m" => {
                // moveto: start a new subpath
                if op.operands.len() >= 2 {
                    let px = get_number(&op.operands[0]).unwrap_or(0.0);
                    let py = get_number(&op.operands[1]).unwrap_or(0.0);
                    rule_current = Some((px, py));
                    rule_start = Some((px, py));
                    path_subpath_start = Some((px, py));
                    path_current = Some((px, py));
                }
            }
            "l" => {
                // lineto: add segment from current point
                if op.operands.len() >= 2 {
                    if let Some((cx, cy)) = path_current {
                        let px = get_number(&op.operands[0]).unwrap_or(0.0);
                        let py = get_number(&op.operands[1]).unwrap_or(0.0);
                        if let Some(from) = rule_current {
                            rule_segments.push((from, (px, py)));
                        }
                        rule_current = Some((px, py));
                        pending_lines.push((cx, cy, px, py));
                        path_current = Some((px, py));
                    }
                }
            }
            "h" => {
                // closepath: segment back to subpath start
                if let (Some(from), Some(to)) = (rule_current, rule_start) {
                    rule_segments.push((from, to));
                    rule_current = Some(to);
                }
                if let (Some((cx, cy)), Some((sx, sy))) = (path_current, path_subpath_start) {
                    if (cx - sx).abs() > 0.01 || (cy - sy).abs() > 0.01 {
                        pending_lines.push((cx, cy, sx, sy));
                    }
                    path_current = path_subpath_start;
                }
                // Save completed subpath for f/f* rect extraction and clear pending_lines.
                // The W/W* handler reads from pending_subpaths (last entry) instead.
                if !pending_lines.is_empty() {
                    pending_subpaths.push(std::mem::take(&mut pending_lines));
                }
            }
            // ── Path painting operators ──────────────────────────
            "S" | "s" => {
                paint_rule_strokes(
                    &mut painted_rules,
                    page_num,
                    &mut rule_segments,
                    &mut rule_rectangles,
                    &ctm,
                );
                rule_current = None;
                rule_start = None;
                // stroke / close-and-stroke: emit pending lines
                if op.operator == "s" {
                    // close first
                    if let (Some((cx, cy)), Some((sx, sy))) = (path_current, path_subpath_start) {
                        if (cx - sx).abs() > 0.01 || (cy - sy).abs() > 0.01 {
                            pending_lines.push((cx, cy, sx, sy));
                        }
                    }
                }
                for (x1, y1, x2, y2) in pending_lines.drain(..) {
                    let (x1d, y1d) = transform_path_point(x1, y1, &ctm);
                    let (x2d, y2d) = transform_path_point(x2, y2, &ctm);
                    lines.push(PdfLine {
                        x1: x1d,
                        y1: y1d,
                        x2: x2d,
                        y2: y2d,
                        page: page_num,
                    });
                    underline_lines.push(UnderlineLine {
                        x1: x1d,
                        y1: y1d,
                        x2: x2d,
                        y2: y2d,
                        stroke_width: transformed_stroke_width(line_width, &ctm, x1, y1, x2, y2),
                        page: page_num,
                    });
                }
                painted_rects.append(&mut pending_re_rects);
                pending_subpaths.clear();
                path_subpath_start = None;
                path_current = None;
            }
            "B" | "B*" | "b" | "b*" => {
                paint_rule_strokes(
                    &mut painted_rules,
                    page_num,
                    &mut rule_segments,
                    &mut rule_rectangles,
                    &ctm,
                );
                rule_current = None;
                rule_start = None;
                // fill+stroke: emit lines AND clear state
                if op.operator == "b" || op.operator == "b*" {
                    // close first
                    if let (Some((cx, cy)), Some((sx, sy))) = (path_current, path_subpath_start) {
                        if (cx - sx).abs() > 0.01 || (cy - sy).abs() > 0.01 {
                            pending_lines.push((cx, cy, sx, sy));
                        }
                    }
                }
                for (x1, y1, x2, y2) in pending_lines.drain(..) {
                    let (x1d, y1d) = transform_path_point(x1, y1, &ctm);
                    let (x2d, y2d) = transform_path_point(x2, y2, &ctm);
                    lines.push(PdfLine {
                        x1: x1d,
                        y1: y1d,
                        x2: x2d,
                        y2: y2d,
                        page: page_num,
                    });
                    underline_lines.push(UnderlineLine {
                        x1: x1d,
                        y1: y1d,
                        x2: x2d,
                        y2: y2d,
                        stroke_width: transformed_stroke_width(line_width, &ctm, x1, y1, x2, y2),
                        page: page_num,
                    });
                }
                painted_rects.append(&mut pending_re_rects);
                pending_subpaths.clear();
                path_subpath_start = None;
                path_current = None;
            }
            "f" | "F" | "f*" => {
                paint_rule_fills(
                    &mut painted_rules,
                    page_num,
                    &mut rule_segments,
                    &mut rule_rectangles,
                    &ctm,
                    fill_is_white,
                );
                rule_current = None;
                rule_start = None;
                // fill-only: extract axis-aligned rects from completed subpaths
                // Also check any un-closed segments still in pending_lines
                if !pending_lines.is_empty() {
                    pending_subpaths.push(std::mem::take(&mut pending_lines));
                }
                for subpath in pending_subpaths.drain(..) {
                    // Synthesize closing segment if only 3 segments
                    let mut segs = subpath;
                    if segs.len() == 3 {
                        let (x0, y0, _, _) = segs[0];
                        let (_, _, ex, ey) = segs[2];
                        if (ex - x0).abs() > 0.01 || (ey - y0).abs() > 0.01 {
                            segs.push((ex, ey, x0, y0));
                        }
                    }
                    if segs.len() == 4 {
                        let mut xs = Vec::with_capacity(8);
                        let mut ys = Vec::with_capacity(8);
                        for &(x1, y1, x2, y2) in &segs {
                            xs.push(x1);
                            xs.push(x2);
                            ys.push(y1);
                            ys.push(y2);
                        }
                        let min_x = xs.iter().copied().fold(f32::INFINITY, f32::min);
                        let max_x = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let min_y = ys.iter().copied().fold(f32::INFINITY, f32::min);
                        let max_y = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let w = max_x - min_x;
                        let h = max_y - min_y;
                        let eps: f32 = 0.5;
                        let axis_aligned = xs
                            .iter()
                            .all(|&x| (x - min_x).abs() < eps || (x - max_x).abs() < eps)
                            && ys
                                .iter()
                                .all(|&y| (y - min_y).abs() < eps || (y - max_y).abs() < eps);
                        if axis_aligned && w > 1.0 && h > 1.0 {
                            let x_dev = min_x * ctm[0] + min_y * ctm[2] + ctm[4];
                            let y_dev = min_x * ctm[1] + min_y * ctm[3] + ctm[5];
                            let w_dev = w * ctm[0];
                            let h_dev = h * ctm[3];
                            fill_rects.push(PdfRect {
                                x: x_dev,
                                y: y_dev,
                                width: w_dev,
                                height: h_dev,
                                page: page_num,
                            });
                        }
                    }
                }
                painted_rects.append(&mut pending_re_rects);
                pending_lines.clear();
                path_subpath_start = None;
                path_current = None;
            }
            "W" | "W*" => {
                // Clip operator: check if pending path forms an axis-aligned rectangle.
                // Many PDFs define table cells as clipping paths instead of stroked rects.
                // After `h` closes a subpath, pending_lines is cleared and the subpath
                // is saved to pending_subpaths. Read from the last subpath entry.
                let mut segs: Vec<(f32, f32, f32, f32)> = if pending_lines.is_empty() {
                    pending_subpaths.last().cloned().unwrap_or_default()
                } else {
                    pending_lines.clone()
                };
                // If only 3 segments, synthesize closing segment back to subpath start
                if segs.len() == 3 {
                    if let Some((sx, sy)) = path_subpath_start {
                        let (_, _, ex, ey) = segs[2];
                        if (ex - sx).abs() > 0.01 || (ey - sy).abs() > 0.01 {
                            segs.push((ex, ey, sx, sy));
                        }
                    }
                }
                if segs.len() == 4 {
                    // Collect all endpoints and compute bounding box
                    let mut xs = Vec::with_capacity(8);
                    let mut ys = Vec::with_capacity(8);
                    for &(x1, y1, x2, y2) in &segs {
                        xs.push(x1);
                        xs.push(x2);
                        ys.push(y1);
                        ys.push(y2);
                    }
                    let min_x = xs.iter().copied().fold(f32::INFINITY, f32::min);
                    let max_x = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let min_y = ys.iter().copied().fold(f32::INFINITY, f32::min);
                    let max_y = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let w = max_x - min_x;
                    let h = max_y - min_y;
                    // Verify all points lie on bounding box edges (axis-aligned rectangle)
                    let eps: f32 = 0.5;
                    let axis_aligned = xs
                        .iter()
                        .all(|&x| (x - min_x).abs() < eps || (x - max_x).abs() < eps)
                        && ys
                            .iter()
                            .all(|&y| (y - min_y).abs() < eps || (y - max_y).abs() < eps);
                    if axis_aligned && w > 1.0 && h > 1.0 {
                        // Transform to device space using CTM (same as `re` handler)
                        let x_dev = min_x * ctm[0] + min_y * ctm[2] + ctm[4];
                        let y_dev = min_x * ctm[1] + min_y * ctm[3] + ctm[5];
                        let w_dev = w * ctm[0];
                        let h_dev = h * ctm[3];
                        clip_rects.push(PdfRect {
                            x: x_dev,
                            y: y_dev,
                            width: w_dev,
                            height: h_dev,
                            page: page_num,
                        });
                    }
                }
                // Do NOT clear pending_lines — the following `n` does that
            }
            "n" => {
                // end path (no-op): discard — including any `re` rects that
                // were only ever part of a clip path (`re W n`), which draw
                // no ink and must not feed underline detection.
                pending_re_rects.clear();
                rule_segments.clear();
                rule_rectangles.clear();
                rule_current = None;
                rule_start = None;
                pending_lines.clear();
                pending_subpaths.clear();
                path_subpath_start = None;
                path_current = None;
            }
            _ => {}
        }
    }

    // Underline detection reads only painted ink: `re` rects confirmed by
    // a paint operator plus filled-subpath rects — never clip-only rects,
    // which draw nothing.
    let mut underline_rects = painted_rects;
    underline_rects.extend(fill_rects.iter().cloned());

    // Only use clip/fill rects when no `re` rects exist on this page.
    // Clip rects take priority over fill rects, but first we deduplicate
    // them: some PDFs wrap every text block in a full-page W* clip path,
    // producing thousands of identical rects that yield a degenerate grid.
    // After dedup, if too few unique clip rects remain we fall through to
    // fill rects (explicitly drawn visible rectangles).
    //
    // When fill rects substantially outnumber clip rects, the clips are
    // typically section-level wrappers and the fills are the actual table
    // cell backgrounds (e.g. shaded-header tables drawn with `m`/`l`/`h`/`f*`
    // sequences). In that case, prefer fills.
    if rects.is_empty() {
        dedup_rects(&mut clip_rects);
        let prefer_fills = !fill_rects.is_empty() && fill_rects.len() >= clip_rects.len() * 3;
        if prefer_fills {
            rects = fill_rects;
        } else if clip_rects.len() >= 4 {
            rects = clip_rects;
        } else if !fill_rects.is_empty() {
            rects = fill_rects;
        } else if !clip_rects.is_empty() {
            rects = clip_rects;
        }
    }

    visible.clips.resize(visible.items.len(), shown_clip);
    attach_run_coverage(&mut item_coverage, visible.items.len(), || {
        cmap_decisions.take_run_coverage()
    });
    // The coverage of show operators no item followed — a trailing run of
    // blank codes, of codes that read as nothing — has no item to travel
    // with; it is kept as a run without a position (see `RunCoverage`).
    let unplaced_coverage = cmap_decisions.take_run_coverage();

    let (visual_rtl, replaced_text) =
        visible.finalize_clipped_and_rtl(&mut item_coverage, page_num);
    let item_clips = visible.clips;

    // Detect dominant text rotation and transform coordinates if needed.
    // Some PDFs embed landscape content in portrait pages using a rotated text
    // matrix (e.g. [0, b, -b, 0, tx, ty] for 90° CCW).  The layout engine
    // assumes x=horizontal, y=vertical — so we swap coordinates to match.
    let (mut items, rects, lines, page_rotation) = if fidelity {
        // Fidelity coordinates stay in PDF user space; the consumer owns the
        // CropBox and /Rotate display transform. Reading orientation is not
        // a change to the source coordinate frame.
        (visible.items, rects, lines, PageRotation::Upright)
    } else {
        correct_rotated_page(visible.items, rects, lines, &rotation_votes)
    };
    if page_rotation != PageRotation::Upright {
        rotate_underline_graphics(&mut underline_rects, &mut underline_lines, page_rotation);
        for rule in &mut painted_rules {
            (rule.x1, rule.y1) = page_rotation.rotate_point(rule.x1, rule.y1);
            (rule.x2, rule.y2) = page_rotation.rotate_point(rule.x2, rule.y2);
        }
    }
    super::underline::mark_underlined_items(
        &mut items,
        &underline_rects,
        &underline_lines,
        page_num,
    );

    if options.bold_from_weight {
        read_bold_from_weight(&mut items, options.bold_weight_threshold);
    }
    // The runs' coverage with the geometry the caller's page box test sees,
    // taken before the merges below join runs into lines.
    debug_assert_eq!(items.len(), item_coverage.len());
    let run_coverage: Vec<RunCoverage> = if options.cmap_coverage {
        items
            .iter()
            .zip(item_coverage.iter())
            .flat_map(|(item, coverage)| {
                coverage.iter().map(move |(font, stats)| RunCoverage {
                    position: Some((item.x, item.y, item.width)),
                    font: font.clone(),
                    stats: *stats,
                })
            })
            .chain(
                unplaced_coverage
                    .into_iter()
                    .map(|(font, stats)| RunCoverage {
                        position: None,
                        font,
                        stats,
                    }),
            )
            .collect()
    } else {
        Vec::new()
    };
    let mut items = apply_post_merges(
        items,
        &item_clips,
        visual_rtl,
        &replaced_text,
        merge_text,
        merge_scripts,
        page_rotation,
    );
    // In fidelity mode, recover coherent Tr 3 OCR-layer text in the same pass
    // when the page carries no visible text (rather than a blank-page stamp).
    if fidelity
        && skipped_invisible
        && !include_invisible
        && !items.iter().any(|item| {
            !matches!(item.item_type, ItemType::Image) && !item.text.trim().is_empty()
        })
    {
        if let Some((mut inv_stream, _)) = inv {
            inv_stream.clips.resize(inv_stream.items.len(), shown_clip);
            let mut no_coverage = vec![Vec::new(); inv_stream.items.len()];
            let (inv_visual_rtl, inv_replaced) =
                inv_stream.finalize_clipped_and_rtl(&mut no_coverage, page_num);
            super::underline::mark_underlined_items(
                &mut inv_stream.items,
                &underline_rects,
                &underline_lines,
                page_num,
            );
            if options.bold_from_weight {
                read_bold_from_weight(&mut inv_stream.items, options.bold_weight_threshold);
            }
            let inv_items = apply_post_merges(
                inv_stream.items,
                &inv_stream.clips,
                inv_visual_rtl,
                &inv_replaced,
                merge_text,
                merge_scripts,
                page_rotation,
            );
            let text: String = inv_items
                .iter()
                .filter(|item| !matches!(item.item_type, ItemType::Image))
                .map(|item| item.text.as_str())
                .collect();
            if text.chars().filter(|character| character.is_alphanumeric()).count() >= 40
                && !crate::text_quality::is_garbage_text(&text)
            {
                items = inv_items;
            }
        }
    }
    Ok((
        (items, rects, lines, painted_rules),
        has_gid_fonts,
        page_rotation,
        skipped_invisible,
        run_coverage,
        detection,
    ))
}

/// Counts of text-producing show operators by baseline direction: the
/// page-rotation vote. Operators, not items — one TJ array can split into
/// several items — and never whitespace-only runs or image placeholders.
#[derive(Default)]
struct RotationVotes {
    horizontal: u32,
    /// Runs reading bottom-to-top (baseline turned 90° counter-clockwise).
    ccw: u32,
    /// Runs reading top-to-bottom (baseline turned 90° clockwise).
    cw: u32,
}

impl RotationVotes {
    /// Vote with the device-space direction `(a, b)` of a run's baseline.
    /// Only near-cardinal runs vote: within ~20° of the x axis they are
    /// horizontal, within ~20° of the y axis they split by which way they
    /// run. Diagonal runs (curved titles, watermarks, callouts) abstain, so
    /// a page of them is never turned by a quarter it does not read in.
    fn cast(&mut self, a: f32, b: f32) {
        const TAN_20_DEG: f32 = 0.364;
        let (ax, bx) = (a.abs(), b.abs());
        if bx <= ax * TAN_20_DEG {
            self.horizontal += 1;
        } else if ax <= bx * TAN_20_DEG {
            if b > 0.0 {
                self.ccw += 1;
            } else {
                self.cw += 1;
            }
        }
    }

    /// Vote with a run's reading direction (see `geometry::reading_direction`).
    fn cast_direction(&mut self, (a, b): (f32, f32)) {
        self.cast(a, b);
    }
}

/// Detect if most text runs on a page are rotated 90° or 270°, and if so,
/// turn the coordinate frame so they read along +x — the layout engine
/// assumes x is the reading direction and y stacks the lines.
fn correct_rotated_page(
    mut items: Vec<TextItem>,
    mut rects: Vec<PdfRect>,
    mut lines: Vec<PdfLine>,
    votes: &RotationVotes,
) -> (Vec<TextItem>, Vec<PdfRect>, Vec<PdfLine>, PageRotation) {
    // Use the direction votes collected during extraction: for normal text
    // combined[0] (the x-component of the text x-axis) dominates, for 90°
    // rotated text combined[1] does. Votes count text-producing show
    // operators, never items or placeholders: a single rotated run is a
    // stamp or a caption, not a landscape layout, even when a TJ array
    // splits it into several items or an image sits next to it.
    let rotated = votes.ccw + votes.cw;
    let total_votes = votes.horizontal + rotated;
    if total_votes < 2 || rotated * 3 < total_votes * 2 {
        // Less than ~67% of text operators are rotated → not a rotated page
        return (items, rects, lines, PageRotation::Upright);
    }

    // Turn the frame against the dominant direction so those runs read along
    // +x and report `rotation == 0`: counter-clockwise pages (Tm = [0 b -b 0])
    // map (x, y) → (y, -x), clockwise pages ([0 -b b 0]) map (x, y) → (-y, x).
    // The layout engine sorts by y descending, and either mapping sends the
    // visual top of the page (low device x on a CCW page, high device x on a
    // CW page) to high y. A tie between the two directions turns nothing:
    // either choice would mirror half the page.
    let rotation = match votes.cw.cmp(&votes.ccw) {
        std::cmp::Ordering::Greater => PageRotation::Cw,
        std::cmp::Ordering::Less => PageRotation::Ccw,
        std::cmp::Ordering::Equal => return (items, rects, lines, PageRotation::Upright),
    };
    log::debug!(
        "detected rotated page text: {}/{} text ops are rotated ({:?}) — turning coordinates",
        rotated,
        total_votes,
        rotation
    );

    for item in &mut items {
        // Turn the axis-aligned box exactly like the rects below. Items carry
        // their true rotated-run box (see `run_geometry`), so a dominant run
        // lands with x at its start, y on its baseline, and the real advance
        // as `width` — no character-count estimate needed. The same turn puts
        // an upright stray (page number, stamp) where it renders in the
        // corrected frame: as a vertical run.
        rotation.rotate_box(&mut item.x, &mut item.y, &mut item.width, &mut item.height);
        // Only text runs have a baseline; image placeholders keep the `0`
        // they were extracted with.
        if matches!(item.item_type, ItemType::Text) {
            item.rotation = normalize_degrees(item.rotation + rotation.baseline_rebase_degrees());
        }
        if let Some(fidelity) = item.fidelity.as_mut() {
            let old_baseline = fidelity.baseline;
            let (x, y) = rotation.rotate_point(old_baseline[0], old_baseline[1]);
            fidelity.baseline = [x, y];
            let (x, y) = rotation.rotate_point(fidelity.advance[0], fidelity.advance[1]);
            fidelity.advance = [x, y];
            let (x, y) = rotation.rotate_point(fidelity.em[0], fidelity.em[1]);
            fidelity.em = [x, y];
            for glyph in &mut fidelity.glyphs {
                let bbox = glyph.bbox;
                let (mut x, mut y, mut w, mut h) =
                    (bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]);
                rotation.rotate_box(&mut x, &mut y, &mut w, &mut h);
                glyph.bbox = [x, y, x + w, y + h];
            }
        }
    }

    for rect in &mut rects {
        rotation.rotate_box(&mut rect.x, &mut rect.y, &mut rect.width, &mut rect.height);
    }

    for line in &mut lines {
        let (x1, y1) = rotation.rotate_point(line.x1, line.y1);
        let (x2, y2) = rotation.rotate_point(line.x2, line.y2);
        line.x1 = x1;
        line.y1 = y1;
        line.x2 = x2;
        line.y2 = y2;
    }

    (items, rects, lines, rotation)
}

fn rotate_underline_graphics(
    rects: &mut [PdfRect],
    lines: &mut [UnderlineLine],
    rotation: PageRotation,
) {
    for rect in rects {
        rotation.rotate_box(&mut rect.x, &mut rect.y, &mut rect.width, &mut rect.height);
    }

    for line in lines {
        let (x1, y1) = rotation.rotate_point(line.x1, line.y1);
        let (x2, y2) = rotation.rotate_point(line.x2, line.y2);
        line.x1 = x1;
        line.y1 = y1;
        line.x2 = x2;
        line.y2 = y2;
    }
}

/// Remove near-duplicate rects (same coordinates within 0.5 pt tolerance).
/// Some PDFs emit a full-page clip path for every text block, producing
/// thousands of identical rects. After dedup these collapse to one rect,
/// which is too few for table detection and gets naturally skipped.
fn dedup_rects(rects: &mut Vec<PdfRect>) {
    if rects.len() <= 1 {
        return;
    }
    // Round to 0.5-pt grid for tolerance, then sort and dedup.
    rects.sort_by(|a, b| {
        let ak = (
            a.page,
            (a.x * 2.0) as i32,
            (a.y * 2.0) as i32,
            (a.width * 2.0) as i32,
            (a.height * 2.0) as i32,
        );
        let bk = (
            b.page,
            (b.x * 2.0) as i32,
            (b.y * 2.0) as i32,
            (b.width * 2.0) as i32,
            (b.height * 2.0) as i32,
        );
        ak.cmp(&bk)
    });
    rects.dedup_by(|a, b| {
        a.page == b.page
            && ((a.x - b.x).abs() < 0.5)
            && ((a.y - b.y).abs() < 0.5)
            && ((a.width - b.width).abs() < 0.5)
            && ((a.height - b.height).abs() < 0.5)
    });
}

/// Add to `doc` a Type0/Identity-H font without a program for a script
/// whose subscript letters and vowel signs have zero advance: `/W` gives
/// CIDs 1 to 7 the advances 958, 0, 344, 825, 0, 0 and 276, so CIDs 2, 5
/// and 6 are such signs, and the ToUnicode CMap maps CIDs 1 and 4 to a
/// letter plus the sign that makes the letter after it a subscript.
#[cfg(test)]
pub(crate) fn add_zero_advance_sign_font(doc: &mut Document) -> ObjectId {
    use lopdf::{dictionary, Object, Stream};

    const CMAP: &[u8] = b"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Test-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
6 beginbfchar
<0001> <178917D2>
<0002> <1789>
<0003> <179C>
<0004> <178F17D2>
<0005> <1790>
<0006> <17BB>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end";
    let cmap_id = doc.add_object(Stream::new(dictionary! {}, CMAP.to_vec()));
    let descriptor_id = doc.add_object(dictionary! {
        "Type" => "FontDescriptor",
        "FontName" => "AAAAAA+Signs",
        "Flags" => 4,
        "FontBBox" => vec![
            Object::Integer(-100),
            Object::Integer(-300),
            1000.into(),
            900.into(),
        ],
        "ItalicAngle" => 0,
        "Ascent" => 900,
        "Descent" => Object::Integer(-300),
        "CapHeight" => 700,
        "StemV" => 80,
    });
    let widths: Vec<Object> = [958, 0, 344, 825, 0, 0, 276]
        .iter()
        .map(|&width| Object::Integer(width))
        .collect();
    let cid_font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType2",
        "BaseFont" => "AAAAAA+Signs",
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::string_literal("Adobe"),
            "Ordering" => Object::string_literal("Identity"),
            "Supplement" => 0,
        },
        "FontDescriptor" => descriptor_id,
        "DW" => 1000,
        "W" => vec![1.into(), Object::Array(widths)],
        "CIDToGIDMap" => "Identity",
    });
    doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => "AAAAAA+Signs",
        "Encoding" => "Identity-H",
        "DescendantFonts" => vec![cid_font_id.into()],
        "ToUnicode" => cmap_id,
    })
}

/// The six glyphs CIDs 1 to 6 of [`add_zero_advance_sign_font`] decode to:
/// a word of a script whose subscript letters and vowel signs have zero
/// advance.
#[cfg(test)]
pub(crate) const SIGNED_WORD: &str =
    "\u{1789}\u{17D2}\u{1789}\u{179C}\u{178F}\u{17D2}\u{1790}\u{17BB}";

#[cfg(test)]
mod tests {
    /// A one-page document whose page has the given Identity-H CIDFontType2
    /// fonts, each a resource name, a `/BaseFont` name and a one-byte
    /// ToUnicode CMap body (its bfchar entries), showing `content`.
    fn one_byte_cid_font_page(
        fonts: &[(&str, &str, &str)],
        content: &[u8],
    ) -> (lopdf::Document, lopdf::ObjectId) {
        use lopdf::{dictionary, Dictionary, Document, Object, Stream};

        let mut doc = Document::with_version("1.5");
        let mut font_resources = Dictionary::new();
        for &(resource, base_font, entries) in fonts {
            let cmap = format!(
                "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                 1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                 1 beginbfchar\n{entries}\nendbfchar\nendcmap\nend\nend\n"
            );
            let cmap_id = doc.add_object(Stream::new(dictionary! {}, cmap.into_bytes()));
            let cid_font_id = doc.add_object(dictionary! {
                "Type" => "Font",
                "Subtype" => "CIDFontType2",
                "BaseFont" => base_font,
                "CIDSystemInfo" => dictionary! {
                    "Registry" => Object::string_literal("Adobe"),
                    "Ordering" => Object::string_literal("Identity"),
                    "Supplement" => 0,
                },
                "DW" => 600,
            });
            let font_id = doc.add_object(dictionary! {
                "Type" => "Font",
                "Subtype" => "Type0",
                "BaseFont" => base_font,
                "Encoding" => "Identity-H",
                "DescendantFonts" => vec![cid_font_id.into()],
                "ToUnicode" => cmap_id,
            });
            font_resources.set(resource, font_id);
        }
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
        let pages_id = doc.new_object_id();
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => font_resources },
            "Contents" => content_id,
        });
        doc.objects.insert(
            pages_id,
            dictionary! { "Type" => "Pages", "Kids" => vec![page_id.into()], "Count" => 1 }.into(),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        (doc, page_id)
    }

    /// The items and the CMap coverage of the page, with or without the
    /// coverage asked for.
    #[allow(clippy::type_complexity)]
    fn extract_with_coverage(
        doc: &lopdf::Document,
        page_id: lopdf::ObjectId,
        cmap_coverage: bool,
    ) -> (Vec<TextItem>, Vec<crate::types::RunCoverage>) {
        let font_cmaps = crate::tounicode::FontCMaps::from_doc(doc);
        let ((items, _, _, _), _, _, _, run_coverage) = extract_page_text_items_with_options(
            doc,
            page_id,
            1,
            &font_cmaps,
            TextExtractionOptions {
                cmap_coverage,
                ..TextExtractionOptions::default()
            },
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        (items, run_coverage)
    }

    /// A blank run — a mapped space and a control byte no CMap has — makes
    /// no item; its coverage still counts, as a run without a position.
    #[test]
    fn a_blank_run_of_a_cid_font_keeps_its_cmap_coverage() {
        use crate::tounicode::CidDecodeStats;
        use crate::types::RunCoverage;

        let (doc, page_id) = one_byte_cid_font_page(
            &[("F1", "AAAAAA+Font", "<20> <0020>")],
            b"BT /F1 12 Tf 72 700 Td <2001> Tj ET",
        );
        let (items, run_coverage) = extract_with_coverage(&doc, page_id, true);
        assert!(items.is_empty(), "{items:?}");
        assert_eq!(
            run_coverage,
            vec![RunCoverage {
                position: None,
                font: crate::types::FontLabel::from("AAAAAA+Font"),
                stats: CidDecodeStats {
                    codes: 2,
                    interpolated: 0,
                    unmapped: 1
                },
            }]
        );
        // A pass that does not ask for the coverage gathers none.
        let (_, run_coverage) = extract_with_coverage(&doc, page_id, false);
        assert!(run_coverage.is_empty());
    }

    /// A blank run of one font followed by a run of another: the blank
    /// run's coverage waits for the next item and rides with it, under its
    /// own font's name, beside the coverage of the font that made the item.
    #[test]
    fn a_blank_run_waiting_beside_another_font_keeps_its_own_name() {
        use crate::tounicode::CidDecodeStats;
        use crate::types::{FontLabel, RunCoverage};

        let (doc, page_id) = one_byte_cid_font_page(
            &[
                ("F1", "AAAAAA+Font", "<20> <0020>"),
                ("F2", "BBBBBB+Font", "<41> <0041>"),
            ],
            b"BT /F1 12 Tf 72 700 Td <2001> Tj /F2 12 Tf <41> Tj ET",
        );
        let (items, run_coverage) = extract_with_coverage(&doc, page_id, true);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "A");
        let position = Some((items[0].x, items[0].y, items[0].width));
        assert_eq!(
            run_coverage,
            vec![
                RunCoverage {
                    position,
                    font: FontLabel::from("AAAAAA+Font"),
                    stats: CidDecodeStats {
                        codes: 2,
                        interpolated: 0,
                        unmapped: 1
                    },
                },
                RunCoverage {
                    position,
                    font: FontLabel::from("BBBBBB+Font"),
                    stats: CidDecodeStats {
                        codes: 1,
                        interpolated: 0,
                        unmapped: 0
                    },
                },
            ]
        );
    }
    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32, page: u32) -> PdfRect {
        PdfRect {
            x,
            y,
            width: w,
            height: h,
            page,
        }
    }

    fn simple_doc_with_content(content: &[u8]) -> (lopdf::Document, lopdf::ObjectId) {
        doc_with_fonts(content, &[("F1", "Helvetica")])
    }

    /// A one-page document showing `content` with the given `(tag, BaseFont)`
    /// Type1 faces, every glyph 600 units wide.
    fn doc_with_fonts(
        content: &[u8],
        fonts: &[(&str, &str)],
    ) -> (lopdf::Document, lopdf::ObjectId) {
        use lopdf::{dictionary, Object, Stream};

        let mut doc = lopdf::Document::new();
        let widths: Vec<Object> = (0..=255).map(|_| 600.into()).collect();
        let mut font_dict = dictionary! {};
        for (tag, base_font) in fonts {
            let font_id = doc.add_object(dictionary! {
                "Type" => "Font",
                "Subtype" => "Type1",
                "BaseFont" => *base_font,
                "FirstChar" => 0,
                "LastChar" => 255,
                "Widths" => Object::Array(widths.clone()),
            });
            font_dict.set(tag.as_bytes().to_vec(), Object::Reference(font_id));
        }
        let content_id = doc.add_object(Object::Stream(Stream::new(
            dictionary! {},
            content.to_vec(),
        )));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content_id),
            "Resources" => dictionary! {
                "Font" => font_dict,
            },
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages_id = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        });
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages_id),
        });
        doc.trailer.set("Root", Object::Reference(catalog_id));

        (doc, page_id)
    }

    fn simple_doc_with_form(
        form_content: &[u8],
        page_tail: &[u8],
        form_width: Option<i64>,
        form_matrix: Option<[i64; 6]>,
        properties: Option<lopdf::Dictionary>,
    ) -> (lopdf::Document, lopdf::ObjectId) {
        use lopdf::{dictionary, Dictionary, Object, Stream};

        fn font(doc: &mut lopdf::Document, base: &str, width: i64) -> lopdf::ObjectId {
            let widths: Vec<Object> = (0..=255).map(|_| width.into()).collect();
            doc.add_object(dictionary! {
                "Type" => "Font",
                "Subtype" => "Type1",
                "BaseFont" => base,
                "FirstChar" => 0,
                "LastChar" => 255,
                "Widths" => Object::Array(widths),
            })
        }

        let mut doc = lopdf::Document::new();
        let page_font = font(&mut doc, "Helvetica", 600);
        let mut form_resources = Dictionary::new();
        if let Some(width) = form_width {
            let form_font = font(&mut doc, "Courier", width);
            form_resources.set("Font", dictionary! { "F1" => Object::Reference(form_font) });
        }
        if let Some(properties) = properties {
            form_resources.set("Properties", properties);
        }

        let mut form_dictionary = dictionary! {
            "Type" => "XObject",
            "Subtype" => "Form",
            "BBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        };
        if !form_resources.is_empty() {
            form_dictionary.set("Resources", form_resources);
        }
        if let Some(matrix) = form_matrix {
            form_dictionary.set(
                "Matrix",
                Object::Array(matrix.into_iter().map(Object::Integer).collect()),
            );
        }
        let form = doc.add_object(Stream::new(form_dictionary, form_content.to_vec()));

        let mut page_content = b"/Fm Do\n".to_vec();
        page_content.extend_from_slice(page_tail);
        let content = doc.add_object(Stream::new(dictionary! {}, page_content));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content),
            "Resources" => dictionary! {
                "Font" => dictionary! { "F1" => Object::Reference(page_font) },
                "XObject" => dictionary! { "Fm" => Object::Reference(form) },
            },
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        });
        let catalog = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages),
        });
        doc.trailer.set("Root", Object::Reference(catalog));
        (doc, page_id)
    }

    #[test]
    fn annotation_appearances_preserve_visible_text_and_page_coordinates() {
        use lopdf::{dictionary, Object, Stream};
        let (mut doc, page) =
            simple_doc_with_content(b"BT /F1 10 Tf 20 700 Td (Body) Tj ET 4 0 0 4 0 0 cm");
        let cmap = doc.add_object(Stream::new(dictionary! {}, b"begincmap 1 begincodespacerange <00> <ff> endcodespacerange 5 beginbfchar <41> <004A> <42> <0055> <43> <0044> <44> <0047> <45> <0045> endbfchar endcmap".to_vec()));
        let mut font = doc.get_page_fonts(page).unwrap()[b"F1".as_slice()].clone();
        font.set("ToUnicode", cmap);
        let font = doc.add_object(font);
        let resources = dictionary! { "Font" => dictionary! { "F1" => font } };
        let stamp = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 20.into()],
                "Matrix" => vec![2.into(), 0.into(), 0.into(), 2.into(), 30.into(), 40.into()],
                "Resources" => resources,
            },
            b"BT /F1 10 Tf 5 5 Td (ABCDE) Tj ET".to_vec(),
        ));
        let mut alternate = doc.get_object(stamp).unwrap().as_stream().unwrap().clone();
        alternate.content = b"BT /F1 10 Tf 5 5 Td (UNSELECTED) Tj ET".to_vec();
        let alternate = doc.add_object(alternate);
        let mut annotations = Vec::new();
        for flags in [0, 2, 32] {
            annotations.push(Object::Dictionary(dictionary! {
                "Subtype" => "Stamp", "F" => flags,
                "Rect" => vec![100.into(), 200.into(), 300.into(), 240.into()],
                "AP" => dictionary! { "N" => dictionary! { "Chosen" => stamp, "Off" => alternate }, "R" => alternate, "D" => alternate },
                "AS" => "Chosen",
            }));
        }
        doc.get_object_mut(page)
            .unwrap()
            .as_dict_mut()
            .unwrap()
            .set("Annots", annotations);
        let items = extract_doc_fidelity_items(&doc, page);
        assert_eq!(items.len(), 2);
        assert!(!items.iter().any(|item| item.text.contains("UNSELECTED")));
        assert_eq!(items.iter().filter(|item| item.text == "Body").count(), 1);
        let stamps: Vec<_> = items.iter().filter(|item| item.text == "JUDGE").collect();
        assert_eq!(
            stamps.len(),
            1,
            "hidden and NoView appearances must not enter extracted text"
        );
        let evidence = stamps[0].fidelity.as_ref().unwrap();
        assert!((evidence.baseline[0] - 110.).abs() < 0.01);
        assert!((evidence.baseline[1] - 210.).abs() < 0.01);
    }

    fn extract_doc_fidelity_items(
        doc: &lopdf::Document,
        page_id: lopdf::ObjectId,
    ) -> Vec<TextItem> {
        let font_cmaps = FontCMaps::from_doc(doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items_fidelity(
            doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        items
    }

    fn extract_simple_items(content: &[u8]) -> Vec<TextItem> {
        extract_items_with_fonts(content, &[("F1", "Helvetica")])
    }

    fn extract_items_with_fonts(content: &[u8], fonts: &[(&str, &str)]) -> Vec<TextItem> {
        use crate::tounicode::FontCMaps;

        let (doc, page_id) = doc_with_fonts(content, fonts);
        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        items
    }

    fn extract_simple_raw_items(content: &[u8]) -> Vec<TextItem> {
        use crate::tounicode::FontCMaps;

        let (doc, page_id) = simple_doc_with_content(content);
        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items_raw(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        items
    }

    fn extract_simple_fidelity_items(content: &[u8]) -> Vec<TextItem> {
        use crate::tounicode::FontCMaps;

        let (doc, page_id) = simple_doc_with_content(content);
        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items_fidelity(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        items
    }

    #[test]
    fn zero_leading_t_star_does_not_invent_a_line_advance() {
        let items =
            extract_simple_raw_items(b"BT /F1 12 Tf 1 0 0 1 100 500 Tm (A) Tj T* (B) Tj ET");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].y, items[1].y);
    }

    #[test]
    fn horizontal_scale_applies_to_text_and_glyph_advances() {
        let items =
            extract_simple_fidelity_items(b"BT /F1 12 Tf 50 Tz 1 0 0 1 100 500 Tm (AB) Tj ET");
        assert_eq!(items.len(), 1);
        assert!((items[0].width - 7.2).abs() < 0.01);
        let fidelity = items[0].fidelity.as_ref().unwrap();
        assert!((fidelity.advance[0] - 7.2).abs() < 0.01);
        let glyphs = &fidelity.glyphs;
        assert_eq!(glyphs.len(), 2);
        assert!((glyphs[0].x1 - 3.6).abs() < 0.01);
        assert!((glyphs[1].x1 - 7.2).abs() < 0.01);
    }

    #[test]
    fn scaled_tj_keeps_kerning_and_glyphs_in_the_same_frame() {
        let items = extract_simple_fidelity_items(
            b"BT /F1 12 Tf 50 Tz 1 0 0 1 100 500 Tm [(A) -500 (B)] TJ ET",
        );
        assert_eq!(items.len(), 1);
        let item = &items[0];
        let fidelity = item.fidelity.as_ref().unwrap();
        assert!((item.width - 10.2).abs() < 0.01);
        assert!((fidelity.advance[0] - 10.2).abs() < 0.01);
        let b = fidelity
            .glyphs
            .iter()
            .find(|glyph| glyph.text == "B")
            .unwrap();
        assert!((b.x0 - 6.6).abs() < 0.01);
        assert!((b.x1 - 10.2).abs() < 0.01);
    }

    #[test]
    fn fidelity_keeps_whitespace_geometry_for_line_grouping() {
        let content = b"BT /F1 12 Tf 1 0 0 1 100 500 Tm ( ) Tj ET";
        assert!(extract_simple_items(content).is_empty());

        let items = extract_simple_fidelity_items(content);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, " ");
        assert!(items[0].width > 0.0);
        assert_eq!(items[0].fidelity.as_ref().unwrap().glyphs.len(), 1);
    }

    #[test]
    fn fidelity_keeps_whitespace_actual_text() {
        let content = b"BT /F1 12 Tf 1 0 0 1 100 500 Tm \
/Span <</ActualText <feff00a0>>> BDC ( ) Tj EMC ET";
        assert!(extract_simple_items(content).is_empty());

        let items = extract_simple_fidelity_items(content);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "\u{00a0}");
        assert!(items[0].width > 0.0);
    }

    #[test]
    fn scaled_actual_text_advance_is_not_multiplied_twice() {
        let items = extract_simple_fidelity_items(
            b"BT /F1 1 Tf 10 0 0 10 100 500 Tm \
/Span <</ActualText (replacement) >> BDC (AB) Tj EMC ET",
        );
        let item = &items[0];
        let fidelity = item.fidelity.as_ref().unwrap();

        assert!((item.width - 12.0).abs() < 0.01);
        assert!((fidelity.advance[0] - 12.0).abs() < 0.01);
    }

    #[test]
    fn rotated_fidelity_uses_source_advances_and_glyph_bounds() {
        let items = extract_simple_fidelity_items(
            b"BT /F1 12 Tf 0 1 -1 0 200 100 Tm (AB) Tj ET \
              BT /F1 12 Tf 0 1 -1 0 240 100 Tm (CD) Tj ET",
        );
        let first = items.iter().find(|item| item.text == "AB").unwrap();
        let fidelity = first.fidelity.as_ref().unwrap();

        assert_eq!(fidelity.baseline, [200.0, 100.0]);
        assert!(fidelity.advance[0].abs() < 0.01);
        assert!((fidelity.advance[1] - 14.4).abs() < 0.01);
        assert_eq!(fidelity.glyphs.len(), 2);
        assert!((fidelity.glyphs[0].bbox[3] - fidelity.glyphs[0].bbox[1] - 7.2).abs() < 0.01);
        assert!(fidelity.glyphs[1].bbox[1] >= fidelity.glyphs[0].bbox[3] - 0.01);
    }

    #[test]
    fn form_content_uses_the_full_text_state_machine() {
        let (doc, page_id) = simple_doc_with_form(
            b"BT /F1 12 Tf 50 Tz 14 TL 1 0 0 1 100 500 Tm (A) Tj 3 Ts 1 2 (B) \" ET",
            b"",
            None,
            Some([1, 0, 0, 1, 20, 30]),
            None,
        );
        let items = extract_doc_fidelity_items(&doc, page_id);

        assert_eq!(items.len(), 2);
        assert!((items[0].x - 120.0).abs() < 0.01);
        assert!((items[0].y - 530.0).abs() < 0.01);
        assert!((items[0].width - 3.6).abs() < 0.01);
        assert!((items[1].x - 120.0).abs() < 0.01);
        assert!((items[1].y - 519.0).abs() < 0.01);
        assert!((items[1].width - 4.6).abs() < 0.01);
        assert!((items[1].fidelity.as_ref().unwrap().glyphs[0].x1 - 4.6).abs() < 0.01);
    }

    #[test]
    fn form_resources_do_not_collide_with_page_resources() {
        let (doc, page_id) = simple_doc_with_form(
            b"BT /F1 12 Tf 1 0 0 1 100 500 Tm (FORM) Tj ET",
            b"BT /F1 12 Tf 1 0 0 1 100 450 Tm (PAGE) Tj ET",
            Some(500),
            None,
            None,
        );
        let items = extract_doc_fidelity_items(&doc, page_id);
        let form = items.iter().find(|item| item.text == "FORM").unwrap();
        let page = items.iter().find(|item| item.text == "PAGE").unwrap();

        assert!((form.width - 24.0).abs() < 0.01);
        assert!((page.width - 28.8).abs() < 0.01);
        assert_eq!(form.font, "Courier");
        assert_eq!(form.font_tag, "F1");
        assert_eq!(page.font, "Helvetica");
        assert_eq!(page.font_tag, "F1");
        assert_eq!(form.fidelity.as_ref().unwrap().font, "Courier");
        assert_eq!(page.fidelity.as_ref().unwrap().font, "Helvetica");
    }

    #[test]
    fn form_named_actual_text_is_resolved_in_its_resource_scope() {
        use lopdf::{dictionary, Object};

        let properties = dictionary! {
            "P1" => dictionary! {
                "ActualText" => Object::string_literal("replacement"),
                "MCID" => Object::Integer(7),
            },
        };
        let (doc, page_id) = simple_doc_with_form(
            b"BT /F1 12 Tf 1 0 0 1 100 500 Tm /Span /P1 BDC (raw) Tj EMC ET",
            b"",
            Some(600),
            None,
            Some(properties),
        );
        let items = extract_doc_fidelity_items(&doc, page_id);

        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "replacement");
        assert_eq!(items[0].mcid, Some(7));
    }

    #[test]
    fn form_graphics_state_is_restored_before_page_text() {
        let (doc, page_id) = simple_doc_with_form(
            b"3 Tr BT /F1 12 Tf 1 0 0 1 100 500 Tm (HIDDEN) Tj ET",
            b"BT /F1 12 Tf 1 0 0 1 100 450 Tm (PAGE) Tj ET",
            None,
            None,
            None,
        );
        let items = extract_doc_fidelity_items(&doc, page_id);

        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "PAGE");
    }

    #[test]
    fn double_quote_sets_spacing_moves_line_and_shows_text() {
        let items = extract_simple_raw_items(
            b"BT /F1 12 Tf 12 TL 1 0 0 1 100 512 Tm 20 2 (AB) \" (CD) Tj ET",
        );
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].text, "AB");
        assert!((items[0].y - 500.0).abs() < 0.01);
        assert!((items[0].width - 18.4).abs() < 0.01);
        assert_eq!(items[1].text, "CD");
        assert!((items[1].x - 118.4).abs() < 0.01);
    }

    #[test]
    fn text_rendering_mode_persists_between_text_objects() {
        let items = extract_simple_raw_items(
            b"BT /F1 12 Tf 3 Tr 1 0 0 1 100 500 Tm (A) Tj ET BT 1 0 0 1 100 480 Tm (B) Tj ET",
        );
        assert!(items.is_empty());
    }

    #[test]
    fn tj_inferred_space_does_not_duplicate_a_literal_space() {
        let items = extract_simple_raw_items(
            b"BT /F1 12 Tf 1 0 0 1 100 500 Tm [(General) -300 ( statutory)] TJ ET",
        );

        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "General statutory");
    }

    #[test]
    fn tj_adjacent_literals_do_not_duplicate_their_boundary_space() {
        let items = extract_simple_raw_items(
            b"BT /F1 12 Tf 1 0 0 1 100 500 Tm [(General ) -300 ( statutory)] TJ ET",
        );

        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "General statutory");
    }

    #[test]
    fn painted_bold_survives_text_objects_and_graphics_state() {
        let items = extract_simple_items(
            b"
            0.3 w 2 Tr BT /F1 12 Tf 72 700 Td (Lead) Tj ET
            BT /F1 12 Tf 72 680 Td (Still bold) Tj ET
            q 0 Tr BT /F1 12 Tf 72 660 Td (Plain) Tj ET Q
            BT /F1 12 Tf 72 640 Td (Restored) Tj ET
            0 Tr BT /F1 12 Tf 72 620 Td (Body) Tj ET",
        );
        let styles: Vec<_> = items.iter().map(|i| (i.text.as_str(), i.is_bold)).collect();
        assert_eq!(
            styles,
            [
                ("Lead", true),
                ("Still bold", true),
                ("Plain", false),
                ("Restored", true),
                ("Body", false)
            ]
        );
    }

    #[test]
    fn runs_painted_outside_their_clip_are_left_out_even_when_invisible_text_is_wanted() {
        use crate::tounicode::FontCMaps;

        let content = b"
            BT /F1 12 Tf 72 700 Td (Body) Tj ET
            q 72 400 300 200 re W n
            BT /F1 12 Tf 80 500 Td (Inside) Tj ET
            BT /F1 12 Tf 80 300 Td (Below) Tj ET
            BT /F1 12 Tf 80 395 Td (Straddling) Tj ET
            Q
            BT /F1 12 Tf 80 200 Td (After) Tj ET";
        let (doc, page_id) = simple_doc_with_content(content);
        let font_cmaps = FontCMaps::from_doc(&doc);
        let extract = |include_invisible: bool| {
            let ((items, _, _, _), _, _, skipped_invisible, _) = extract_page_text_items(
                &doc,
                page_id,
                1,
                &font_cmaps,
                include_invisible,
                &mut FontProductCache::new(),
                &mut FormWalkBudget::new(),
            )
            .unwrap();
            let mut texts: Vec<String> = items.into_iter().map(|item| item.text).collect();
            texts.sort();
            (texts, skipped_invisible)
        };

        // Clipped-away runs are not an invisible layer: `include_invisible`
        // does not bring them back, and they do not trigger the retry that
        // recovers render-mode-3 text.
        for include_invisible in [false, true] {
            let (texts, skipped_invisible) = extract(include_invisible);
            assert_eq!(texts, ["After", "Body", "Inside", "Straddling"]);
            assert!(!skipped_invisible);
        }
    }

    #[test]
    fn painted_bold_covers_supported_page_show_operators() {
        for show in ["(Styled) Tj", "[(Sty) (led)] TJ", "(Styled) '"] {
            let content = format!("0.3 w 2 Tr BT /F1 12 Tf 72 700 Td {show} ET");
            let items = extract_simple_items(content.as_bytes());
            assert_eq!(items.len(), 1, "{show}: {items:?}");
            assert_eq!(items[0].text, "Styled");
            assert!(items[0].is_bold, "{show}: {items:?}");
        }
    }

    #[test]
    fn painted_bold_reaches_an_actual_text_span() {
        // The span's replacement text is emitted at EMC in place of the
        // glyphs painted inside it; the fill-and-stroke that made those
        // glyphs heavier makes the item bold, on the paint's account.
        let items = extract_simple_items(
            b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC (Fake) Tj EMC ET",
        );
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "Real");
        assert!(items[0].is_bold);
        assert_eq!(items[0].bold_source, Some(BoldSource::Painted));
        let plain = extract_simple_items(
            b"BT /F1 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC (Fake) Tj EMC ET",
        );
        assert_eq!(plain.len(), 1);
        assert!(!plain[0].is_bold);
        assert_eq!(plain[0].bold_source, None);

        // A span that painted no glyph has no paint to read, whatever the
        // state in force.
        let empty = extract_simple_items(
            b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC EMC ET",
        );
        assert_eq!(empty.len(), 1);
        assert_eq!(empty[0].text, "Real");
        assert!(!empty[0].is_bold);
        assert_eq!(empty[0].bold_source, None);

        // The font that painted the glyphs is the one judged: a symbol face
        // is a glyph drawing, not emphasis, whatever the replacement says,
        // and the `Tf` in force at EMC does not stand in for it.
        let fonts = [("F1", "Helvetica"), ("F2", "Wingdings")];
        let symbols = extract_items_with_fonts(
            b"0.3 w 2 Tr BT /F2 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC (n) Tj EMC ET",
            &fonts,
        );
        assert_eq!(symbols.len(), 1);
        assert!(!symbols[0].is_bold);
        let switched = extract_items_with_fonts(
            b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC (Fake) Tj /F2 12 Tf EMC ET",
            &fonts,
        );
        assert_eq!(switched.len(), 1);
        assert!(switched[0].is_bold);
        assert_eq!(switched[0].bold_source, Some(BoldSource::Painted));
    }

    #[test]
    fn painted_bold_restores_paint_and_preserves_explicit_font_styles() {
        let items = extract_simple_items(
            b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td (Lead) Tj ET
              q 1 0 0 RG BT /F1 12 Tf 72 680 Td (Outline) Tj ET Q
              BT /F1 12 Tf 72 660 Td (Restored) Tj ET",
        );
        assert_eq!(
            items.iter().map(|i| i.is_bold).collect::<Vec<_>>(),
            [true, false, true]
        );

        for (subtype, name, expected_bold, expected_italic) in [
            ("Type1", "Helvetica-BoldOblique", true, true),
            ("Type3", "Helvetica", false, false),
            ("Unknown", "Helvetica", false, false),
            ("Type1", "Wingdings", false, false),
        ] {
            let (mut doc, page_id) =
                simple_doc_with_content(b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td (A) Tj ET");
            let font = doc.get_object_mut((1, 0)).unwrap().as_dict_mut().unwrap();
            font.set("Subtype", Object::Name(subtype.as_bytes().to_vec()));
            font.set("BaseFont", Object::Name(name.as_bytes().to_vec()));
            let font_cmaps = FontCMaps::from_doc(&doc);
            let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
                &doc,
                page_id,
                1,
                &font_cmaps,
                false,
                &mut FontProductCache::new(),
                &mut FormWalkBudget::new(),
            )
            .unwrap();
            assert_eq!(items.len(), 1, "{name}");
            assert_eq!(items[0].is_bold, expected_bold, "{name}");
            assert_eq!(items[0].is_italic, expected_italic, "{name}");
        }
    }

    #[test]
    fn stroke_only_clip_and_hairline_text_do_not_gain_bold() {
        for setup in [
            "0 Tr",
            "1 Tr",
            "3 Tr",
            "4 Tr",
            "5 Tr",
            "7 Tr",
            "0 w 2 Tr",
            "0.001 w 2 Tr",
            "1 0 0 RG 2 Tr",
            "[1 2] 0 d 2 Tr",
            "/Unknown gs 2 Tr",
        ] {
            let content = format!("{setup} BT /F1 12 Tf 72 700 Td (Body) Tj ET");
            let items = extract_simple_items(content.as_bytes());
            assert!(items.iter().all(|i| !i.is_bold), "{setup}: {items:?}");
        }
        let items = extract_simple_items(b"0.3 w 6 Tr BT /F1 12 Tf 72 700 Td (Weighted) Tj ET");
        assert!(items[0].is_bold);
    }

    #[test]
    fn painted_bold_preserves_word_boundary_and_plain_text() {
        let items =
            extract_simple_items(b"BT /F1 12 Tf 72 700 Td 0.3 w 2 Tr (Lead) Tj 0 Tr ( body) Tj ET");
        assert_eq!(items.len(), 2);
        let line = crate::types::TextLine {
            items,
            y: 700.0,
            page: 1,
            adaptive_threshold: 0.1,
        };
        assert_eq!(line.text(), "Lead body");
        assert_eq!(
            line.text_with_formatting(true, false, false),
            "**Lead** body"
        );
    }

    #[test]
    fn invisible_text_state_persists_and_explicit_recovery_preserves_text() {
        let content = b"0.3 w 3 Tr BT /F1 12 Tf 72 700 Td (First) Tj ET
              BT /F1 12 Tf 72 680 Td 3 Tr (Hidden) Tj ET
              BT /F1 12 Tf 72 660 Td (Layer body) Tj ET";
        assert!(extract_simple_items(content).is_empty());
        let (doc, page_id) = simple_doc_with_content(content);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &FontCMaps::from_doc(&doc),
            true,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        assert_eq!(
            items
                .iter()
                .map(|item| item.text.as_str())
                .collect::<Vec<_>>(),
            ["First", "Hidden", "Layer body"]
        );
        assert!(items.iter().all(|item| !item.is_bold));
    }

    #[test]
    fn unresolved_ancestor_type3_font_does_not_gain_painted_bold() {
        use lopdf::{dictionary, Stream};

        let (mut doc, page_id) =
            simple_doc_with_content(b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td (A) Tj ET");
        let glyph = doc.add_object(Stream::new(
            dictionary! {},
            b"600 0 0 0 600 700 d1 0 0 600 700 re f".to_vec(),
        ));
        let font = doc.get_object_mut((1, 0)).unwrap().as_dict_mut().unwrap();
        font.set("Subtype", "Type3");
        font.set(
            "FontMatrix",
            vec![
                0.001.into(),
                0.into(),
                0.into(),
                0.001.into(),
                0.into(),
                0.into(),
            ],
        );
        font.set("FontBBox", vec![0.into(), 0.into(), 600.into(), 700.into()]);
        font.set("CharProcs", dictionary! { "A" => Object::Reference(glyph) });
        font.set(
            "Encoding",
            dictionary! { "Differences" => vec![65.into(), Object::Name(b"A".to_vec())] },
        );

        let resources = doc
            .get_dictionary_mut(page_id)
            .unwrap()
            .remove(b"Resources")
            .unwrap();
        let catalog = doc.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let parent = doc
            .get_dictionary(catalog)
            .unwrap()
            .get(b"Pages")
            .unwrap()
            .as_reference()
            .unwrap();
        doc.get_dictionary_mut(parent)
            .unwrap()
            .set("Resources", resources);
        doc.get_dictionary_mut(page_id)
            .unwrap()
            .set("Parent", Object::Reference(parent));
        // Direct ancestor resources are not resolved by the current font
        // reader. An unresolved name must not bypass the Type3 exclusion.
        assert!(doc.get_page_fonts(page_id).unwrap().is_empty());
        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "A");
        assert!(!items[0].is_bold);
    }

    #[test]
    fn test_dedup_rects_identical() {
        let mut rects = vec![rect(0.0, 0.0, 612.0, 792.0, 1); 3759];
        dedup_rects(&mut rects);
        assert_eq!(rects.len(), 1);
    }

    #[test]
    fn test_dedup_rects_within_tolerance() {
        let mut rects = vec![
            rect(10.0, 20.0, 100.0, 50.0, 1),
            rect(10.2, 20.1, 100.3, 50.4, 1),
        ];
        dedup_rects(&mut rects);
        assert_eq!(rects.len(), 1);
    }

    #[test]
    fn test_dedup_rects_distinct_kept() {
        let mut rects = vec![
            rect(10.0, 20.0, 100.0, 50.0, 1),
            rect(120.0, 20.0, 100.0, 50.0, 1),
            rect(10.0, 80.0, 100.0, 50.0, 1),
        ];
        dedup_rects(&mut rects);
        assert_eq!(rects.len(), 3);
    }

    #[test]
    fn test_dedup_rects_different_pages_kept() {
        let mut rects = vec![
            rect(0.0, 0.0, 612.0, 792.0, 1),
            rect(0.0, 0.0, 612.0, 792.0, 2),
        ];
        dedup_rects(&mut rects);
        assert_eq!(rects.len(), 2);
    }

    #[test]
    fn test_dedup_rects_empty_and_single() {
        let mut empty: Vec<PdfRect> = vec![];
        dedup_rects(&mut empty);
        assert!(empty.is_empty());

        let mut single = vec![rect(1.0, 2.0, 3.0, 4.0, 1)];
        dedup_rects(&mut single);
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn thick_stroked_rule_does_not_mark_underline() {
        let content = b"BT /F1 12 Tf 1 0 0 1 100 500 Tm (THICK) Tj ET
4 w
100 498 m 170 498 l S
BT /F1 12 Tf 1 0 0 1 100 480 Tm (THIN) Tj ET
1 w
100 478 m 160 478 l S";

        let items = extract_simple_items(content);
        let thick = items.iter().find(|item| item.text == "THICK").unwrap();
        let thin = items.iter().find(|item| item.text == "THIN").unwrap();

        assert!(!thick.is_underline);
        assert!(thin.is_underline);
    }

    #[test]
    fn rotated_page_underline_is_detected_after_coordinate_correction() {
        let content = b"BT /F1 12 Tf 0 1 -1 0 200 100 Tm (HELLO) Tj ET
BT /F1 12 Tf 0 1 -1 0 240 100 Tm (WORLD) Tj ET
1 w
202 100 m 202 170 l S";

        let items = extract_simple_items(content);
        let hello = items.iter().find(|item| item.text == "HELLO").unwrap();
        let world = items.iter().find(|item| item.text == "WORLD").unwrap();

        assert!(hello.is_underline);
        assert!(!world.is_underline);
    }

    #[test]
    fn quote_operator_text_carries_advance_width() {
        // `'` (move-to-next-line-and-show-text) must retain the string's
        // advance width like Tj — zero-width items are invisible to
        // geometric underline/strikeout detection.
        let content = b"BT /F1 12 Tf 12 TL 1 0 0 1 100 512 Tm (first) Tj (struck) ' ET
1 w
99 503 m 145 503 l S";

        let items = extract_simple_items(content);
        let struck = items.iter().find(|item| item.text == "struck").unwrap();

        // 6 glyphs x 600/1000 x 12pt = 43.2pt, drawn one leading below Tm.
        assert!((struck.width - 43.2).abs() < 0.1);
        assert!((struck.y - 500.0).abs() < 0.1);
        assert!(struck.is_strikeout);
        assert!(!struck.is_underline);
    }

    #[test]
    fn quote_operator_advances_text_matrix() {
        // Text shown after `'` on the same line must start past the shown
        // string: "CD" lands at x=114.4 (2 glyphs x 600/1000 x 12pt after
        // x=100), flush against "AB", so the merge pass joins them. Without
        // the advance "CD" overlaps "AB" at x=100 and the items stay apart.
        let content = b"BT /F1 12 Tf 12 TL 1 0 0 1 100 512 Tm (AB) ' (CD) Tj ET";

        let items = extract_simple_items(content);
        let merged = items.iter().find(|item| item.text == "ABCD").unwrap();

        assert!((merged.x - 100.0).abs() < 0.1);
        assert!((merged.width - 28.8).abs() < 0.1);
        assert!((merged.y - 500.0).abs() < 0.1);
    }

    #[test]
    fn double_quote_operator_sets_spacing_moves_to_the_next_line_and_shows_text() {
        // `aw ac string "` is `aw Tw ac Tc string '`: the word and character
        // spacing apply to the string it shows and stay in force after it.
        // "a b" is 3 glyphs x 7.2pt, plus 1pt of character spacing per glyph
        // and 2pt of word spacing for its space: 26.6pt, one leading below.
        let content =
            b"BT /F1 12 Tf 12 TL 1 0 0 1 100 512 Tm (first) Tj 2 1 (a b) \" T* (c d) Tj ET";
        let items = extract_simple_items(content);
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["first", "a b", "c d"]);
        let shown = &items[1];
        assert!((shown.x - 100.0).abs() < 0.1, "{shown:?}");
        assert!((shown.y - 500.0).abs() < 0.1, "{shown:?}");
        assert!((shown.width - 26.6).abs() < 0.1, "{shown:?}");
        // The next line is measured with the spacing `"` set.
        let after = &items[2];
        assert!((after.y - 488.0).abs() < 0.1, "{after:?}");
        assert!((after.width - 26.6).abs() < 0.1, "{after:?}");
        // The text `"` shows reads like any other run's, paint included.
        assert_eq!(shown.render_mode, Some(0));
        assert_eq!(shown.fill_color, Some([0, 0, 0]));
    }

    /// `(text, fill_color, stroke_color, render_mode)` of each item.
    #[allow(clippy::type_complexity)]
    fn paint_of(items: &[TextItem]) -> Vec<(&str, Option<[u8; 3]>, Option<[u8; 3]>, Option<u8>)> {
        items
            .iter()
            .map(|item| {
                (
                    item.text.as_str(),
                    item.fill_color,
                    item.stroke_color,
                    item.render_mode,
                )
            })
            .collect()
    }

    #[test]
    fn runs_report_the_paint_they_were_shown_with() {
        const BLACK: Option<[u8; 3]> = Some([0, 0, 0]);
        let items = extract_simple_items(
            b"BT /F1 12 Tf 72 700 Td (Black) Tj ET
              1 0 0 rg BT /F1 12 Tf 72 680 Td (Red) Tj ET
              0 0 1 0 k 0 1 0 RG 2 Tr BT /F1 12 Tf 72 660 Td [(Yel) -250 (low)] TJ ET
              0.5 g 0 Tr BT /F1 12 Tf 12 TL 72 652 Td (Gray) ' ET",
        );
        assert_eq!(
            paint_of(&items),
            [
                ("Black", BLACK, BLACK, Some(0)),
                ("Red", Some([255, 0, 0]), BLACK, Some(0)),
                ("Yel low", Some([255, 255, 0]), Some([0, 255, 0]), Some(2)),
                ("Gray", Some([128, 128, 128]), Some([0, 255, 0]), Some(0)),
            ]
        );
    }

    #[test]
    fn paint_and_render_mode_are_restored_by_q_and_hold_across_text_objects() {
        const BLUE: Option<[u8; 3]> = Some([0, 0, 255]);
        const BLACK: Option<[u8; 3]> = Some([0, 0, 0]);
        let items = extract_simple_items(
            b"0 0 1 rg 1 Tr BT /F1 12 Tf 72 700 Td (Outer) Tj ET
              q 1 0 0 rg 0.5 G 0 Tr BT /F1 12 Tf 72 680 Td (Inner) Tj ET Q
              BT /F1 12 Tf 72 660 Td (Restored) Tj ET
              BT /F1 12 Tf 72 640 Td 0 Tr (Set) Tj ET
              BT /F1 12 Tf 72 620 Td (Kept) Tj ET",
        );
        assert_eq!(
            paint_of(&items),
            [
                ("Outer", BLUE, BLACK, Some(1)),
                ("Inner", Some([255, 0, 0]), Some([128, 128, 128]), Some(0)),
                ("Restored", BLUE, BLACK, Some(1)),
                ("Set", BLUE, BLACK, Some(0)),
                ("Kept", BLUE, BLACK, Some(0)),
            ]
        );
    }

    #[test]
    fn invisible_runs_report_their_mode_and_stay_hidden_across_text_objects() {
        use crate::tounicode::FontCMaps;

        // "Hidden" is shown under `3 Tr` inside its own text object and is
        // left out unless the invisible layer is asked for. "Carried" is
        // shown in the next text object: the render mode is graphics state
        // (PDF 32000-1, 9.3.1) and is still 3 there, so it is hidden too and
        // reports so when the invisible layer is asked for.
        let content = b"BT /F1 12 Tf 72 700 Td (Shown) Tj 0 -20 Td 3 Tr (Hidden) Tj ET
              BT /F1 12 Tf 72 660 Td (Carried) Tj ET
              0 Tr BT /F1 12 Tf 72 640 Td (Again) Tj ET";
        let (doc, page_id) = simple_doc_with_content(content);
        let font_cmaps = FontCMaps::from_doc(&doc);
        let extract = |include_invisible: bool| {
            let ((items, _, _, _), _, _, skipped_invisible, _) = extract_page_text_items(
                &doc,
                page_id,
                1,
                &font_cmaps,
                include_invisible,
                &mut FontProductCache::new(),
                &mut FormWalkBudget::new(),
            )
            .unwrap();
            let modes: Vec<(String, Option<u8>)> = items
                .into_iter()
                .map(|item| (item.text, item.render_mode))
                .collect();
            (modes, skipped_invisible)
        };
        let owned = |pairs: &[(&str, u8)]| -> Vec<(String, Option<u8>)> {
            pairs
                .iter()
                .map(|&(text, mode)| (text.to_string(), Some(mode)))
                .collect()
        };
        assert_eq!(
            extract(false),
            (owned(&[("Shown", 0), ("Again", 0)]), true)
        );
        assert_eq!(
            extract(true),
            (
                owned(&[("Shown", 0), ("Hidden", 3), ("Carried", 3), ("Again", 0)]),
                false
            )
        );
    }

    #[test]
    fn actual_text_span_reports_the_paint_of_its_first_painted_glyph() {
        let items = extract_simple_items(
            b"BT /F1 12 Tf 72 700 Td 1 0 0 rg 1 Tr /Span << /ActualText (Real) >> BDC
              () Tj (Fa) Tj 0 0 1 rg 0 Tr (ke) Tj 0 g EMC ET",
        );
        assert_eq!(
            paint_of(&items),
            [("Real", Some([255, 0, 0]), Some([0, 0, 0]), Some(1))]
        );
        // A span that painted nothing reports the paint in force at its end.
        let empty = extract_simple_items(
            b"BT /F1 12 Tf 72 700 Td 1 0 0 rg /Span << /ActualText (Real) >> BDC 0 0 1 rg EMC ET",
        );
        assert_eq!(
            paint_of(&empty),
            [("Real", Some([0, 0, 255]), Some([0, 0, 0]), Some(0))]
        );
    }

    #[test]
    fn actual_text_span_is_made_heavier_by_the_paint_of_its_first_painted_glyph() {
        // Paint set after the span's first glyph changes neither its
        // reported render mode nor whether its fill and stroke add weight.
        let reset = extract_simple_items(
            b"0.3 w 2 Tr BT /F1 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC
              (Fake) Tj 0 Tr EMC ET",
        );
        assert_eq!(reset.len(), 1);
        assert_eq!(reset[0].render_mode, Some(2));
        assert!(reset[0].is_bold);
        assert_eq!(reset[0].bold_source, Some(BoldSource::Painted));
        let set_late = extract_simple_items(
            b"0.3 w BT /F1 12 Tf 72 700 Td /Span << /ActualText (Real) >> BDC
              (Fake) Tj 2 Tr EMC ET",
        );
        assert_eq!(set_late.len(), 1);
        assert_eq!(set_late[0].render_mode, Some(0));
        assert!(!set_late[0].is_bold);
        assert_eq!(set_late[0].bold_source, None);
    }

    #[test]
    fn double_quote_operator_outside_a_text_object_is_ignored() {
        // Like `Tj` and `TJ` outside a text object, `"` there shows nothing
        // and sets no spacing: "b c" is measured without the 5pt of word
        // spacing it would add, 3 glyphs x 7.2pt.
        let items = extract_simple_items(
            b"BT /F1 12 Tf 12 TL 72 700 Td (a) Tj ET 5 1 (stray) \" BT /F1 12 Tf 72 680 Td (b c) Tj ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["a", "b c"]);
        assert!((items[1].width - 21.6).abs() < 0.1, "{:?}", items[1]);
    }

    #[test]
    fn text_rise_shifts_item_baseline() {
        // Ts displaces the glyph origin vertically without touching the
        // advance; the next run at rise 0 must return to the original
        // baseline and follow the raised run horizontally.
        let content =
            b"BT /F1 12 Tf 1 0 0 1 100 500 Tm (base) Tj 5 Ts (super) Tj 0 Ts (after) Tj ET";

        let items = extract_simple_items(content);
        let base = items.iter().find(|item| item.text == "base").unwrap();
        let raised = items.iter().find(|item| item.text == "super").unwrap();
        let after = items.iter().find(|item| item.text == "after").unwrap();

        assert!((base.y - 500.0).abs() < 0.1);
        assert!((raised.y - 505.0).abs() < 0.1);
        assert!((after.y - 500.0).abs() < 0.1);
        assert!(after.x > raised.x);
    }

    #[test]
    fn actual_text_item_uses_glyph_rise() {
        // The ActualText replacement item must render at the rise in
        // effect when its glyphs were drawn — not the unshifted BDC
        // baseline, and not whatever rise is set by EMC time.
        let content = b"BT /F1 12 Tf 1 0 0 1 100 500 Tm \
/Span <</ActualText (super) >> BDC 5 Ts (sup) Tj 0 Ts EMC (after) Tj ET";

        let items = extract_simple_items(content);
        let sup = items.iter().find(|item| item.text == "super").unwrap();
        let after = items.iter().find(|item| item.text == "after").unwrap();

        assert!((sup.y - 505.0).abs() < 0.1);
        assert!((after.y - 500.0).abs() < 0.1);
    }

    #[test]
    fn actual_text_shown_with_quote_op_uses_moved_risen_baseline() {
        // When the tagged span's show op is `'`, the glyph position is
        // only known AFTER its line move — falling back to the BDC-entry
        // matrix would place the item on the previous line, unrisen.
        let content = b"BT /F1 12 Tf 14 TL 1 0 0 1 100 500 Tm \
/Span <</ActualText (replaced) >> BDC 3 Ts (raw) ' 0 Ts EMC ET";

        let items = extract_simple_items(content);
        let item = items.iter().find(|item| item.text == "replaced").unwrap();

        // Line move: 500 - 14 = 486; rise: +3 -> 489.
        assert!((item.y - 489.0).abs() < 0.1);
        assert!(item.width > 0.0);
    }

    #[test]
    fn strikeout_detected_on_risen_text() {
        // The rule crosses the glyphs at their risen position; without the
        // rise in item.y the strike window sits 4pt too low and misses.
        let content = b"BT /F1 12 Tf 1 0 0 1 100 500 Tm 4 Ts (struck) Tj ET
1 w
99 507 m 145 507 l S";

        let items = extract_simple_items(content);
        let struck = items.iter().find(|item| item.text == "struck").unwrap();

        assert!((struck.y - 504.0).abs() < 0.1);
        assert!(struck.is_strikeout);
        assert!(!struck.is_underline);
    }

    #[test]
    fn test_skip_excessive_operations() {
        use crate::tounicode::FontCMaps;
        use lopdf::{dictionary, Object, Stream};

        let mut doc = lopdf::Document::new();

        // "0 0 m\n" = 6 bytes per op, 1_100_000 ops → ~6.6 MB content stream
        let ops_bytes = "0 0 m\n".repeat(1_100_000).into_bytes();
        let stream = Stream::new(dictionary! {}, ops_bytes);
        let content_id = doc.add_object(Object::Stream(stream));

        let page_dict = dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content_id),
            "Resources" => dictionary! {},
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        };
        let page_id = doc.add_object(page_dict);

        // Register the page so get_page_content can find it
        let pages_dict = dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        };
        let pages_id = doc.add_object(pages_dict);
        let catalog = dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages_id),
        };
        doc.add_object(catalog);

        let font_cmaps = FontCMaps::from_doc(&doc);
        let result = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        let ((items, rects, lines, _rules), _has_gid, _coords_rotated, _skipped_invisible, _) =
            result;
        assert!(items.is_empty());
        assert!(rects.is_empty());
        assert!(lines.is_empty());
    }

    #[test]
    fn test_q_restores_current_font_for_text_decoding() {
        use crate::tounicode::FontCMaps;
        use lopdf::{dictionary, Object, Stream};

        fn cmap_stream(dst_hex: &str) -> Stream {
            let cmap = format!(
                r#"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Test-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfchar
<41> <{dst_hex}>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end"#
            );
            Stream::new(dictionary! {}, cmap.into_bytes())
        }

        let mut doc = lopdf::Document::new();
        let f1_cmap = doc.add_object(Object::Stream(cmap_stream("0058"))); // X
        let f2_cmap = doc.add_object(Object::Stream(cmap_stream("0059"))); // Y
        let f1 = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "ToUnicode" => Object::Reference(f1_cmap),
        });
        let f2 = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "ToUnicode" => Object::Reference(f2_cmap),
        });

        let content = b"BT /F1 12 Tf 10 700 Tm <41> Tj ET
q
BT /F2 12 Tf 20 700 Tm <41> Tj ET
Q
BT 30 700 Tm <41> Tj ET";
        let content_id = doc.add_object(Object::Stream(Stream::new(
            dictionary! {},
            content.to_vec(),
        )));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content_id),
            "Resources" => dictionary! {
                "Font" => dictionary! {
                    "F1" => Object::Reference(f1),
                    "F2" => Object::Reference(f2),
                },
            },
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages_id = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        });
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages_id),
        });
        doc.trailer.set("Root", Object::Reference(catalog_id));

        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        let text = items
            .iter()
            .map(|item| item.text.as_str())
            .collect::<String>();

        assert_eq!(text, "XYX");
    }

    /// Build a one-page document whose F1 font maps bytes 41-44 to Hebrew
    /// שלום letters (41→ש 42→ל 43→ו 44→ם) via ToUnicode, run extraction, and
    /// return the items.
    fn extract_hebrew_items(content: &[u8]) -> Vec<TextItem> {
        extract_hebrew_items_with(content, false)
    }

    /// `extract_hebrew_items` with invisible (render mode 3) text included,
    /// as the invisible-layer retry reads it.
    fn extract_hebrew_items_with(content: &[u8], include_invisible: bool) -> Vec<TextItem> {
        extract_items_with_cmap(content, HEBREW_CMAP, include_invisible)
    }

    const HEBREW_CMAP: &[u8] = br#"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Test-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
4 beginbfchar
<41> <05E9>
<42> <05DC>
<43> <05D5>
<44> <05DD>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end"#;

    /// A page with `F1`, a TrueType font WITHOUT width metrics whose
    /// ToUnicode is `cmap`, `F2`, a measured 600-unit Helvetica, and `F3`,
    /// the same glyphs as `F1` with 500-unit widths.
    fn extract_items_with_cmap(
        content: &[u8],
        cmap: &[u8],
        include_invisible: bool,
    ) -> Vec<TextItem> {
        extract_items_with_cmap_and_form(content, cmap, None, include_invisible)
    }

    /// [`extract_items_with_cmap`] with an optional Form XObject `X1`
    /// holding `form`, drawn with the page's fonts.
    fn extract_items_with_cmap_and_form(
        content: &[u8],
        cmap: &[u8],
        form: Option<&[u8]>,
        include_invisible: bool,
    ) -> Vec<TextItem> {
        use crate::tounicode::FontCMaps;
        use lopdf::{dictionary, Object, Stream};

        let mut doc = lopdf::Document::new();
        let cmap_id = doc.add_object(Object::Stream(Stream::new(dictionary! {}, cmap.to_vec())));
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "TrueType",
            "BaseFont" => "TestHebrew",
            "ToUnicode" => Object::Reference(cmap_id),
        });
        let widths: Vec<Object> = (0..=255).map(|_| 600.into()).collect();
        let measured_font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "FirstChar" => 0,
            "LastChar" => 255,
            "Widths" => Object::Array(widths),
        });
        let measured_hebrew_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "TrueType",
            "BaseFont" => "TestHebrew",
            "FirstChar" => 65,
            "LastChar" => 68,
            "Widths" => Object::Array(vec![500.into(), 500.into(), 500.into(), 500.into()]),
            "ToUnicode" => Object::Reference(cmap_id),
        });
        let fonts = || {
            dictionary! {
                "F1" => Object::Reference(font_id),
                "F2" => Object::Reference(measured_font_id),
                "F3" => Object::Reference(measured_hebrew_id),
            }
        };
        let mut resources = dictionary! { "Font" => fonts() };
        if let Some(form) = form {
            let form_id = doc.add_object(Object::Stream(Stream::new(
                dictionary! {
                    "Type" => "XObject",
                    "Subtype" => "Form",
                    "BBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
                    "Resources" => dictionary! { "Font" => fonts() },
                },
                form.to_vec(),
            )));
            resources.set(
                "XObject",
                dictionary! { "X1" => Object::Reference(form_id) },
            );
        }
        let content_id = doc.add_object(Object::Stream(Stream::new(
            dictionary! {},
            content.to_vec(),
        )));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content_id),
            "Resources" => resources,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages_id = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        });
        let catalog = dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages_id),
        };
        doc.add_object(catalog);

        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            include_invisible,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        items
    }

    const SHALOM_LOGICAL: &str = "\u{05E9}\u{05DC}\u{05D5}\u{05DD}"; // שלום

    #[test]
    fn items_carry_family_name_and_resource_tag() {
        // `font` is the resolved /BaseFont family name; `font_tag` keeps the
        // raw page resource tag so consumers can partition by font program
        // even when two resources share a family.
        let content = b"BT /F1 12 Tf 100 700 Tm <44434241> Tj ET";
        let items = extract_hebrew_items(content);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].font, "TestHebrew");
        assert_eq!(items[0].font_tag, "F1");
    }

    #[test]
    fn visual_order_hebrew_ops_are_reversed() {
        // Two show ops on one baseline painted left-to-right, each holding
        // the visual (reversed) string — the shaped-visible-text convention.
        let content = b"BT /F1 12 Tf 100 700 Tm <44434241> Tj 60 0 Td <44434241> Tj ET";
        let items = extract_hebrew_items(content);
        assert_eq!(items.len(), 2);
        for item in &items {
            assert_eq!(item.text, SHALOM_LOGICAL, "visual run must be reversed");
        }
    }

    #[test]
    fn invisible_logical_order_hebrew_ops_stay_logical() {
        // Two invisible show ops positioned right-to-left, each already in
        // reading order — the OCR-text-layer convention, read with the
        // invisible layer included. Their runs display nothing and cast no
        // visual-storage vote: they must NOT be reversed.
        let content =
            b"BT 3 Tr /F1 12 Tf 1 0 0 1 160 700 Tm <41424344> Tj -60 0 Td <41424344> Tj ET";
        let items = extract_hebrew_items_with(content, true);
        assert_eq!(items.len(), 2);
        for item in &items {
            assert_eq!(
                item.text, SHALOM_LOGICAL,
                "logical run must not be reversed"
            );
        }
    }

    #[test]
    fn visual_order_hebrew_ops_shown_in_reading_order_are_reversed() {
        // Two visible show ops positioned right-to-left — shown in reading
        // order — each holding the visual (reversed) string painted
        // forwards: the walk alone would read as logical storage, but a
        // visible run of several letters painted forwards can only be
        // visual storage, so each run is reversed.
        let content = b"BT /F1 12 Tf 1 0 0 1 160 700 Tm <44434241> Tj -60 0 Td <44434241> Tj ET";
        let items = extract_hebrew_items(content);
        assert_eq!(items.len(), 2);
        for item in &items {
            assert_eq!(item.text, SHALOM_LOGICAL, "visual run must be reversed");
        }
    }

    #[test]
    fn white_logical_order_hebrew_ops_cast_no_visual_vote() {
        // White text is not seen: like an invisible layer, logical-order
        // runs placed right to left in white cast no visual-storage vote
        // and keep their reading.
        let content =
            b"BT 1 g /F1 12 Tf 1 0 0 1 160 700 Tm <41424344> Tj -60 0 Td <41424344> Tj ET";
        let items = extract_hebrew_items(content);
        assert_eq!(items.len(), 2);
        for item in &items {
            assert_eq!(
                item.text, SHALOM_LOGICAL,
                "white logical run must not be reversed"
            );
        }
    }

    #[test]
    fn a_form_inherits_the_pages_fill_for_the_storage_vote() {
        // `1 g` set by the page before `Do`: the form's runs paint white too.
        // Forms are interpreted as page content, so white runs are extracted
        // as they are on the page, and, unseen, cast no visual-storage vote:
        // logical-order runs placed right to left keep their reading. Once
        // the form sets its own black fill its runs count again:
        // visual-order runs shown in reading order are turned round.
        let logical = b"BT /F1 12 Tf 1 0 0 1 160 700 Tm <41424344> Tj -60 0 Td <41424344> Tj ET";
        let items =
            extract_items_with_cmap_and_form(b"1 g q /X1 Do Q", HEBREW_CMAP, Some(logical), false);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [SHALOM_LOGICAL, SHALOM_LOGICAL]);
        let visual = b"0 g BT /F1 12 Tf 1 0 0 1 160 700 Tm <44434241> Tj -60 0 Td <44434241> Tj ET";
        let items =
            extract_items_with_cmap_and_form(b"1 g q /X1 Do Q", HEBREW_CMAP, Some(visual), false);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [SHALOM_LOGICAL, SHALOM_LOGICAL]);
    }

    #[test]
    fn a_white_fill_does_not_hide_stroked_runs_from_the_vote() {
        // Stroked text (`1 Tr`) shows its stroke whatever the fill colour:
        // under a white fill, visual-order runs shown in reading order still
        // count as seen and are turned round.
        let content =
            b"BT 1 g 1 Tr /F1 12 Tf 1 0 0 1 160 700 Tm <44434241> Tj -60 0 Td <44434241> Tj ET";
        let items = extract_hebrew_items(content);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [SHALOM_LOGICAL, SHALOM_LOGICAL]);
    }

    #[test]
    fn a_forms_stroked_text_under_the_pages_white_fill_stays_visible() {
        // The inherited white fill hides only text painted with the fill: a
        // form that strokes its text (`1 Tr`) under the page's `1 g` is
        // extracted, and its visual-order run reads forwards.
        let stroked = b"BT 1 Tr /F1 12 Tf 1 0 0 1 100 700 Tm <44434241> Tj ET";
        let items =
            extract_items_with_cmap_and_form(b"1 g q /X1 Do Q", HEBREW_CMAP, Some(stroked), false);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [SHALOM_LOGICAL]);
    }

    #[test]
    fn a_forms_clip_only_text_reads_as_the_pages_whatever_the_fill() {
        // Clipping-only text (`7 Tr`) paints neither fill nor stroke, so the
        // fill it is shown under changes nothing: a form's run is extracted
        // as the same run on the page is, under the page's white fill and
        // under a black one alike.
        let clip_only = b"BT 7 Tr /F1 12 Tf 1 0 0 1 100 700 Tm <44434241> Tj ET";
        let items = extract_items_with_cmap_and_form(
            b"1 g q /X1 Do Q",
            HEBREW_CMAP,
            Some(clip_only),
            false,
        );
        assert_eq!(items.len(), 1, "{items:?}");
        let items = extract_items_with_cmap_and_form(
            b"0 g q /X1 Do Q",
            HEBREW_CMAP,
            Some(clip_only),
            false,
        );
        assert_eq!(items.len(), 1);
    }

    #[test]
    fn runs_painted_outside_their_clip_cast_no_vote() {
        // Visible visual-order runs parked outside their clip are left out
        // of the page; they must not decide the storage order of the
        // invisible logical-order layer that is on it.
        let content =
            b"q 0 0 10 10 re W n BT /F3 12 Tf 1 0 0 1 100 700 Tm <44434241> Tj 60 0 Td <44434241> Tj ET Q \
            BT 3 Tr /F1 12 Tf 1 0 0 1 160 600 Tm <41424344> Tj -60 0 Td <41424344> Tj ET";
        let items = extract_hebrew_items_with(content, true);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [SHALOM_LOGICAL, SHALOM_LOGICAL]);
    }

    #[test]
    fn clipped_runs_cast_no_logical_vote_either() {
        // Two runs parked outside their clip whose arrays move the pen
        // backwards past the painted glyphs — logical-storage evidence —
        // are left out of the page, so they must not turn the visible
        // visual-order runs on it into logical storage.
        let content =
            b"q 0 0 10 10 re W n BT /F3 12 Tf 1 0 0 1 400 700 Tm [<4142> 1200 <4344>] TJ ET Q \
            q 0 0 10 10 re W n BT /F3 12 Tf 1 0 0 1 400 650 Tm [<4142> 1200 <4344>] TJ ET Q \
            BT /F1 12 Tf 1 0 0 1 100 500 Tm <44434241> Tj 60 0 Td <44434241> Tj ET";
        let items = extract_hebrew_items(content);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [SHALOM_LOGICAL, SHALOM_LOGICAL]);
    }

    #[test]
    fn font_without_widths_marks_the_advance_unknown() {
        // The Hebrew test font carries no /Widths: the run's box is the em
        // alone and `advance_known` says so, instead of a zero width that
        // could also mean a genuine zero advance.
        let items = extract_hebrew_items(b"BT /F1 12 Tf 100 700 Td <41424344> Tj ET");
        assert_eq!(items.len(), 1);
        assert!(!items[0].advance_known);
        // Four glyphs at 12pt: a 24pt estimate laid along the baseline.
        assert_eq!((items[0].width, items[0].height), (24.0, 12.0));
    }

    #[test]
    fn width_less_estimate_counts_painted_glyphs_not_decoded_characters() {
        // One code whose ToUnicode entry is the two-letter "fi": the box is
        // one glyph's half em, not two characters' worth.
        const LIGATURE_CMAP: &[u8] = br#"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Test-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfchar
<45> <00660069>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end"#;
        let items =
            extract_items_with_cmap(b"BT /F1 12 Tf 100 700 Td <45> Tj ET", LIGATURE_CMAP, false);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "fi");
        assert!(!items[0].advance_known);
        assert_eq!(items[0].width, 6.0);
    }

    #[test]
    fn width_less_runs_lay_out_along_their_estimates() {
        // Without width metrics the cursor moves by the estimate the box
        // carries, so the next show operator starts where this one's estimate
        // ends instead of on top of it — for `Tj` and `TJ` alike. The runs
        // abut, so they merge into one word whose box spans both estimates
        // (overlapping runs would have stayed apart).
        let items = extract_hebrew_items(b"BT /F1 12 Tf 100 700 Td <4142> Tj <4344> Tj ET");
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!((items[0].x, items[0].width), (100.0, 24.0));
        let items = extract_hebrew_items(b"BT /F1 12 Tf 100 700 Td [<4142> <4344>] TJ <41> Tj ET");
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!((items[0].x, items[0].width), (100.0, 30.0));
    }

    #[test]
    fn actual_text_span_is_sized_by_the_font_that_painted_it() {
        // The span's glyphs are painted with the measured F2, then the stream
        // selects the width-less F1 before EMC: the displacement those glyphs
        // produced is a measurement and must not give way to an estimate.
        let items = extract_hebrew_items(
            b"BT /F2 12 Tf 100 700 Td /Span <</ActualText (AB) >> BDC (AB) Tj /F1 12 Tf EMC ET",
        );
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "AB");
        assert!(items[0].advance_known);
        assert!(
            (items[0].width - 14.4).abs() < 1e-3,
            "width = {}",
            items[0].width
        );
    }

    #[test]
    fn actual_text_span_painted_with_mixed_fonts_is_estimated() {
        // One glyph from the measured F2, one from the width-less F1: the
        // displacement covers only the first, so the whole span is estimated
        // from its two painted glyphs and says so.
        let items = extract_hebrew_items(
            b"BT /F2 12 Tf 100 700 Td /Span <</ActualText (Ab) >> BDC (A) Tj /F1 12 Tf <41> Tj EMC ET",
        );
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "Ab");
        assert!(!items[0].advance_known);
        assert_eq!(items[0].width, 12.0);
    }

    #[test]
    fn actual_text_span_without_glyphs_keeps_its_displacement() {
        // Nothing painted inside the span: there is no glyph count to
        // estimate from, and the replacement string is not a stand-in for
        // one — the item carries the (zero) displacement as a measurement.
        let items =
            extract_hebrew_items(b"BT /F1 12 Tf 100 700 Td /Span <</ActualText (x) >> BDC EMC ET");
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "x");
        assert!(items[0].advance_known);
        assert_eq!(items[0].width, 0.0);
    }

    #[test]
    fn width_less_estimates_include_character_and_word_spacing() {
        // `Tc` adds to every code and `Tw` to every single-byte space, as the
        // width formula does: 3 codes × (6 + 2) + one space × 5 = 29pt for
        // the first run, 6 + 2 = 8pt for the second, and the cursor moves by
        // the same amounts. Page extraction merges adjacent items, so the two
        // runs — contiguous at 129pt — come back as one item whose box is
        // exactly the sum of both estimates and whose text gains no space at
        // the seam; had the cursor stayed put, the second run would overlap
        // the first and the merge would have kept them apart.
        const LATIN_CMAP: &[u8] = br#"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Test-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
4 beginbfchar
<20> <0020>
<41> <0041>
<42> <0042>
<43> <0043>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end"#;
        let items = extract_items_with_cmap(
            b"BT /F1 12 Tf 2 Tc 5 Tw 100 700 Td <412042> Tj <43> Tj ET",
            LATIN_CMAP,
            false,
        );
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "A BC");
        assert!(!items[0].advance_known);
        assert_eq!((items[0].x, items[0].width), (100.0, 37.0));
    }

    #[test]
    fn actual_text_span_estimate_follows_each_runs_size_and_spacing() {
        // Two width-less runs inside one span at different sizes with `Tc`
        // and `Tw` set: one code at 12pt (6 + 2), then a space and a code at
        // 24pt (2 × (12 + 2) + one space × 5) — 8 + 33 = 41pt, not one size
        // for all three codes.
        let items = extract_hebrew_items(
            b"BT /F1 12 Tf 2 Tc 5 Tw 100 700 Td /Span <</ActualText (AB C) >> BDC <41> Tj /F1 24 Tf <2042> Tj EMC ET",
        );
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "AB C");
        assert!(!items[0].advance_known);
        assert!(
            (items[0].width - 41.0).abs() < 1e-3,
            "width = {}",
            items[0].width
        );
    }

    #[test]
    fn metric_less_tj_with_negative_font_size_keeps_its_signed_estimate() {
        // Two codes at `-12 Tf` without metrics: the estimate is -12pt, the
        // run reads backwards from its origin with its glyphs below the
        // baseline, and the box says so.
        let items = extract_hebrew_items(b"BT /F1 -12 Tf 100 700 Td [<4142>] TJ ET");
        assert_eq!(items.len(), 1, "{items:?}");
        assert!(!items[0].advance_known);
        assert_eq!((items[0].x, items[0].width), (88.0, 12.0));
        assert_eq!((items[0].y, items[0].height), (688.0, 12.0));
        assert_eq!(items[0].rotation, 180.0);
    }

    #[test]
    fn actual_text_on_a_width_less_font_is_estimated_from_painted_glyphs() {
        // The text matrix never moves for a font without widths, so the
        // ActualText span's zero displacement must not pass for a genuine
        // zero advance — and the estimate follows the four painted glyphs,
        // not the fourteen-character replacement.
        let items = extract_hebrew_items(
            b"BT /F1 12 Tf 100 700 Td /Span <</ActualText (Shalom Alaikum) >> BDC <41424344> Tj EMC ET",
        );
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "Shalom Alaikum");
        assert!(!items[0].advance_known);
        assert_eq!(items[0].width, 24.0);
    }

    #[test]
    fn rotated_hebrew_ops_stay_neutral() {
        // 90°-rotated text matrix: the advance has no horizontal component,
        // so the run carries no storage-order evidence and must pass through
        // unreversed. The font has no widths, so the run's extent along the
        // (vertical) baseline is the estimate: four glyphs × 6pt.
        let content = b"BT /F1 12 Tf 0 1 -1 0 100 700 Tm <41424344> Tj ET";
        let items = extract_hebrew_items(content);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, SHALOM_LOGICAL);
        assert!(!items[0].advance_known);
        assert_eq!(
            (items[0].x, items[0].y, items[0].width, items[0].height),
            (88.0, 700.0, 12.0, 24.0)
        );
    }

    #[test]
    fn tj_backward_jump_marks_logical_storage() {
        // A single TJ whose positive offset moves the pen backward past the
        // painted glyphs: logical-order storage positioning runs
        // right-to-left inside one op. No reversal.
        let content = b"BT /F1 12 Tf 160 700 Tm [<41424344> 6000 <41424344>] TJ ET";
        let items = extract_hebrew_items(content);
        assert!(!items.is_empty());
        for item in &items {
            assert!(
                item.text.contains(SHALOM_LOGICAL),
                "backward-jump TJ must not be reversed: {:?}",
                item.text
            );
        }
    }

    #[test]
    fn test_strip_pdf_comments() {
        // Basic comment stripping
        let input = b"BT\n% comment\nTj\nET\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output.as_ref(), b"BT\n \nTj\nET\n");

        // No comments = unchanged
        let input = b"BT\nTj\nET\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output, input.to_vec());

        // Don't strip inside string literals
        let input = b"(text with % not a comment)\n% real comment\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output.as_ref(), b"(text with % not a comment)\n \n");

        // Don't strip inside hex strings
        let input = b"<0033% not a comment>\n% real comment\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output.as_ref(), b"<0033% not a comment>\n \n");

        // PD4ML style: comment between Tj and ET
        let input = b"<0033> Tj\n\t% Mission Statement\n\tET\n";
        let output = strip_pdf_comments(input);
        let output_str = String::from_utf8_lossy(&output);
        assert!(
            output_str.contains("ET"),
            "ET should be preserved after comment stripping"
        );
    }

    #[test]
    fn test_strip_pdf_comments_escaped_parens() {
        // An escaped `\)` must not close the string: the `%` after it is
        // still string content, not a comment (subset fonts routinely map
        // glyphs to `%` and to escaped parens in the same TJ array).
        let input = b"[ (a\\)b) 1 (%) 1 (c) ] TJ\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output, input.to_vec());

        // Same for an escaped `\(` — must not open a phantom string that
        // shields a real comment.
        let input = b"(x\\(y) Tj % real comment\nET\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output.as_ref(), b"(x\\(y) Tj  \nET\n");

        // Escaped backslash before a real close-paren: `\\` ends the escape,
        // the `)` does close the string, and the comment is stripped.
        let input = b"(x\\\\) Tj % comment\nET\n";
        let output = strip_pdf_comments(input);
        assert_eq!(output.as_ref(), b"(x\\\\) Tj  \nET\n");
    }

    #[test]
    fn oversized_content_stream_skips_extraction() {
        let mut content =
            Vec::with_capacity((super::super::content_decode::MAX_PAGE_OPERATIONS + 1) * 2);
        for _ in 0..=super::super::content_decode::MAX_PAGE_OPERATIONS {
            content.extend_from_slice(b"q\n");
        }
        content.extend_from_slice(b"BT /F1 12 Tf 72 720 Td (Hello) Tj ET\n");
        let items = extract_simple_items(&content);
        assert!(
            items.is_empty(),
            "pages over the operator cap must not be decoded"
        );
    }

    // ── Rotated-run geometry ─────────────────────────────────────────────

    const UPRIGHT_BODY: &str = "BT /F1 12 Tf 72 700 Td (Body line one) Tj ET
BT /F1 12 Tf 72 686 Td (Body line two) Tj ET
BT /F1 12 Tf 72 672 Td (Body line three) Tj ET
";

    /// Three upright lines keep the page from being classified as rotated,
    /// so `extra_ops` is measured in plain page coordinates.
    fn upright_page_with(extra_ops: &str) -> Vec<TextItem> {
        extract_simple_items(format!("{UPRIGHT_BODY}{extra_ops}").as_bytes())
    }

    fn find_item<'a>(items: &'a [TextItem], text: &str) -> &'a TextItem {
        items
            .iter()
            .find(|item| item.text == text)
            .unwrap_or_else(|| {
                let found: Vec<&String> = items.iter().map(|i| &i.text).collect();
                panic!("no item {text:?} in {found:?}")
            })
    }

    fn assert_close(actual: f32, expected: f32, what: &str) {
        assert!(
            (actual - expected).abs() < 0.01,
            "{what} = {actual}, expected {expected}"
        );
    }

    #[test]
    fn rotated_ccw_run_gets_tall_thin_box() {
        // A 20pt arXiv-style stamp reading bottom-to-top along the left
        // margin: 16 glyphs × 0.6em = 192pt of advance running up the page,
        // glyph tops facing left. Projecting the advance onto x used to
        // leave it `width == 0`.
        let items = upright_page_with("BT /F1 20 Tf 0 1 -1 0 32 200 Tm (arXiv:2301.00001) Tj ET");
        let stamp = find_item(&items, "arXiv:2301.00001");
        assert_close(stamp.rotation, 90.0, "rotation");
        assert!(!stamp.is_horizontal());
        assert_close(stamp.x, 12.0, "x");
        assert_close(stamp.y, 200.0, "y");
        assert_close(stamp.width, 20.0, "width");
        assert_close(stamp.height, 192.0, "height");
        assert_close(stamp.font_size, 20.0, "font_size");
        assert!(stamp.advance_known);

        // Upright text keeps its historical box: baseline y, em height,
        // advance width, no rotation.
        let body = find_item(&items, "Body line one");
        assert_eq!(body.rotation, 0.0);
        assert!(body.is_horizontal());
        assert_close(body.x, 72.0, "x");
        assert_close(body.y, 700.0, "y");
        assert_close(body.width, 13.0 * 7.2, "width");
        assert_close(body.height, 12.0, "height");
    }

    #[test]
    fn rotated_cw_run_box_hangs_below_its_start() {
        // Top-to-bottom text (270°): the advance runs down the page and the
        // glyph tops face right.
        let items = upright_page_with("BT /F1 10 Tf 0 -1 1 0 580 700 Tm (HEADER) Tj ET");
        let header = find_item(&items, "HEADER");
        assert_close(header.rotation, 270.0, "rotation");
        assert!(!header.is_horizontal());
        assert_close(header.x, 580.0, "x");
        assert_close(header.width, 10.0, "width");
        assert_close(header.y, 700.0 - 36.0, "y");
        assert_close(header.height, 36.0, "height");
    }

    #[test]
    fn upside_down_run_box_covers_its_glyphs() {
        let items = upright_page_with("BT /F1 10 Tf -1 0 0 -1 300 400 Tm (FLIP) Tj ET");
        let flip = find_item(&items, "FLIP");
        assert_close(flip.rotation, 180.0, "rotation");
        assert!(flip.is_horizontal());
        // 4 × 6pt of advance running left; the glyphs hang below the baseline.
        assert_close(flip.x, 276.0, "x");
        assert_close(flip.width, 24.0, "width");
        assert_close(flip.y, 390.0, "y");
        assert_close(flip.height, 10.0, "height");
    }

    /// A page whose only font is a dvips/PK-style Type3 font: `FontMatrix
    /// [1 0 0 -1 0 0]`, glyphs measured in device pixels (a 100-unit em,
    /// 50-unit advances), shown at 0.12pt per pixel through the text matrix.
    fn type3_doc_with_content(content: &[u8]) -> (lopdf::Document, lopdf::ObjectId) {
        use lopdf::{dictionary, Object, Stream};

        let mut doc = lopdf::Document::new();
        let widths: Vec<Object> = (0..=255).map(|_| 50.into()).collect();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type3",
            "FontMatrix" => vec![1.into(), 0.into(), 0.into(), Object::Real(-1.0), 0.into(), 0.into()],
            "FontBBox" => vec![0.into(), Object::Integer(-25), 60.into(), 75.into()],
            "CharProcs" => dictionary! {},
            "Encoding" => dictionary! {
                "Type" => "Encoding",
                "Differences" => vec![
                    72.into(), Object::Name(b"H".to_vec()),
                    69.into(), Object::Name(b"E".to_vec()),
                    76.into(), Object::Name(b"L".to_vec()),
                    79.into(), Object::Name(b"O".to_vec()),
                ],
            },
            "FirstChar" => 0,
            "LastChar" => 255,
            "Widths" => Object::Array(widths),
            "Resources" => dictionary! {},
        });
        let content_id = doc.add_object(Object::Stream(Stream::new(
            dictionary! {},
            content.to_vec(),
        )));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content_id),
            "Resources" => dictionary! {
                "Font" => dictionary! { "T1" => Object::Reference(font_id) },
            },
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages_id = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        });
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages_id),
        });
        doc.trailer.set("Root", Object::Reference(catalog_id));
        (doc, page_id)
    }

    #[test]
    fn dvips_type3_text_keeps_its_box_above_the_baseline() {
        // dvips: `/T1 1 Tf` with the pixel size in a y-flipped text matrix,
        // undone by the font's mirrored FontMatrix. The 100-pixel em renders
        // at 12pt; 5 glyphs × 50 pixels × 0.12pt = 30pt of advance.
        use crate::tounicode::FontCMaps;

        let (doc, page_id) =
            type3_doc_with_content(b"BT /T1 1 Tf 0.12 0 0 -0.12 100 500 Tm (HELLO) Tj ET");
        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        let hello = find_item(&items, "HELLO");
        assert_eq!(hello.rotation, 0.0);
        assert_close(hello.x, 100.0, "x");
        assert_close(hello.y, 500.0, "y");
        assert_close(hello.width, 30.0, "width");
        assert_close(hello.height, 12.0, "height");
    }

    #[test]
    fn mirrored_text_matrix_keeps_glyphs_above_the_baseline() {
        // `[-1 0 0 1]`: the advance runs towards -x but the glyphs still
        // stand on the baseline. 3 glyphs × 7.2pt = 21.6pt, running left. A
        // reflection has no rotation, so the run reports how its glyphs
        // stand — upright — and merging, decoration, and line grouping treat
        // it as the upright run it looks like.
        let items = upright_page_with("BT /F1 12 Tf -1 0 0 1 300 500 Tm (ABC) Tj ET");
        let abc = find_item(&items, "ABC");
        assert_close(abc.rotation, 0.0, "rotation");
        assert!(abc.is_upright());
        assert_close(abc.x, 300.0 - 21.6, "x");
        assert_close(abc.y, 500.0, "y");
        assert_close(abc.width, 21.6, "width");
        assert_close(abc.height, 12.0, "height");
    }

    #[test]
    fn negative_font_size_turns_the_run_around() {
        // `-12 Tf` negates the glyph matrix: the run reads towards -x with
        // its glyphs hanging below the baseline, exactly like a 180° turn,
        // and its size is still 12pt.
        let items = upright_page_with("BT /F1 -12 Tf 1 0 0 1 100 700 Tm (HELLO) Tj ET");
        let hello = find_item(&items, "HELLO");
        assert_close(hello.rotation, 180.0, "rotation");
        assert_close(hello.font_size, 12.0, "font_size");
        assert_close(hello.x, 64.0, "x");
        assert_close(hello.width, 36.0, "width");
        assert_close(hello.y, 688.0, "y");
        assert_close(hello.height, 12.0, "height");
        assert!(hello.advance_known);
    }

    #[test]
    fn negative_font_size_vertical_runs_vote_with_their_turned_direction() {
        // `-12 Tf` on a bottom-to-top matrix reads top-to-bottom: the page
        // vote must follow the items (270° before the turn), so the frame
        // turns clockwise and the runs come out upright — not the other way.
        let content = b"BT /F1 -12 Tf 0 1 -1 0 100 100 Tm (UP) Tj ET
BT /F1 -12 Tf 0 1 -1 0 130 100 Tm [(UP)] TJ ET
BT /F1 -12 Tf 0 1 -1 0 160 100 Tm (UP) ' ET";
        let (items, page_rotation) = extract_simple_page(content);
        assert_eq!(page_rotation, PageRotation::Cw);
        assert_eq!(items.len(), 3, "{items:?}");
        for item in &items {
            assert_close(item.rotation, 0.0, "rotation");
            assert_close(item.font_size, 12.0, "font_size");
        }
    }

    #[test]
    fn actual_text_span_votes_and_sizes_with_the_size_that_painted_it() {
        // Each span paints its glyphs at `-12 Tf` (reading top-to-bottom on
        // this bottom-to-top matrix) and then selects `12 Tf` before EMC. The
        // vote, the turn, and the size follow the painting size: the page
        // turns clockwise and the replacements come out upright at 12pt.
        let content = b"BT /F1 -12 Tf 0 1 -1 0 100 100 Tm /Span <</ActualText (Up) >> BDC (UP) Tj /F1 12 Tf EMC ET
BT /F1 -12 Tf 0 1 -1 0 130 100 Tm /Span <</ActualText (Up) >> BDC (UP) Tj /F1 12 Tf EMC ET";
        let (items, page_rotation) = extract_simple_page(content);
        assert_eq!(page_rotation, PageRotation::Cw);
        assert_eq!(items.len(), 2, "{items:?}");
        for item in &items {
            assert_eq!(item.text, "Up");
            assert_close(item.rotation, 0.0, "rotation");
            assert_close(item.font_size, 12.0, "font_size");
            assert!(item.advance_known);
        }
    }

    #[test]
    fn actual_text_span_captures_its_state_at_the_first_painted_glyph() {
        // An empty `Tj` and a numeric-only `TJ` at 12pt precede the glyphs,
        // which are painted at 24pt after the cursor moved 6pt: the
        // replacement takes the painting size and position, not the state of
        // the shows that painted nothing.
        let (items, _) = extract_simple_page(
            b"BT /F1 12 Tf 100 700 Td /Span <</ActualText (AB) >> BDC () Tj [-500] TJ /F1 24 Tf (AB) Tj EMC ET",
        );
        let ab = find_item(&items, "AB");
        assert_close(ab.font_size, 24.0, "font_size");
        assert_close(ab.x, 106.0, "x");
        assert_close(ab.width, 28.8, "width");
        assert!(ab.advance_known);
    }

    #[test]
    fn rotated_tj_run_boxes_cover_the_whole_advance() {
        // A vertical TJ with a 6em positioning gap: whether or not the gap
        // splits the array into sub-runs, every box sits on the em column
        // left of the baseline and together they span the full advance
        // (2 glyphs + 60pt gap + 2 glyphs = 84pt).
        let items = upright_page_with("BT /F1 10 Tf 0 1 -1 0 40 100 Tm [(AB) -6000 (CD)] TJ ET");
        let runs: Vec<&TextItem> = items.iter().filter(|i| i.font_size == 10.0).collect();
        assert!(!runs.is_empty());
        for run in &runs {
            assert_close(run.rotation, 90.0, "rotation");
            assert_close(run.x, 30.0, "x");
            assert_close(run.width, 10.0, "width");
        }
        let bottom = runs.iter().map(|r| r.y).fold(f32::INFINITY, f32::min);
        let top = runs
            .iter()
            .map(|r| r.y + r.height)
            .fold(f32::NEG_INFINITY, f32::max);
        assert_close(bottom, 100.0, "bottom");
        assert_close(top, 184.0, "top");
    }

    #[test]
    fn actual_text_on_rotated_run_gets_tall_box() {
        let items = upright_page_with(
            "BT /F1 10 Tf 0 1 -1 0 40 100 Tm /Span <</ActualText (Stamp) >> BDC (STAMP) Tj EMC ET",
        );
        let stamp = find_item(&items, "Stamp");
        assert_close(stamp.rotation, 90.0, "rotation");
        assert_close(stamp.x, 30.0, "x");
        assert_close(stamp.width, 10.0, "width");
        assert_close(stamp.y, 100.0, "y");
        assert_close(stamp.height, 30.0, "height");
    }

    #[test]
    fn actual_text_width_follows_scaled_text_matrix() {
        // `/F1 1 Tf` with the size carried by Tm ([12 0 0 12]): the advance
        // is in tm[0]-scaled units. The old tm[4]-delta × device-scale
        // formula applied the scale twice and reported a 432pt-wide "Hello".
        let items = upright_page_with(
            "BT /F1 1 Tf 12 0 0 12 72 500 Tm /Span <</ActualText (Hello) >> BDC (Hello) Tj EMC ET",
        );
        let hello = find_item(&items, "Hello");
        assert_eq!(hello.rotation, 0.0);
        assert_close(hello.x, 72.0, "x");
        assert_close(hello.y, 500.0, "y");
        assert_close(hello.width, 36.0, "width");
        assert_close(hello.height, 12.0, "height");
    }

    #[test]
    fn rotated_page_correction_keeps_real_advance_and_rebases_rotation() {
        let content = b"BT /F1 12 Tf 0 1 -1 0 200 100 Tm (HELLO) Tj ET
BT /F1 12 Tf 0 1 -1 0 240 100 Tm (WORLD) Tj ET";
        let items = extract_simple_items(content);
        let hello = find_item(&items, "HELLO");
        // Corrected frame: x = run start (old y), y = -(baseline x), width =
        // the real 5 × 7.2pt advance instead of a character-count estimate,
        // em height, and the dominant runs now read as horizontal.
        assert_eq!(hello.rotation, 0.0);
        assert!(hello.is_horizontal());
        assert_close(hello.x, 100.0, "x");
        assert_close(hello.y, -200.0, "y");
        assert_close(hello.width, 36.0, "width");
        assert_close(hello.height, 12.0, "height");
        let world = find_item(&items, "WORLD");
        assert_close(world.y, -240.0, "y");
    }

    fn extract_simple_page(content: &[u8]) -> (Vec<TextItem>, PageRotation) {
        use crate::tounicode::FontCMaps;

        let (doc, page_id) = simple_doc_with_content(content);
        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, page_rotation, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        (items, page_rotation)
    }

    #[test]
    fn clockwise_page_is_turned_so_its_runs_read_left_to_right() {
        // Top-to-bottom runs (Tm = [0 -1 1 0]): "HELLO" then "WORLD" run down
        // the page at x = 200, the next line sits to the LEFT at x = 180.
        // Turning the frame clockwise must keep reading order and stack the
        // lines top-down — the old fixed counter-clockwise turn mirrored
        // both.
        let content = b"BT /F1 12 Tf 0 -1 1 0 200 700 Tm (HELLO) Tj ET
BT /F1 12 Tf 0 -1 1 0 200 650 Tm (WORLD) Tj ET
BT /F1 12 Tf 0 -1 1 0 180 700 Tm (SECOND) Tj ET";
        let (items, page_rotation) = extract_simple_page(content);
        assert_eq!(page_rotation, PageRotation::Cw);
        let hello = find_item(&items, "HELLO");
        let world = find_item(&items, "WORLD");
        let second = find_item(&items, "SECOND");
        for item in [hello, world, second] {
            assert_eq!(item.rotation, 0.0, "{}", item.text);
            assert!(item.is_horizontal());
            assert_close(item.height, 12.0, "height");
        }
        // Corrected frame: x = -(run end), y = baseline x, width = advance.
        assert_close(hello.x, -700.0, "x");
        assert_close(hello.y, 200.0, "y");
        assert_close(hello.width, 36.0, "width");
        assert_close(world.x, -650.0, "x");
        assert_close(world.y, 200.0, "y");
        assert!(hello.x < world.x, "reading order must be preserved");
        assert_close(second.x, -700.0, "x");
        assert_close(second.y, 180.0, "y");
        assert!(second.y < hello.y, "the next line must stack below");
    }

    #[test]
    fn diagonal_pages_are_not_turned() {
        // Curved titles, watermarks, and callouts: runs 30° or 60° off the
        // axes carry no cardinal direction to turn the page into, so they
        // abstain from the vote and keep their own angle.
        for (matrix, angle) in [
            ("0.866 0.5 -0.5 0.866", 30.0),
            ("0.5 0.866 -0.866 0.5", 60.0),
        ] {
            let content = format!(
                "BT /F1 12 Tf {matrix} 100 500 Tm (ONE) Tj ET
BT /F1 12 Tf {matrix} 100 560 Tm (TWO) Tj ET
BT /F1 12 Tf {matrix} 100 620 Tm (THREE) Tj ET"
            );
            let (items, page_rotation) = extract_simple_page(content.as_bytes());
            assert_eq!(page_rotation, PageRotation::Upright, "{angle}°");
            assert_eq!(items.len(), 3);
            for item in &items {
                assert_close(item.rotation, angle, "rotation");
            }
        }
    }

    #[test]
    fn evenly_split_vertical_runs_leave_the_page_in_its_own_frame() {
        // One run reads up, one reads down: neither direction dominates, and
        // turning either way would mirror half the page, so nothing turns.
        let content = b"BT /F1 12 Tf 0 1 -1 0 100 100 Tm (UP) Tj ET
BT /F1 12 Tf 0 -1 1 0 300 700 Tm (DOWN) Tj ET";
        let (items, page_rotation) = extract_simple_page(content);
        assert_eq!(page_rotation, PageRotation::Upright);
        assert_close(find_item(&items, "UP").rotation, 90.0, "rotation");
        assert_close(find_item(&items, "DOWN").rotation, 270.0, "rotation");
    }

    #[test]
    fn upright_stray_on_clockwise_page_reports_90() {
        let content = b"BT /F1 12 Tf 0 -1 1 0 200 700 Tm (HELLO) Tj ET
BT /F1 12 Tf 0 -1 1 0 200 650 Tm (WORLD) Tj ET
BT /F1 12 Tf 0 -1 1 0 180 700 Tm (SECOND) Tj ET
BT /F1 10 Tf 300 30 Td (7) Tj ET";
        let (items, page_rotation) = extract_simple_page(content);
        assert_eq!(page_rotation, PageRotation::Cw);
        let seven = find_item(&items, "7");
        assert_close(seven.rotation, 90.0, "rotation");
        assert!(!seven.is_horizontal());
        // Old box (300, 30, 6 × 10): x = -(old top), y = old x, swapped.
        assert_close(seven.x, -40.0, "x");
        assert_close(seven.y, 300.0, "y");
        assert_close(seven.width, 10.0, "width");
        assert_close(seven.height, 6.0, "height");
    }

    #[test]
    fn image_placeholders_keep_zero_rotation_on_rotated_pages() {
        let text = |x: f32, y: f32| TextItem {
            fidelity: None,
            baseline_shift: 0.0,
            text: "run".to_string(),
            x,
            y,
            width: 12.0,
            height: 36.0,
            rotation: 90.0,
            advance_known: true,
            font: "Helvetica".to_string(),
            font_tag: "F1".to_string(),
            legacy_symbol_rewrite: false,
            font_size: 12.0,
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
        };
        let mut image = text(50.0, 50.0);
        image.text = "[Image: Im0]".to_string();
        image.item_type = ItemType::Image;
        image.rotation = 0.0;
        image.width = 100.0;
        image.height = 40.0;
        let votes = RotationVotes {
            horizontal: 0,
            ccw: 3,
            cw: 0,
        };
        let (items, _, _, rotation) = correct_rotated_page(
            vec![
                text(188.0, 100.0),
                text(228.0, 100.0),
                text(268.0, 100.0),
                image,
            ],
            Vec::new(),
            Vec::new(),
            &votes,
        );
        assert_eq!(rotation, PageRotation::Ccw);
        let image = items.iter().find(|i| i.text.starts_with("[Image")).unwrap();
        assert_eq!(image.rotation, 0.0);
        // The box still turns with the page: x = old y, y = -(old right edge).
        assert_eq!(
            (image.x, image.y, image.width, image.height),
            (50.0, -150.0, 40.0, 100.0)
        );
        assert!(items
            .iter()
            .filter(|i| i.text == "run")
            .all(|i| i.rotation == 0.0));
    }

    #[test]
    fn lone_rotated_tj_split_at_a_gap_does_not_turn_the_page() {
        // One rotated TJ with a 6em positioning gap yields two items but is
        // a single show operator: a lone stamp, not a rotated page.
        let (items, page_rotation) =
            extract_simple_page(b"BT /F1 10 Tf 0 1 -1 0 40 100 Tm [(AB) -6000 (CD)] TJ ET");
        assert_eq!(items.len(), 2, "{items:?}");
        assert_eq!(page_rotation, PageRotation::Upright);
        assert!(items.iter().all(|i| (i.rotation - 90.0).abs() < 1e-3));
    }

    #[test]
    fn whitespace_only_runs_do_not_vote_on_page_rotation() {
        // A rotated word plus a rotated whitespace-only run: the latter
        // produces no item, so it must not be the second vote that turns
        // the page.
        let (items, page_rotation) = extract_simple_page(
            b"BT /F1 12 Tf 0 1 -1 0 200 100 Tm (HELLO) Tj ET
BT /F1 12 Tf 0 1 -1 0 240 100 Tm (   ) Tj ET",
        );
        assert_eq!(page_rotation, PageRotation::Upright);
        let hello = find_item(&items, "HELLO");
        assert_close(hello.rotation, 90.0, "rotation");
    }

    #[test]
    fn single_rotated_run_next_to_an_image_does_not_turn_the_page() {
        let run = TextItem {
            fidelity: None,
            baseline_shift: 0.0,
            text: "stamp".to_string(),
            x: 188.0,
            y: 100.0,
            width: 12.0,
            height: 36.0,
            rotation: 90.0,
            advance_known: true,
            font: "Helvetica".to_string(),
            font_tag: "F1".to_string(),
            legacy_symbol_rewrite: false,
            font_size: 12.0,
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
        };
        let mut image = run.clone();
        image.text = "[Image: Im0]".to_string();
        image.item_type = ItemType::Image;
        image.rotation = 0.0;
        let votes = RotationVotes {
            horizontal: 0,
            ccw: 1,
            cw: 0,
        };
        let (items, _, _, rotation) =
            correct_rotated_page(vec![run.clone(), image], Vec::new(), Vec::new(), &votes);
        assert_eq!(rotation, PageRotation::Upright);
        let kept = items.iter().find(|i| i.text == "stamp").unwrap();
        assert_eq!((kept.x, kept.y, kept.rotation), (run.x, run.y, 90.0));
    }

    #[test]
    fn upright_stray_on_rotated_page_becomes_vertical_in_corrected_frame() {
        // A page number set upright on a page whose text is rotated 90°:
        // after correction it reads top-to-bottom and its box turns with it
        // (old box (300, 30, 6 × 10) → x = old y, y = -(old right edge)).
        let content = b"BT /F1 12 Tf 0 1 -1 0 200 100 Tm (HELLO) Tj ET
BT /F1 12 Tf 0 1 -1 0 240 100 Tm (WORLD) Tj ET
BT /F1 12 Tf 0 1 -1 0 280 100 Tm (AGAIN) Tj ET
BT /F1 10 Tf 300 30 Td (7) Tj ET";
        let items = extract_simple_items(content);
        let seven = find_item(&items, "7");
        assert_close(seven.rotation, 270.0, "rotation");
        assert!(!seven.is_horizontal());
        assert_close(seven.x, 30.0, "x");
        assert_close(seven.y, -306.0, "y");
        assert_close(seven.width, 10.0, "width");
        assert_close(seven.height, 6.0, "height");
    }

    /// Word-per-`Tj` producers paint the separating space as its own run,
    /// squeezed with a negative `Tc` (Helvetica here: 600/1000 em space,
    /// `-6 Tc` leaves a 1.2pt gap at 12pt, under the 0.13 em word threshold,
    /// so the merged item would otherwise read "forthe").
    #[test]
    fn squeezed_space_run_gives_previous_item_its_word_space() {
        for (content, expected) in [
            (
                "BT /F1 12 Tf 72 700 Td (for) Tj -6 Tc ( ) Tj 0 Tc (the) Tj ET",
                "for the",
            ),
            (
                "BT /F1 12 Tf 72 700 Td [(for)] TJ -6 Tc [( )] TJ 0 Tc [(the)] TJ ET",
                "for the",
            ),
            (
                "BT /F1 12 Tf 72 700 Td 99 Tz (for) Tj -6 Tc ( ) Tj 0 Tc (the) Tj ET",
                "for the",
            ),
            // Several squeezed runs are one space.
            (
                "BT /F1 12 Tf 72 700 Td (for) Tj -6 Tc ( ) Tj ( ) Tj (  ) Tj 0 Tc (the) Tj ET",
                "for the",
            ),
            // Digits are word characters too.
            (
                "BT /F1 12 Tf 72 700 Td (900) Tj -6 Tc ( ) Tj 0 Tc (the) Tj ET",
                "900 the",
            ),
        ] {
            let items = extract_simple_items(content.as_bytes());
            let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
            assert_eq!(texts, [expected], "{content}");
        }
    }

    /// A space run wide enough to be seen as a gap (0.6 em here) is left to
    /// gap detection, so the items other stages see are unchanged.
    #[test]
    fn wide_whitespace_run_is_left_to_gap_detection() {
        let items = extract_simple_items(b"BT /F1 12 Tf 72 700 Td (for) Tj ( ) Tj (the) Tj ET");
        let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, ["for", "the"]);
        let line = crate::types::TextLine {
            items,
            y: 700.0,
            page: 1,
            adaptive_threshold: 0.1,
        };
        assert_eq!(line.text(), "for the");
    }

    #[test]
    fn squeezed_space_run_away_from_its_neighbours_is_dropped() {
        for content in [
            // Repositioned 0.7 em past the item's end: layout, not a word space.
            "BT /F1 12 Tf 72 700 Td (for) Tj 30 0 Td -6 Tc ( ) Tj 0 Tc (the) Tj ET",
            // The following run is repositioned away from the run.
            "BT /F1 12 Tf 72 700 Td (for) Tj -6 Tc ( ) Tj 0 Tc 30 0 Td (the) Tj ET",
            // Next line.
            "BT /F1 12 Tf 72 700 Td (for) Tj 0 -14 Td -6 Tc ( ) Tj 0 Tc (the) Tj ET",
            // Rotated run: its x extent is not its advance.
            "BT /F1 12 Tf 0 1 -1 0 72 700 Tm (for) Tj -6 Tc ( ) Tj 0 Tc (the) Tj ET",
            // No item before the run.
            "BT /F1 12 Tf 72 700 Td -6 Tc ( ) Tj 0 Tc (the) Tj ET",
        ] {
            let items = extract_simple_items(content.as_bytes());
            assert!(
                items.iter().all(|i| !i.text.contains("for ")),
                "{content}: {items:?}"
            );
        }
    }

    /// Script fusion refuses a spaced body edge, sign and punctuation
    /// junctions have their own joining rules, so those runs keep their
    /// items as they were.
    #[test]
    fn squeezed_space_run_between_non_word_neighbours_is_dropped() {
        for (content, expected) in [
            (
                "BT /F1 12 Tf 72 700 Td (R) Tj -6 Tc ( ) Tj 0 Tc /F1 8 Tf 4 Ts (2) Tj ET",
                "R",
            ),
            (
                "BT /F1 12 Tf 72 700 Td (3) Tj -6 Tc ( ) Tj 0 Tc (;200) Tj ET",
                "3;200",
            ),
            (
                "BT /F1 12 Tf 72 700 Td (-) Tj -6.9 Tc ( ) Tj 0 Tc (40%) Tj ET",
                "-40%",
            ),
        ] {
            let items = extract_simple_items(content.as_bytes());
            assert!(
                items.iter().any(|i| i.text.starts_with(expected)),
                "{content}: {items:?}"
            );
            assert!(
                items
                    .iter()
                    .all(|i| !i.text.contains(&format!("{} ", &expected[..1]))),
                "{content}: {items:?}"
            );
        }
    }

    /// InDesign exports tab leaders as a span whose ActualText is U+0009
    /// followed by one U+FFFD per dot. The replacement character is not a
    /// transcription, so the painted dots are decoded instead.
    #[test]
    fn actual_text_with_replacement_characters_is_ignored() {
        let items = extract_simple_items(
            b"BT /F1 10 Tf 72 700 Td (Jane Roe) Tj /Span <</ActualText <FEFF0009FFFDFFFDFFFD>>> BDC ( . . . ) Tj EMC (Chief) Tj ET",
        );
        let text: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(text.join("|"), "Jane Roe . . . Chief");
        assert!(
            items.iter().all(|i| !i.text.contains('\u{FFFD}')),
            "{items:?}"
        );
    }

    #[test]
    fn actual_text_without_replacement_characters_still_replaces_the_glyphs() {
        let items = extract_simple_items(
            b"BT /F1 10 Tf 72 700 Td /Span <</ActualText <FEFF00480069>>> BDC (Hx) Tj EMC ET",
        );
        assert_eq!(items[0].text, "Hi");
    }

    /// Producers that paint a word out of order — its tail, then its head
    /// from a `Tm` reset — lead the tail's `TJ` array with the pen travel
    /// that puts it back after the head. That travel moves the pen from the
    /// `Tm` origin; the sub-run's box starts at its first painted glyph.
    #[test]
    fn tj_positioning_ahead_of_the_first_glyph_moves_the_box_not_the_origin() {
        // 6pt glyphs: -5400 at 10pt carries the pen 54pt from x=100 to 154,
        // flush against "Intr" (130..154), so the merge pass rejoins the word.
        let items = extract_simple_items(
            b"BT /F1 10 Tf 1 0 0 1 130 700 Tm (Intr) Tj 1 0 0 1 100 700 Tm [-5400 (oduction)] TJ ET",
        );
        let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, ["Introduction"], "{items:?}");
        assert!((items[0].x - 130.0).abs() < 0.05, "{items:?}");
        assert!((items[0].width - 72.0).abs() < 0.05, "{items:?}");

        // Likewise for a kern between a column gap and the next glyph: "B"
        // is painted 4pt past the 60pt gap, at 170.
        let items =
            extract_simple_items(b"BT /F1 10 Tf 1 0 0 1 100 700 Tm [(A) -6000 -400 (B)] TJ ET");
        let boxes: Vec<_> = items
            .iter()
            .map(|i| (i.text.as_str(), i.x.round(), i.width.round()))
            .collect();
        assert_eq!(boxes, [("A", 100.0, 6.0), ("B", 170.0, 6.0)]);
    }

    /// The same travel ahead of a whitespace-only array puts the space run
    /// where it is painted, so a squeezed word space still reaches the item
    /// before it.
    #[test]
    fn squeezed_space_run_positioned_by_tj_travel_gives_the_word_space() {
        // "for" ends at 93.6; from x=60, -2800 at 12pt carries the pen 33.6pt
        // to it, and the 1.2pt space ends at 94.8 where "the" starts.
        let items = extract_simple_items(
            b"BT /F1 12 Tf 72 700 Td (for) Tj -6 Tc 1 0 0 1 60 700 Tm [-2800 ( )] TJ 0 Tc 1 0 0 1 94.8 700 Tm (the) Tj ET",
        );
        let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, ["for the"], "{items:?}");
    }

    /// An ActualText span whose first array leads with positioning starts
    /// where its first glyph is painted, like any other sub-run.
    #[test]
    fn actual_text_span_starts_at_its_first_painted_glyph() {
        // -5400 at 10pt carries the pen 54pt from x=100 to 154 before the
        // 48pt of glyphs the replacement text stands for.
        let items = extract_simple_items(
            b"BT /F1 10 Tf 1 0 0 1 100 700 Tm /Span <</ActualText (ODUCTION) >> BDC [-5400 (oduction)] TJ EMC ET",
        );
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].text, "ODUCTION");
        assert!((items[0].x - 154.0).abs() < 0.05, "{items:?}");
        assert!((items[0].width - 48.0).abs() < 0.05, "{items:?}");
    }

    /// Word spaces carried by character spacing: the producer raises `Tc`
    /// for the two-glyph string that straddles the boundary and takes the
    /// spacing back where the glyphs kern together — with a positive `TJ`
    /// offset, or by positioning the next run that far before the pen. The
    /// 0.3 em spacing (6pt glyphs at 10pt) then reads as the word space it
    /// is, and the merge pass joins the words.
    #[test]
    fn character_spacing_word_gaps_taken_back_read_as_word_spaces() {
        for (content, expected) in [
            // `+300` at 10pt takes the 3pt spacing after "t" back.
            (
                "BT /F1 10 Tf 72 700 Td (sen) Tj 3 Tc 18 0 Td [(dt) 300 (oM)] TJ 0 Tc 30 0 Td (ars) Tj ET",
                "send to Mars",
            ),
            // The next run's `Td` puts it 3pt before the pen.
            (
                "BT /F1 10 Tf 72 700 Td (sen) Tj 3 Tc 18 0 Td (dt) Tj 0 Tc 15 0 Td (o) Tj ET",
                "send to",
            ),
            // Trailing positioning after the array's last string leaves the
            // decision to the next run all the same.
            (
                "BT /F1 10 Tf 72 700 Td (sen) Tj 3 Tc 18 0 Td [(dt) 0 ()] TJ 0 Tc 15 0 Td (o) Tj ET",
                "send to",
            ),
            // Likewise after the next-line show operator.
            ("BT /F1 10 Tf 12 TL 72 712 Td 3 Tc (dt) ' 0 Tc 15 0 Td (o) Tj ET", "d to"),
            // An empty show in between paints nothing and decides nothing.
            (
                "BT /F1 10 Tf 72 700 Td 3 Tc (dt) Tj () Tj 0 Tc 15 0 Td (o) Tj ET",
                "d to",
            ),
            // Punctuation before the gap keeps its glyph and takes the space.
            ("BT /F1 10 Tf 72 700 Td 3 Tc (,b) Tj 0 Tc 15 0 Td (ut) Tj ET", ", but"),
            // A one-letter word between two boundaries.
            (
                "BT /F1 10 Tf 72 700 Td (i) Tj 3 Tc 6 0 Td (sad) Tj 0 Tc 24 0 Td (ay) Tj ET",
                "is a day",
            ),
        ] {
            let items = extract_simple_items(content.as_bytes());
            let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
            assert_eq!(texts, [expected], "{content}: {items:?}");
        }
        // The item keeps its box: "sen" at 72 through "ars" ending at 138.
        let items = extract_simple_items(
            b"BT /F1 10 Tf 72 700 Td (sen) Tj 3 Tc 18 0 Td [(dt) 300 (oM)] TJ 0 Tc 30 0 Td (ars) Tj ET",
        );
        assert!((items[0].x - 72.0).abs() < 0.05, "{items:?}");
        assert!((items[0].width - 66.0).abs() < 0.05, "{items:?}");
    }

    /// Wide spacing that is not taken back is tracking — a kerned pair
    /// positioned at its own pen, a small kern in the array, a heading's
    /// letters — and keeps the string whole, as does spacing under the
    /// threshold, a junction before joining punctuation, or a candidate
    /// nothing follows.
    #[test]
    fn tracked_or_narrow_character_spacing_keeps_the_string_whole() {
        for (content, expected) in [
            (
                "BT /F1 10 Tf 72 700 Td 3 Tc (dt) Tj 18 0 Td (o) Tj ET",
                "dto",
            ),
            ("BT /F1 10 Tf 72 700 Td 3 Tc [(dt) 50 (oM)] TJ ET", "dtoM"),
            // A kern two thirds of the spacing is not a take-back.
            ("BT /F1 10 Tf 72 700 Td 3 Tc [(dt) 200 (oM)] TJ ET", "dtoM"),
            // Next run at the pen: nothing taken back, whatever its spacing.
            (
                "BT /F1 10 Tf 72 700 Td (wit) Tj 3 Tc 18 0 Td (ha) Tj 0 Tc 18 0 Td (spring) Tj ET",
                "withaspring",
            ),
            (
                "BT /F1 10 Tf 72 700 Td 3 Tc (HEADING) Tj 0 Tc 60 0 Td (x) Tj ET",
                "HEADINGx",
            ),
            // 0.2 em at 10pt: under 0.4 of the font's 0.6 em space width.
            (
                "BT /F1 10 Tf 72 700 Td 2 Tc (dt) Tj 0 Tc 14 0 Td (o) Tj ET",
                "dto",
            ),
            (
                "BT /F1 10 Tf 72 700 Td 3 Tc (t,) Tj 0 Tc 15 0 Td (x) Tj ET",
                "t,x",
            ),
            ("BT /F1 10 Tf 72 700 Td 3 Tc (dt) Tj ET", "dt"),
            // A later text object's geometry is unrelated.
            (
                "BT /F1 10 Tf 72 700 Td 3 Tc (dt) Tj ET BT /F1 10 Tf 0 Tc 87 700 Td (o) Tj ET",
                "dto",
            ),
        ] {
            let items = extract_simple_items(content.as_bytes());
            let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
            assert_eq!(texts, [expected], "{content}: {items:?}");
        }
    }

    /// Tracked display text set as a glyph-per-string `TJ` array is judged
    /// over its own tracking: letter gaps, kerning included, stay inside
    /// the word and a gap wider by a word space ends the word. The test
    /// font's space is 0.6 em, so its word-gap threshold is 240 thousandths.
    #[test]
    fn tracked_tj_titles_stay_whole_words() {
        for (content, expected) in [
            (
                "BT /F1 24 Tf 72 700 Td [(V) -250 (A) -250 (L) -250 (L) -250 (E) -250 (Y)] TJ ET",
                "VALLEY",
            ),
            (
                "BT /F1 24 Tf 72 700 Td [(V) -216 (A) -333 (L) -166 (L) -250 (E) -290 (Y)] TJ ET",
                "VALLEY",
            ),
            (
                "BT /F1 24 Tf 72 700 Td [(V) -216 (A) -333 (L) -166 (L) -250 (E) -290 (Y) -560 (R) -240 (O) -260 (A) -250 (D)] TJ ET",
                "VALLEY ROAD",
            ),
            (
                "BT /F1 24 Tf 72 700 Td [(V) -125 (a) -135 (l) -120 (l) -125 (e) -130 (y)] TJ ET",
                "Valley",
            ),
            // A negative `Tf` size reads the offsets the same way.
            (
                "BT /F1 -24 Tf -1 0 0 -1 72 700 Tm [(V) -250 (A) -250 (L) -250 (L) -250 (E) -250 (Y)] TJ ET",
                "VALLEY",
            ),
        ] {
            let items = extract_simple_items(content.as_bytes());
            let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
            assert_eq!(texts.join(" "), expected, "{content}: {items:?}");
        }
    }

    /// Each word of a tracked run keeps the box its glyphs span: the
    /// letters of "VALLEY" advance 0.6 em each plus 0.25 em of tracking at
    /// 24 pt, and "ROAD" starts a 0.56 em word gap after the last letter.
    #[test]
    fn tracked_tj_words_keep_their_glyph_boxes() {
        let items = extract_simple_items(
            b"BT /F1 24 Tf 72 700 Td [(V) -250 (A) -250 (L) -250 (L) -250 (E) -250 (Y) -560 (R) -250 (O) -250 (A) -250 (D)] TJ ET",
        );
        let valley = find_item(&items, "VALLEY");
        assert_close(valley.x, 72.0, "x");
        assert_close(valley.width, 6.0 * 14.4 + 5.0 * 6.0, "width");
        let road = find_item(&items, "ROAD");
        assert_close(road.x, 72.0 + valley.width + 0.56 * 24.0, "x");
        assert_close(road.width, 4.0 * 14.4 + 3.0 * 6.0, "width");
        assert!(valley.advance_known && road.advance_known);
    }

    /// A rotated tracked run — a chart's axis title — keeps its words in
    /// one item with a space at the word gap: rotated items are not merged
    /// again, and one run per line is what the line assembly expects.
    #[test]
    fn rotated_tracked_tj_run_stays_one_item_with_its_spaces() {
        let items = upright_page_with(
            "BT /F1 10 Tf 0 1 -1 0 40 100 Tm [(V) -250 (A) -250 (L) -250 (L) -250 (E) -250 (Y) -560 (R) -250 (O) -250 (A) -250 (D)] TJ ET",
        );
        let title = find_item(&items, "VALLEY ROAD");
        assert_close(title.rotation, 90.0, "rotation");
        assert_close(title.x, 30.0, "x");
        assert_close(title.width, 10.0, "width");
        // Ten 0.6 em glyphs, nine gaps: 8 × 0.25 em of tracking and the
        // 0.56 em word gap.
        assert_close(title.height, 60.0 + 8.0 * 2.5 + 5.6, "height");
    }

    /// Offsets that are not tracking are read as before: words positioned
    /// by offsets, kerning between single glyphs with a word gap among
    /// them, and lowercase one-letter words half a space width apart or
    /// more.
    #[test]
    fn tj_offsets_that_are_not_tracking_read_as_before() {
        for (content, expected) in [
            (
                "BT /F1 12 Tf 72 700 Td [(The) -258 (quick) -300 (brown) -280 (f) -20 (ox)] TJ ET",
                "The quick brown fox",
            ),
            (
                "BT /F1 12 Tf 72 700 Td [(T) 20 (h) -5 (e) -278 (q) 10 (u) -3 (i) -8 (c) (k)] TJ ET",
                "The quick",
            ),
            (
                "BT /F1 12 Tf 72 700 Td [(a) -600 (b) -600 (c) -600 (d)] TJ ET",
                "a b c d",
            ),
            (
                "BT /F1 12 Tf 72 700 Td [(a) -300 (b) -300 (c) -300 (d)] TJ ET",
                "a b c d",
            ),
            // Math spacing between single glyphs, whatever their case.
            (
                "BT /F1 12 Tf 72 700 Td [(a) -278 (<) -278 (b)] TJ ET",
                "a < b",
            ),
            (
                "BT /F1 12 Tf 72 700 Td [(E) -278 (\\() -278 (N)] TJ ET",
                "E ( N",
            ),
        ] {
            let items = extract_simple_items(content.as_bytes());
            let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
            assert_eq!(texts, [expected], "{content}: {items:?}");
        }
    }

    /// Han text never spaces between glyphs, however wide the tracking.
    #[test]
    fn character_spacing_never_splits_han_glyphs() {
        const HAN_CMAP: &[u8] = br#"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Test-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
2 beginbfchar
<41> <4E2D>
<42> <6587>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end"#;
        let items = extract_items_with_cmap(
            b"BT /F1 10 Tf 72 700 Td 3 Tc <4142> Tj 0 Tc 10 0 Td <41> Tj ET",
            HAN_CMAP,
            false,
        );
        assert_eq!(items[0].text, "\u{4E2D}\u{6587}", "{items:?}");
        assert!(items.iter().all(|i| !i.text.contains(' ')), "{items:?}");
    }

    /// A page whose `F1` is the zero-advance-sign font of
    /// [`add_zero_advance_sign_font`].
    fn extract_items_with_zero_advance_signs(content: &[u8]) -> Vec<TextItem> {
        use crate::tounicode::FontCMaps;
        use lopdf::{dictionary, Object, Stream};

        let mut doc = lopdf::Document::new();
        let font_id = add_zero_advance_sign_font(&mut doc);
        let content_id = doc.add_object(Object::Stream(Stream::new(
            dictionary! {},
            content.to_vec(),
        )));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Contents" => Object::Reference(content_id),
            "Resources" => dictionary! {
                "Font" => dictionary! { "F1" => Object::Reference(font_id) },
            },
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages_id = doc.add_object(dictionary! {
            "Type" => "Pages",
            "Count" => Object::Integer(1),
            "Kids" => vec![Object::Reference(page_id)],
        });
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => Object::Reference(pages_id),
        });
        doc.trailer.set("Root", Object::Reference(catalog_id));

        let font_cmaps = FontCMaps::from_doc(&doc);
        let ((items, _, _, _), _, _, _, _) = extract_page_text_items(
            &doc,
            page_id,
            1,
            &font_cmaps,
            false,
            &mut FontProductCache::new(),
            &mut FormWalkBudget::new(),
        )
        .unwrap();
        items
    }

    #[test]
    fn tj_returns_from_signs_placed_behind_the_pen_open_no_word_gap() {
        // Each zero-advance sign is placed 0.223 em back over the glyph
        // before it and the pen returned 0.221 em before the next glyph:
        // wider than a word gap as an offset, the return ends short of
        // where the pen had been, and the glyphs touch on the page.
        let items = extract_items_with_zero_advance_signs(
            b"BT /F1 14 Tf 20 700 Td [<0001> 223 <0002> -221 <0003> <0004> 246 <0005> -221 <0006>] TJ ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, [SIGNED_WORD]);
        // The box ends where the pen does: the last sign has no advance.
        assert!(
            (items[0].x - 20.0).abs() < 0.01 && (items[0].width - 29.4).abs() < 0.01,
            "{:?}",
            items[0]
        );
    }

    #[test]
    fn tj_returns_from_signs_under_character_spacing_open_no_word_gap() {
        // Under `0.5 Tc` a sign moves the pen by the spacing as a letter
        // would, and each return ends a hair past the mark: a sign by its
        // glyph all the same, and the travel past the mark is no word gap.
        let items = extract_items_with_zero_advance_signs(
            b"BT /F1 14 Tf 0.5 Tc 20 700 Td [<0001> 223 <0002> -221 <0003> <0004> 246 <0005> -221 <0006>] TJ ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, [SIGNED_WORD]);
    }

    #[test]
    fn tj_hidden_text_behind_the_pen_leaves_the_return_a_word_gap() {
        // Twenty zero-advance glyphs shown 0.3 em behind the pen are hidden
        // text, not a sign: the return after them reads as written, a
        // word gap, where the same return after one sign is none.
        let hidden = "0002".repeat(20);
        let items = extract_items_with_zero_advance_signs(
            format!("BT /F1 14 Tf 20 700 Td [<0003> 300 <{hidden}> -300 <0004>] TJ ET").as_bytes(),
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        let expected = format!("\u{179C}{} \u{178F}\u{17D2}", "\u{1789}".repeat(20));
        assert_eq!(texts, [expected.as_str()]);
        let items = extract_items_with_zero_advance_signs(
            b"BT /F1 14 Tf 20 700 Td [<0003> 300 <0002> -300 <0004>] TJ ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["\u{179C}\u{1789}\u{178F}\u{17D2}"]);
    }

    #[test]
    fn tj_travel_beyond_the_pens_mark_is_still_a_word_gap() {
        // A forward offset from the pen's farthest point is a word gap as
        // ever, and so is the part of a return that carries past that
        // point: 0.223 em back, 0.621 em on. Wide enough, that part ends
        // the sub-run as a column gap would.
        let items = extract_items_with_zero_advance_signs(
            b"BT /F1 14 Tf 20 700 Td [<0002> -400 <0003>] TJ ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["\u{1789} \u{179C}"]);
        let items = extract_items_with_zero_advance_signs(
            b"BT /F1 14 Tf 20 700 Td [<0001> 223 <0002> -621 <0003>] TJ ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["\u{1789}\u{17D2}\u{1789} \u{179C}"]);
        let items = extract_items_with_zero_advance_signs(
            b"BT /F1 14 Tf 20 700 Td [<0001> 223 <0002> -1021 <0003>] TJ ET",
        );
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, ["\u{1789}\u{17D2}\u{1789}", "\u{179C}"]);
        assert!((items[1].x - 44.584).abs() < 0.01, "{:?}", items[1]);
    }

    #[test]
    fn signs_shown_from_their_own_tm_open_no_word_gap() {
        // The same word one `Tm` and `Tj` per glyph, each sign 0.22 em
        // behind the pen: the glyph after a sign is measured from where
        // the glyph under the sign left the pen, not from the sign.
        let content: String = [20.0, 30.28, 33.41, 38.23, 46.33, 49.78]
            .iter()
            .enumerate()
            .map(|(index, x)| {
                format!(
                    "BT /F1 14 Tf 1 0 0 1 {x} 700 Tm <{:04X}> Tj ET\n",
                    index + 1
                )
            })
            .collect();
        let items = extract_items_with_zero_advance_signs(content.as_bytes());
        let texts: Vec<&str> = items.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(texts, [SIGNED_WORD]);
    }
}
