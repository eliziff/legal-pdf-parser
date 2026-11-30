//! What the parser's scorer reads of each line before it reads any state: the line set against its
//! page and its document (place, gaps, type, look and how common the look is, ink, its column), the
//! shape of its text, and what the readers found on it (its marker's readings, a note label, reference
//! marks, the words the lexicon knows, a table cell). Each value is measured on the pages or read by an
//! evidence reader, but for what t0 decided: its furniture, its note band and the T0 row (`measure`).

use crate::model::machine::lines::marker_family;
use crate::model::machine::lines::ROLES;
use crate::model::machine::lines::T0;
use crate::model::machine::lines::LOOK_BITS;
use crate::model::machine::lines::LINE_FEATURES;
use crate::model::machine::lines::WORD_BITS;
use crate::model::machine::lines::WIDTH;
use crate::model::machine::lines::LineTable;
use crate::model::machine::lines::Measures;
use crate::model::decide::{Decision, Notes};
use crate::rules::evidence::marker_readings;
use crate::model::fences::Fences;
use crate::model::Geometry;
use crate::model::{
    Evidence, Held, MarkerReading, Role, Slot, Slots, LOOK_BOLD, LOOK_CAPS, LOOK_ITALIC,
    REFERENCE_DETACHED, REFERENCE_GLUED, REFERENCE_RAISED, REFERENCE_SUPERSCRIPT, WORD_DIVISION,
};
use legal_pdf_core::model::{Line, Page};
use legal_pdf_core::{flag_share, text_shape, BOLD, ITALIC, MONOSPACED, SUPERSCRIPT};
use legal_structure_lines::digits::{misread_digits, DigitReading};
use std::collections::{HashMap, HashSet};

/// The marker's first feature (`marker`): a line opens on a marker where it is set.
const MARKER: usize = 72;

/// How common each look is across the document: a heading's look is rare and set apart, the body's (`Fences::body`,
/// t0's) the commonest. A look is a style (face and half-point size) and its bold, italic and capitals.
struct Looks {
    style_chars: HashMap<(u16, u16), usize>,
    look_chars: HashMap<(u16, u16, u8), usize>,
    look_lines: HashMap<(u16, u16, u8), usize>,
    look_pages: HashMap<(u16, u16, u8), HashSet<usize>>,
    size_rank: HashMap<u16, f64>,
    body: Option<(u16, u16)>,
    chars: usize,
    lines: usize,
    pages: usize,
    median_length: f64,
}

const LOOK_STYLE: u8 = LOOK_BOLD | LOOK_ITALIC | LOOK_CAPS;

impl Looks {
    fn tally(pages: &[Page], slots: &Slots, evidence: &Evidence, body: Option<(u16, u16)>) -> Self {
        let mut looks = Looks {
            style_chars: HashMap::new(),
            look_chars: HashMap::new(),
            look_lines: HashMap::new(),
            look_pages: HashMap::new(),
            size_rank: HashMap::new(),
            body,
            chars: 0,
            lines: 0,
            pages: pages.len().max(1),
            median_length: 1.0,
        };
        let mut lengths = Vec::new();
        for at in 0..slots.len() {
            if evidence.face[at] == u16::MAX {
                continue;
            }
            let slot = Slot(at as u32);
            let count = slots.line(pages, slot).text.trim().chars().count();
            let style = (evidence.face[at], evidence.half_points[at]);
            let look = (style.0, style.1, evidence.look[at] & LOOK_STYLE);
            lengths.push(count as f64);
            looks.chars += count;
            looks.lines += 1;
            *looks.style_chars.entry(style).or_default() += count;
            *looks.look_chars.entry(look).or_default() += count;
            *looks.look_lines.entry(look).or_default() += 1;
            looks
                .look_pages
                .entry(look)
                .or_default()
                .insert(slots.page(slot));
        }
        looks.median_length = legal_pdf_core::upper_median(lengths).max(1.0);
        let mut sizes: Vec<u16> = looks.style_chars.keys().map(|style| style.1).collect();
        sizes.sort_unstable();
        sizes.dedup();
        let span = (sizes.len().max(2) - 1) as f64;
        looks.size_rank = sizes
            .iter()
            .rev()
            .enumerate()
            .map(|(rank, &size)| (size, rank as f64 / span))
            .collect();
        looks
    }

    fn features(&self, evidence: &Evidence, at: usize) -> [f64; 8] {
        if evidence.face[at] == u16::MAX {
            return [0.0; 8];
        }
        let style = (evidence.face[at], evidence.half_points[at]);
        let look = (style.0, style.1, evidence.look[at] & LOOK_STYLE);
        let chars = self.chars.max(1) as f64;
        let lines = self.look_lines[&look] as f64;
        let body_size = self.body.map_or(0, |(_, size)| size);
        [
            self.style_chars[&style] as f64 / chars,
            self.look_chars[&look] as f64 / chars,
            (1.0 + lines).ln() / (1.0 + self.lines as f64).ln().max(1.0),
            self.look_pages[&look].len() as f64 / self.pages as f64,
            (self.look_chars[&look] as f64 / lines / self.median_length).min(3.0),
            self.size_rank[&style.1],
            if body_size > 0 {
                (f64::from(style.1) / f64::from(body_size)).min(4.0)
            } else {
                0.0
            },
            f64::from(u8::from(self.body == Some(style))),
        ]
    }
}



/// A line's opening as the numbering grammar would read the markers the print runs together or
/// dresses: a revision mark before the marker ("*18.02", "†L #15"), an ordinal ("1st."), a section
/// glued to its subsection ("16(2)": the section, then the subsection), and a second marker after a
/// first ("5 (1)", "2.01 (a)").
fn marker_variants(text: &str) -> Vec<String> {
    static GLUED: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static ORDINAL: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let glued = GLUED.get_or_init(|| {
        regex::Regex::new(r"^(\d{1,4}(?:\.\d{1,3})*)(\([0-9A-Za-z]{1,4}\).*)$").unwrap()
    });
    let ordinal =
        ORDINAL.get_or_init(|| regex::Regex::new(r"^(\d{1,3})(?:st|nd|rd|th)\.?$").unwrap());
    let trimmed = text.trim_start();
    let mut out = Vec::new();
    let unmarked = trimmed.trim_start_matches(['*', '†', '‡']).trim_start();
    if unmarked.len() < trimmed.len() && !unmarked.is_empty() {
        out.push(unmarked.to_owned());
    }
    let mut tokens = unmarked.split_whitespace();
    let Some(first) = tokens.next() else {
        return out;
    };
    let rest: String = unmarked[first.len()..].to_owned();
    if let Some(found) = ordinal.captures(first) {
        out.push(format!("{}.{rest}", &found[1]));
    }
    if let Some(found) = glued.captures(first) {
        out.push(format!("{}.{rest}", &found[1]));
        out.push(format!("{}{rest}", &found[2]));
    }
    if let Some(second) = tokens.next().filter(|token| {
        token.starts_with('(') && token.ends_with(')') && token.chars().count() <= 6
    }) {
        if !marker_readings(first, false).is_empty() {
            out.push(unmarked[unmarked.find(second).unwrap_or(0)..].to_owned());
        }
    }
    out
}




/// Compute 0-based `XY-Cut++` reading-order rank for each line on a page by recursively
/// splitting along wide vertical gaps (`> 1.5 * median_h`) and horizontal column gutters
/// (`> 0.04 * page.width`), ordering groups top-to-bottom / left-to-right.
fn xy_cut_ranks(page: &Page) -> Vec<usize> {
    let n = page.lines.len();
    if n == 0 {
        return Vec::new();
    }
    let median_h = legal_pdf_core::upper_median(
        page.lines
            .iter()
            .map(|l| (l.bbox[3] - l.bbox[1]).max(1.0))
            .collect(),
    )
    .max(6.0);
    let min_y_gap = 1.5 * median_h;
    let min_x_gap = (0.04 * page.width.max(1.0)).max(6.0);

    fn split_axis(indices: &[usize], lines: &[Line], y_axis: bool, min_gap: f64) -> Option<Vec<Vec<usize>>> {
        if indices.len() <= 1 {
            return None;
        }
        let mut sorted = indices.to_vec();
        let (lo_i, hi_i) = if y_axis { (1, 3) } else { (0, 2) };
        sorted.sort_by(|&a, &b| {
            lines[a].bbox[lo_i]
                .total_cmp(&lines[b].bbox[lo_i])
                .then_with(|| lines[a].bbox[hi_i].total_cmp(&lines[b].bbox[hi_i]))
        });
        let mut groups = Vec::new();
        let mut cur = vec![sorted[0]];
        let mut max_end = lines[sorted[0]].bbox[hi_i];
        for &idx in &sorted[1..] {
            let start = lines[idx].bbox[lo_i];
            let end = lines[idx].bbox[hi_i];
            if start - max_end > min_gap {
                groups.push(cur);
                cur = vec![idx];
                max_end = end;
            } else {
                cur.push(idx);
                if end > max_end {
                    max_end = end;
                }
            }
        }
        groups.push(cur);
        (groups.len() > 1).then_some(groups)
    }

    fn walk(indices: &mut Vec<usize>, lines: &[Line], min_y_gap: f64, min_x_gap: f64, out: &mut Vec<usize>) {
        if let Some(bands) = split_axis(indices, lines, true, min_y_gap) {
            for mut band in bands {
                walk(&mut band, lines, min_y_gap, min_x_gap, out);
            }
            return;
        }
        if let Some(cols) = split_axis(indices, lines, false, min_x_gap) {
            for mut col in cols {
                walk(&mut col, lines, min_y_gap, min_x_gap, out);
            }
            return;
        }
        indices.sort_by(|&a, &b| {
            let ay = ((lines[a].bbox[1] * 0.25).round()) as i64;
            let by = ((lines[b].bbox[1] * 0.25).round()) as i64;
            ay.cmp(&by)
                .then_with(|| lines[a].bbox[0].total_cmp(&lines[b].bbox[0]))
                .then_with(|| lines[a].bbox[1].total_cmp(&lines[b].bbox[1]))
        });
        out.extend_from_slice(indices);
    }

    let mut all: Vec<usize> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    walk(&mut all, &page.lines, min_y_gap, min_x_gap, &mut order);
    let mut ranks = vec![0usize; n];
    for (rank, &idx) in order.iter().enumerate() {
        ranks[idx] = rank;
    }
    ranks
}

/// Extract per-page painted horizontal/vertical vector rules and non-full-page rectangles (`re`)
/// once per page for fast line feature extraction.
struct PageVectors {
    h_rules: Vec<[f64; 4]>,
    v_rules: Vec<[f64; 4]>,
    rects: Vec<[f64; 4]>,
}

impl PageVectors {
    fn from_page(page: &Page) -> Self {
        let mut h_rules = Vec::new();
        let mut v_rules = Vec::new();
        let mut rects = Vec::new();
        let full_area = 0.8 * page.width.max(1.0) * page.height.max(1.0);
        for region in &page.regions {
            let [x0, y0, x1, y1] = region.bbox;
            let (ax0, ay0, ax1, ay1) = (x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1));
            let rw = (ax1 - ax0).max(0.0);
            let rh = (ay1 - ay0).max(0.0);
            if region.kind == "rule" {
                if rh <= rw * 0.25 {
                    h_rules.push([ax0, ay0, ax1, ay1]);
                } else if rw <= rh * 0.25 {
                    v_rules.push([ax0, ay0, ax1, ay1]);
                }
            } else if region.kind == "rect" && rw * rh < full_area {
                rects.push([ax0, ay0, ax1, ay1]);
            }
        }
        Self { h_rules, v_rules, rects }
    }

    fn line_features(&self, bbox: [f64; 4]) -> [f64; 6] {
        let [x0, y0, x1, y1] = bbox;
        let lw = (x1 - x0).max(1.0);
        let lh = (y1 - y0).max(1.0);
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);

        let rule_above = self.h_rules.iter().any(|r| {
            let gap = y0 - r[3];
            let x_ov = (x1.min(r[2]) - x0.max(r[0])).max(0.0);
            gap >= -0.25 * lh && gap <= 1.5 * lh && x_ov > 0.3 * lw
        });
        let rule_below = self.h_rules.iter().any(|r| {
            let gap = r[1] - y1;
            let x_ov = (x1.min(r[2]) - x0.max(r[0])).max(0.0);
            gap >= -0.25 * lh && gap <= 1.5 * lh && x_ov > 0.3 * lw
        });
        let rule_left = self.v_rules.iter().any(|r| {
            let gap = x0 - r[2];
            let y_ov = (y1.min(r[3]) - y0.max(r[1])).max(0.0);
            gap >= -0.5 * lh && gap <= 2.0 * lh && y_ov > 0.3 * lh
        });
        let rule_right = self.v_rules.iter().any(|r| {
            let gap = r[0] - x1;
            let y_ov = (y1.min(r[3]) - y0.max(r[1])).max(0.0);
            gap >= -0.5 * lh && gap <= 2.0 * lh && y_ov > 0.3 * lh
        });
        let in_rect = self
            .rects
            .iter()
            .any(|r| cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3]);
        let (ylo, yhi) = (y0 - lh, y1 + lh);
        let grid_cnt = self
            .h_rules
            .iter()
            .chain(&self.v_rules)
            .chain(&self.rects)
            .filter(|r| r[1] <= yhi && r[3] >= ylo)
            .count();
        let f = |b: bool| if b { 1.0 } else { 0.0 };
        [
            f(rule_above),
            f(rule_below),
            f(rule_left),
            f(rule_right),
            f(in_rect),
            (grid_cnt as f64 / 10.0).min(2.0),
        ]
    }
}

/// Each line's features and t0 row, measured over the table both tiers read (`plain`), for the DOC reader.
pub fn measure(table: &LineTable, pages: &[Page],
    slots: &Slots,
    evidence: &Evidence,
    fences: &Fences,
    geometry: &Geometry,
    notes: &Notes,
    decision: &Decision,
) -> Measures {
    let (order, readings, margin_rows, margins) = (
        &fences.order,
        &table.readings,
        &table.margin_rows,
        &table.margins,
    );
    let n = order.len();
    let measures: Vec<(
        &legal_pdf_core::PageMeasure,
        &legal_pdf_core::Columns,
        HashMap<usize, usize>,
        f64,
        f64,
        Vec<usize>,
        PageVectors,
    )> = pages
        .iter()
        .enumerate()
        .map(|(p, page)| {
            let (measure, columns) = geometry.page(pages, p);
            let rank = measure
                .order
                .iter()
                .enumerate()
                .map(|(k, &line)| (line, k))
                .collect();
            let ink = legal_pdf_core::upper_median(
                page.lines
                    .iter()
                    .map(|l| l.ink)
                    .filter(|ink| *ink > 0.0)
                    .collect(),
            );
            let weight = legal_pdf_core::upper_median(
                page.lines
                    .iter()
                    .map(|l| l.weight)
                    .filter(|w| *w > 0.0)
                    .collect(),
            );
            (
                measure,
                columns,
                rank,
                ink,
                weight,
                xy_cut_ranks(page),
                PageVectors::from_page(page),
            )
        })
        .collect();
    let off_grid: Vec<usize> = pages
        .iter()
        .map(|page| {
            legal_pdf_core::off_grid_sizes(
                page.lines.iter().filter(|line| !line.exclude_from_body),
            )
        })
        .collect();
    let looks = Looks::tally(pages, slots, evidence, fences.body);
    let page_count = pages.len().max(1) as f64;
    let mut own = vec![0f32; n * WIDTH];
    for (k, &slot) in order.iter().enumerate() {
        let at = slot.index();
        let p = slots.page(slot);
        let page = &pages[p];
        let line = slots.line(pages, slot);
        let n_on_page = page.lines.len();
        let index = (at - slots.on(p).start as usize).min(n_on_page.saturating_sub(1));
        let (measure, columns, rank_of, ink, weight, xy_ranks, vectors) = &measures[p];
        let rank = rank_of.get(&index).copied().unwrap_or(0);
        let neighbour = |offset: isize| {
            (rank as isize + offset)
                .try_into()
                .ok()
                .and_then(|r: usize| measure.order.get(r))
                .map(|&m| &page.lines[m])
        };
        let (w, h) = (page.width.max(1.0), page.height.max(1.0));
        let [x0, y0, x1, y1] = line.bbox;
        let body = (measure.right - measure.left).max(1.0);
        let above = neighbour(-1).map_or(3.0, |prev| {
            ((y0 - prev.bbox[3]) / measure.height).clamp(-3.0, 3.0)
        });
        let below = neighbour(1).map_or(3.0, |next| {
            ((next.bbox[1] - y1) / measure.height).clamp(-3.0, 3.0)
        });
        let style = legal_pdf_core::dominant_face(line);
        let previous_style = neighbour(-1).and_then(legal_pdf_core::dominant_face);
        let size = style.map_or(0.0, |s| s.1);
        let underlined = if line.words.is_empty() {
            0.0
        } else {
            line.words.iter().filter(|w| w.underlined).count() as f64 / line.words.len() as f64
        };
        let share = |flag| flag_share(line, flag).unwrap_or(0.0);
        let mut values: Vec<f64> = vec![
            x0 / w,
            y0 / h,
            x1 / w,
            y1 / h,
            ((y1 - y0) / measure.height).min(5.0),
            above,
            below,
            ((x0 - measure.left) / w).clamp(-1.0, 1.0),
            ((measure.right - x1) / w).clamp(-1.0, 1.0),
            ((x1 - x0) / body).min(2.0),
            (((x0 + x1) / 2.0 - w / 2.0) / w).clamp(-1.0, 1.0),
            if measure.size > 0.0 {
                (size / measure.size).min(4.0)
            } else {
                0.0
            },
            share(BOLD),
            share(ITALIC),
            share(SUPERSCRIPT),
            share(MONOSPACED),
            match (style, previous_style) {
                (Some(a), Some(b)) if b.1 > 0.0 => (a.1 / b.1).min(4.0),
                _ => 1.0,
            },
            match (style, previous_style) {
                (Some(a), Some(b)) => f64::from(u8::from(a.0 != b.0)),
                _ => 0.0,
            },
            underlined,
        ];
        values.extend(text_shape(&line.text));
        values.extend([
            f64::from(u8::from(line.source != "native")),
            line.ocr.as_ref().map_or(1.0, |o| o.confidence),
            page.text_quality,
            p as f64 / page_count,
            rank as f64 / n_on_page.max(1) as f64,
            f64::from(u8::from(rank == 0)),
            f64::from(u8::from(rank + 1 == n_on_page)),
            (off_grid[p] as f64 / 10.0).min(2.0),
            f64::from(u8::from(off_grid[p] >= 5)),
        ]);
        values.extend(looks.features(evidence, at));
        values.extend([
            if *ink > 0.0 && line.ink > 0.0 {
                (line.ink / ink).min(3.0)
            } else {
                0.0
            },
            f64::from(u8::from(line.ink > 0.0)),
            if *weight > 0.0 && line.weight > 0.0 {
                (line.weight / weight).min(3.0)
            } else {
                0.0
            },
        ]);
        let (col_width, col_centre) = columns.place(line, index);
        values.extend([col_width, col_centre]);
        let label = evidence.label[at];
        let flag = |b: bool| f64::from(u8::from(b));
        values.extend([
            flag(label.is_some()),
            flag(label.is_some_and(|l| l.raised)),
            label.map_or(0.0, |l| f64::from(l.value.min(999)) / 100.0),
            label.map_or(0.0, |l| {
                f64::from(l.size) / slots.line(pages, Slot(at as u32)).size.max(1.0)
            }),
            flag(label.is_some_and(|l| l.suppress != 0)),
            flag(evidence.references[at] & REFERENCE_SUPERSCRIPT != 0),
            flag(evidence.references[at] & REFERENCE_DETACHED != 0),
            flag(evidence.references[at] & REFERENCE_RAISED != 0),
            flag(evidence.references[at] & REFERENCE_GLUED != 0),
            flag(evidence.title_shaped[at]),
            flag(evidence.beside[at].is_some()),
            flag(evidence.line_number[at]),
            // t0's furniture (a running head or foot, a folio) and its note band.
            flag(matches!(
                decision.moves[k].role,
                Role::Furniture | Role::PageLabel
            )),
            flag(fences.cell[at] > 0),
            flag(fences.band[at]),
            flag(fences.at(at).translation),
        ]);
        let found = &readings[k];
        let mut marker = [0.0f64; 20];
        if let Some(first) = found.first() {
            let (word, count, wrap) = marker_family(first);
            marker[0] = 1.0;
            marker[1] = flag(word);
            marker[2] = (1.0 + f64::from(first.value)).ln();
            marker[3] = first.prefix.len() as f64;
            marker[4] = flag(found.len() > 1);
            marker[5] = flag(evidence.marker[at].is_some_and(|m| m.only));
            count.into_iter().for_each(|c| marker[6 + c] = 1.0);
            wrap.into_iter().for_each(|c| marker[15 + c] = 1.0);
        }
        values.extend(marker);
        values.extend(vectors.line_features(line.bbox));
        let xy_rank = xy_ranks.get(index).copied().unwrap_or(0);
        let xy_jump = if k > 0 && slots.page(order[k - 1]) == p {
            let prev_at = order[k - 1].index();
            let prev_idx = (prev_at - slots.on(p).start as usize).min(n_on_page.saturating_sub(1));
            let prev_xy = xy_ranks.get(prev_idx).copied().unwrap_or(0);
            flag(xy_rank.abs_diff(prev_xy) > 1)
        } else {
            0.0
        };
        values.extend([xy_rank as f64 / n_on_page.max(1) as f64, xy_jump]);
        debug_assert_eq!(values.len(), LINE_FEATURES.len());
        let row = &mut own[k * WIDTH..(k + 1) * WIDTH];
        for (cell, value) in row.iter_mut().zip(&values) {
            *cell = legal_pdf_core::rounded(*value * 1e4) as f32 / 1e4;
        }
        for bit in 0..WORD_BITS {
            row[LINE_FEATURES.len() + bit] = ((evidence.words[at] >> bit) & 1) as f32;
        }
        for bit in 0..LOOK_BITS {
            row[LINE_FEATURES.len() + WORD_BITS + bit] =
                ((evidence.look[at] >> bit) & 1) as f32;
        }
    }
    // The document's shape.
    let opens_on_marker =
        (0..n).filter(|&k| own[k * WIDTH + MARKER] > 0.0).count() as f32 / n.max(1) as f32;
    let labelled = (0..n)
        .filter(|&k| evidence.label[order[k].index()].is_some())
        .count() as f32
        / n.max(1) as f32;
    let shape = [
        opens_on_marker,
        labelled,
        f32::from(u8::from(evidence.instrument)),
        (1.0 + n as f32).ln(),
    ];
    // What t0 decided of each line, for the DOC reader that works from it: the role the machine settled on, the note
    // band, whether the judgment reader opens or holds a paragraph on it and whether that paragraph goes on from the
    // line before in its language, whether it is a margin's number or a line one numbers, whether it goes on with the
    // line before it, whether the notes read it a note, whether a quotation holds it, whether a constituent document
    // starts on it, whether it opens a unit or joins the line above, and its heading's level.
    let starts: HashSet<&str> = fences
        .starts
        .iter()
        .map(|start| start.line_id.as_str())
        .collect();
    let mut t0 = vec![0u8; n * T0];
    let mut last_held: [&[Held]; 2] = [&[], &[]];
    for (k, &slot) in order.iter().enumerate() {
        let at = slot.index();
        let row = &mut t0[k * T0..(k + 1) * T0];
        row[(decision.moves[k].role as usize).min(ROLES - 1)] = 1;
        let held = &fences.paragraphs.held[at];
        let goes_on = held.iter().any(|mine| {
            last_held[usize::from(mine.translation)]
                .iter()
                .any(|other| other.number == mine.number)
        });
        let flags = [
            fences.band[at],
            fences.paragraphs.count[at].is_some(),
            !held.is_empty(),
            goes_on,
            margin_rows.contains_key(&k),
            margins.get(&k).is_some_and(|&margin| margin != k),
            fences.continues[at].is_some(),
            notes.note[at].is_some(),
            fences.at(at).quotation != 0,
            starts.contains(slots.line(pages, slot).id.as_str()),
            decision.moves[k].unit.is_some(),
            decision.moves[k].joined,
        ];
        for (cell, flag) in row[ROLES..].iter_mut().zip(flags) {
            *cell = u8::from(flag);
        }
        row[T0 - 1] = decision.moves[k].level;
        for mine in held {
            last_held[usize::from(mine.translation)] = held;
        }
    }
    Measures { own, shape, t0 }
}

/// The table both tiers read, nothing measured: each line's readings, its reference marks (with the note marks recognition misread, `unmarked_notes`), its look and its
/// margin number. `before`: the text of each line whose marker the recognition repair rewrote, as recognized; its
/// markers' readings stand beside the repaired text's, the parser's to choose between.
/// The table both tiers read, nothing measured: each line's readings, its reference marks (with the note marks recognition misread, `unmarked_notes`), its look and its
/// margin number. `before`: the text of each line whose marker the recognition repair rewrote, as recognized; its
/// markers' readings stand beside the repaired text's, the parser's to choose between.
pub fn plain(
    pages: &[Page],
    slots: &Slots,
    evidence: &Evidence,
    fences: &Fences,
    before: &[(Slot, String)],
) -> LineTable {
    let order = &fences.order;
    let recognized: HashMap<Slot, &str> = before
        .iter()
        .map(|(slot, text)| (*slot, text.as_str()))
        .collect();
    let readings: Vec<Vec<MarkerReading>> = order
        .iter()
        .map(|&slot| {
            let word = evidence.words[slot.index()] & WORD_DIVISION != 0;
            line_readings(
                slots.line(pages, slot),
                &evidence.readings[slot.index()],
                word,
                recognized.get(&slot).copied(),
            )
        })
        .collect();
    let mut references: Vec<Vec<(u32, u32, u32)>> = order
        .iter()
        .map(|&slot| evidence.marks[slot.index()].clone())
        .collect();
    unmarked_notes(order, slots, pages, evidence, &mut references);
    let looks = order
        .iter()
        .map(|slot| look_id(evidence, slot.index()))
        .collect();
    let (margin_rows, margins) = margin_lines(order, &readings, fences);
    LineTable {
        readings,
        references,
        looks,
        margin_rows,
        margins,
    }
}


/// A line's look as one number: its face, half-point size, bold, italic and capitals.
fn look_id(evidence: &Evidence, at: usize) -> u32 {
    u32::from(evidence.face[at]) << 20
        | u32::from(evidence.half_points[at].min(0xffff)) << 4
        | u32::from(evidence.look[at] & LOOK_STYLE)
}

/// The marks a page's notes call for that no line of its body sets, found as recognition likely misread them: a note's
/// number in figures read as letters ("3o" for 30, "Ioo" for 100, "l2" for 12) or standing loose after a word ("64"),
/// and a note symbol read as another sign (a dagger as "t" or "+", a double dagger as "f", an asterisk as "^", "!", "?"
/// or an unreadable sign), glued to a word's end, or alone on its line. The body is the page's lines read before its
/// first note; each wanted note takes the first such place in it that is no mark yet.
fn unmarked_notes(
    order: &[Slot],
    slots: &Slots,
    pages: &[Page],
    evidence: &Evidence,
    references: &mut [Vec<(u32, u32, u32)>],
) {
    static NUMBER: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static SYMBOL: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let number = NUMBER.get_or_init(|| regex::Regex::new(r"(?:^|[\p{L}.,;:)\]\u{201d}\u{2019}\u{bb}'\s])([0-9oOIl|]{1,3})(?:[\s.,;:)\u{2014}-]|$)").unwrap());
    let symbol = SYMBOL.get_or_init(|| {
        regex::Regex::new(
            r"[\p{L}\p{N}.,;:)\]\u{201d}\u{2019}]([tf+^!?*\u{fffd}\u{2020}\u{2021}])(?:[\s.,;:]|$)",
        )
        .unwrap()
    });
    // The figures a run of confusable signs stands for (the engine's `misread_digits`); a run with no figure stands for a
    // number only when longer than one sign ("Ioo"; a lone "I" is the pronoun).
    let figures = |run: &str| -> Option<u32> {
        let text: Option<String> = run
            .chars()
            .map(|c| misread_digits(c, DigitReading::default()).first().copied())
            .collect();
        if !run.chars().any(|c| c.is_ascii_digit()) && run.chars().count() < 2 {
            return None;
        }
        text?.parse().ok()
    };
    let mut by_page: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (k, &slot) in order.iter().enumerate() {
        by_page.entry(slots.page(slot)).or_default().push(k);
    }
    for lines in by_page.values() {
        let Some(first_note) = lines
            .iter()
            .position(|&k| evidence.label[order[k].index()].is_some())
        else {
            continue;
        };
        let (body, notes) = lines.split_at(first_note);
        for value in notes
            .iter()
            .filter_map(|&k| evidence.label[order[k].index()].map(|label| label.value))
        {
            if body
                .iter()
                .any(|&k| references[k].iter().any(|&(v, ..)| v == value))
            {
                continue;
            }
            'search: for &k in body {
                if slots.line(pages, order[k]).source != "ocr" {
                    continue;
                }
                let text = &slots.line(pages, order[k]).text;
                let place = |start: usize, end: usize| {
                    (
                        legal_structure_model::utf16_len(&text[..start]) as u32,
                        legal_structure_model::utf16_len(&text[..end]) as u32,
                    )
                };
                let mut candidates: Vec<(u32, u32)> = Vec::new();
                if value == 0 {
                    if text.trim() == "*" {
                        let start = text.find('*').unwrap_or(0);
                        candidates.push(place(start, start + 1));
                    }
                    candidates.extend(
                        symbol
                            .captures_iter(text)
                            .filter_map(|c| c.get(1))
                            .map(|m| place(m.start(), m.end())),
                    );
                } else {
                    candidates.extend(
                        number
                            .captures_iter(text)
                            .filter_map(|c| c.get(1))
                            .filter(|m| figures(m.as_str()) == Some(value))
                            .map(|m| place(m.start(), m.end())),
                    );
                }
                for (start, end) in candidates {
                    if !references[k].iter().any(|&(_, a, b)| a < end && start < b) {
                        references[k].push((value, start, end));
                        references[k].sort_by_key(|&(_, start, _)| start);
                        break 'search;
                    }
                }
            }
        }
    }
}

/// A line's markers as the numbering grammar reads them (`word`: it opens on a division's word): its text's, those of the
/// print's run-ons taken apart, and those of its text as recognized before the repair (`recognized`).
fn line_readings(
    line: &Line,
    read: &[MarkerReading],
    word: bool,
    recognized: Option<&str>,
) -> Vec<MarkerReading> {
    let mut found: Vec<MarkerReading> = read
        .iter()
        .filter(|reading| word || !reading.worded())
        .cloned()
        .collect();
    let mut add = |readings: Vec<MarkerReading>| {
        for reading in readings {
            if !found.contains(&reading) {
                found.push(reading);
            }
        }
    };
    for variant in marker_variants(&line.text) {
        add(marker_readings(&variant, false));
    }
    if let Some(text) = recognized {
        add(marker_readings(text, word));
    }
    found
}

/// The margin's paragraph numbers, each with the lines its number opens: a number the grammar reads, its row's and twin's
/// lines read in the parse. Each number's place with its row's and twin's; and each line a number numbers, and each
/// number's own line, with the number's place.
fn margin_lines(
    order: &[Slot],
    readings: &[Vec<MarkerReading>],
    fences: &Fences,
) -> (
    HashMap<usize, (usize, Option<usize>)>,
    HashMap<usize, usize>,
) {
    let place = |slot: Slot| fences.place[slot.index()] as usize;
    let mut margin_rows = HashMap::new();
    let mut margins = HashMap::new();
    for (k, &slot) in order.iter().enumerate() {
        let Some(row) = fences.margin_number[slot.index()].map(place) else {
            continue;
        };
        if readings[k].is_empty() {
            continue;
        }
        let twin = fences.margin_twin[slot.index()]
            .map(place)
            .filter(|&twin| twin != row);
        margin_rows.insert(k, (row, twin));
        for opened in [k, row].into_iter().chain(twin) {
            margins.insert(opened, k);
        }
    }
    (margin_rows, margins)
}

#[cfg(test)]
mod tests {
    use super::*;
    use legal_pdf_core::model::Region;

    fn dummy_line(id: &str, bbox: [f64; 4]) -> Line {
        Line {
            id: id.to_owned(),
            bbox,
            text: id.to_owned(),
            size: bbox[3] - bbox[1],
            source: "native".to_owned(),
            ..Default::default()
        }
    }

    #[test]
    fn xy_cut_ranks_orders_title_two_columns_and_footer() {
        let page = Page {
            number: 1,
            index: 0,
            width: 612.0,
            height: 792.0,
            lines: vec![
                dummy_line("title", [72.0, 50.0, 540.0, 64.0]),
                dummy_line("r1", [330.0, 120.0, 540.0, 132.0]),
                dummy_line("l1", [72.0, 120.0, 270.0, 132.0]),
                dummy_line("r2", [330.0, 136.0, 540.0, 148.0]),
                dummy_line("l2", [72.0, 136.0, 270.0, 148.0]),
                dummy_line("footer", [72.0, 740.0, 540.0, 752.0]),
            ],
            text_quality: 1.0,
            ..Default::default()
        };
        let ranks = xy_cut_ranks(&page);
        // title=0, l1=1, l2=2, r1=3, r2=4, footer=5
        assert_eq!(ranks, vec![0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn page_vectors_detects_rules_and_shading_rects() {
        let page = Page {
            number: 1,
            index: 0,
            width: 600.0,
            height: 800.0,
            regions: vec![
                Region { id: "r1".into(), page_index: 0, kind: "rule".into(), line_ids: vec![], bbox: [50.0, 96.0, 300.0, 96.0], reading_order: 0 },
                Region { id: "r2".into(), page_index: 0, kind: "rule".into(), line_ids: vec![], bbox: [48.0, 96.0, 48.0, 120.0], reading_order: 0 },
                Region { id: "rc".into(), page_index: 0, kind: "rect".into(), line_ids: vec![], bbox: [48.0, 96.0, 300.0, 120.0], reading_order: 0 },
                Region { id: "bg".into(), page_index: 0, kind: "rect".into(), line_ids: vec![], bbox: [0.0, 0.0, 595.0, 795.0], reading_order: 0 },
            ],
            text_quality: 1.0,
            ..Default::default()
        };
        let pv = PageVectors::from_page(&page);
        let feats = pv.line_features([60.0, 100.0, 200.0, 112.0]);
        assert_eq!(feats[0], 1.0); // rule_above
        assert_eq!(feats[1], 0.0); // rule_below
        assert_eq!(feats[2], 1.0); // rule_left
        assert_eq!(feats[3], 0.0); // rule_right
        assert_eq!(feats[4], 1.0); // in_rect
        assert!((feats[5] - 0.3).abs() < 1e-6); // 3 nearby vector objects / 10
    }
}
