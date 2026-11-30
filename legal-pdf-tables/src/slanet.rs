//! Decoupled 2D table structure recognition via `SLANet_plus` ONNX (`7.76 MB`).
//!
//! Takes an upright RGB table crop, runs `SLANet_plus` on CPU (`488 × 488` padded square),
//! decodes HTML grid tokens (`<tr>`, `<td`, `colspan`, `rowspan`, `<td></td>`) and cell boxes,
//! and assigns extracted PDF words/lines inside the crop to a [`PdfTable`].

use crate::model::tables::{PdfTable, TableRow};
use crate::{cell_of, pieces, WHOLE};
use legal_pdf_core::model::Page;
use ort::{session::Session, value::TensorRef};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

const SLANET_SIDE: usize = 488;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

const SLANET_DEFAULT_CHARS: &[&str] = &[
    "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td", ">", "</td>",
    " colspan=\"2\"", " colspan=\"3\"", " colspan=\"4\"", " colspan=\"5\"", " colspan=\"6\"",
    " colspan=\"7\"", " colspan=\"8\"", " colspan=\"9\"", " colspan=\"10\"", " colspan=\"11\"",
    " colspan=\"12\"", " colspan=\"13\"", " colspan=\"14\"", " colspan=\"15\"", " colspan=\"16\"",
    " colspan=\"17\"", " colspan=\"18\"", " colspan=\"19\"", " colspan=\"20\"",
    " rowspan=\"2\"", " rowspan=\"3\"", " rowspan=\"4\"", " rowspan=\"5\"", " rowspan=\"6\"",
    " rowspan=\"7\"", " rowspan=\"8\"", " rowspan=\"9\"", " rowspan=\"10\"", " rowspan=\"11\"",
    " rowspan=\"12\"", " rowspan=\"13\"", " rowspan=\"14\"", " rowspan=\"15\"", " rowspan=\"16\"",
    " rowspan=\"17\"", " rowspan=\"18\"", " rowspan=\"19\"", " rowspan=\"20\"", "<td></td>",
];

#[derive(Debug, Clone, PartialEq)]
pub struct SlanetCell {
    pub row: usize,
    pub col: usize,
    pub row_span: usize,
    pub col_span: usize,
    pub header: bool,
    /// Bounding box in crop pixel coordinates `[x0, y0, x1, y1]`.
    pub bbox: [f64; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlanetGrid {
    pub num_rows: usize,
    pub num_cols: usize,
    pub cells: Vec<SlanetCell>,
    pub confidence: f32,
}

pub struct SlanetTableRecognizer {
    session: Session,
    input_name: String,
    vocab: Vec<String>,
}

/// Initialize the dynamic ONNX Runtime library from `runtime_dll` if not already initialized.
pub fn init_runtime(runtime_dll: &Path) -> Result<(), String> {
    legal_pdf_core::init_ort_runtime(runtime_dll, None)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn build_vocab(meta_chars: Option<&str>) -> Vec<String> {
    let mut chars: Vec<String> = match meta_chars {
        Some(raw) => raw
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect(),
        None => SLANET_DEFAULT_CHARS.iter().map(|&s| s.to_owned()).collect(),
    };
    if !chars.iter().any(|c| c == "<td></td>") {
        chars.push("<td></td>".to_owned());
    }
    chars.retain(|c| c != "<td>");
    let mut out = Vec::with_capacity(chars.len() + 2);
    out.push("sos".to_owned());
    out.extend(chars);
    out.push("eos".to_owned());
    out
}

/// Bilinearly resize an `src_w × src_h × 3` RGB byte slice into a padded NCHW `[1, 3, 488, 488]` tensor.
fn preprocess_rgb(rgb: &[u8], src_w: usize, src_h: usize) -> Result<Vec<f32>, String> {
    if src_w == 0 || src_h == 0 || rgb.len() < src_w * src_h * 3 {
        return Err(format!(
            "invalid RGB buffer: {} bytes for {src_w}x{src_h}",
            rgb.len()
        ));
    }
    let ratio = SLANET_SIDE as f64 / src_w.max(src_h) as f64;
    let rw = ((src_w as f64 * ratio) as usize).clamp(1, SLANET_SIDE);
    let rh = ((src_h as f64 * ratio) as usize).clamp(1, SLANET_SIDE);
    let plane = SLANET_SIDE * SLANET_SIDE;
    let mut tensor = vec![0.0f32; 3 * plane];
    let sx_scale = src_w as f64 / rw as f64;
    let sy_scale = src_h as f64 / rh as f64;
    for y in 0..rh {
        let sy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = (sy - y0 as f64) as f32;
        for x in 0..rw {
            let sx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (src_w - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = (sx - x0 as f64) as f32;
            let i00 = (y0 * src_w + x0) * 3;
            let i01 = (y0 * src_w + x1) * 3;
            let i10 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;
            let dst = y * SLANET_SIDE + x;
            for c in 0..3 {
                let top = f32::from(rgb[i00 + c]) * (1.0 - wx) + f32::from(rgb[i01 + c]) * wx;
                let bot = f32::from(rgb[i10 + c]) * (1.0 - wx) + f32::from(rgb[i11 + c]) * wx;
                let val = (top * (1.0 - wy) + bot * wy) / 255.0;
                tensor[c * plane + dst] = (val - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    Ok(tensor)
}

fn parse_span_attr(tok: &str, attr: &str) -> Option<usize> {
    let rest = tok.trim().strip_prefix(attr)?.strip_prefix("=\"")?.strip_suffix('"')?;
    rest.parse::<usize>().ok().filter(|&n| n >= 1)
}

/// Decode `SLANet_plus` token sequence and cell quad boxes into a normalized grid.
pub fn parse_structure_tokens(
    tokens: &[String],
    boxes: &[Option<[f64; 4]>],
    confidence: f32,
) -> SlanetGrid {
    let mut cells = Vec::new();
    let mut occupied = HashSet::<(usize, usize)>::new();
    let mut in_thead = false;
    let mut cur_row: Option<usize> = None;
    let mut col = 0usize;
    let mut next_row = 0usize;
    let mut idx = 0usize;

    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        match tok {
            "<thead>" => in_thead = true,
            "</thead>" => in_thead = false,
            "<tr>" => {
                cur_row = Some(next_row);
                next_row += 1;
                col = 0;
            }
            "</tr>" => {}
            "<td></td>" | "<td" | "<td>" => {
                let row_idx = *cur_row.get_or_insert_with(|| {
                    let r = next_row;
                    next_row += 1;
                    r
                });
                while occupied.contains(&(row_idx, col)) {
                    col += 1;
                }
                let mut col_span = 1usize;
                let mut row_span = 1usize;
                if tok == "<td" {
                    let mut k = idx + 1;
                    while k < tokens.len() {
                        let attr = tokens[k].as_str();
                        if attr == ">" {
                            idx = k;
                            break;
                        }
                        if let Some(cs) = parse_span_attr(attr, "colspan") {
                            col_span = cs;
                        } else if let Some(rs) = parse_span_attr(attr, "rowspan") {
                            row_span = rs;
                        } else if attr.starts_with("<t") || attr == "</td>" {
                            idx = k - 1;
                            break;
                        }
                        idx = k;
                        k += 1;
                    }
                }
                for dr in 0..row_span {
                    for dc in 0..col_span {
                        occupied.insert((row_idx + dr, col + dc));
                    }
                }
                if let Some(Some(bbox)) = boxes.get(cells.len()) {
                    cells.push(SlanetCell {
                        row: row_idx,
                        col,
                        row_span,
                        col_span,
                        header: in_thead,
                        bbox: *bbox,
                    });
                } else {
                    cells.push(SlanetCell {
                        row: row_idx,
                        col,
                        row_span,
                        col_span,
                        header: in_thead,
                        bbox: [0.0, 0.0, 0.0, 0.0],
                    });
                }
                col += col_span;
            }
            _ => {}
        }
        idx += 1;
    }

    let num_rows = cells
        .iter()
        .map(|c| c.row + 1)
        .max()
        .unwrap_or(next_row);
    let num_cols = cells
        .iter()
        .map(|c| c.col + c.col_span)
        .max()
        .unwrap_or(0)
        .max(1);

    SlanetGrid {
        num_rows,
        num_cols,
        cells,
        confidence,
    }
}

impl SlanetTableRecognizer {
    pub fn load(model_path: &Path, threads: usize) -> Result<Self, String> {
        let builder = Session::builder()
            .and_then(|b| b.with_intra_threads(threads.max(1)))
            .and_then(|b| b.with_inter_threads(1))
            .map_err(|e| format!("ort builder failed: {e}"))?;
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| format!("failed to load SLANet model {}: {e}", model_path.display()))?;
        let input_name = session
            .inputs
            .first()
            .ok_or_else(|| "SLANet model has no inputs".to_owned())?
            .name
            .clone();
        let meta_chars = session
            .metadata()
            .ok()
            .and_then(|m| m.custom("character").ok().flatten());
        let vocab = build_vocab(meta_chars.as_deref());
        Ok(Self {
            session,
            input_name,
            vocab,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// Recognize table HTML structure and cell boxes from an RGB image crop (`width × height`).
    pub fn recognize_crop(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<SlanetGrid, String> {
        let tensor_data = preprocess_rgb(rgb, width, height)?;
        let input = TensorRef::from_array_view((
            [1usize, 3, SLANET_SIDE, SLANET_SIDE],
            tensor_data.as_slice(),
        ))
        .map_err(|e| format!("tensor view failed: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|e| format!("SLANet inference failed: {e}"))?;
        if outputs.len() < 2 {
            return Err(format!("expected 2 outputs from SLANet, got {}", outputs.len()));
        }
        let (b_shape, b_vals) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("bbox extract failed: {e}"))?;
        let (p_shape, p_vals) = outputs[1]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("prob extract failed: {e}"))?;
        if b_shape.len() != 3 || p_shape.len() != 3 || b_shape[1] != p_shape[1] {
            return Err(format!("unexpected SLANet shapes: {b_shape:?} / {p_shape:?}"));
        }

        let seq_len = p_shape[1] as usize;
        let vocab_sz = p_shape[2] as usize;
        let box_dim = b_shape[2] as usize;
        let end_idx = self.vocab.len().saturating_sub(1);
        let ratio = (SLANET_SIDE as f64 / height.max(1) as f64).min(SLANET_SIDE as f64 / width.max(1) as f64);
        let sx = width as f64 * (SLANET_SIDE as f64 / (width as f64 * ratio));
        let sy = height as f64 * (SLANET_SIDE as f64 / (height as f64 * ratio));

        let mut tokens = Vec::new();
        let mut cell_boxes: Vec<Option<[f64; 4]>> = Vec::new();
        let mut score_sum = 0.0f64;

        for step in 0..seq_len {
            let row = &p_vals[step * vocab_sz..(step + 1) * vocab_sz];
            let (mut best_id, mut best_p) = (0usize, f32::NEG_INFINITY);
            for (cid, &p) in row.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_id = cid;
                }
            }
            if step > 0 && best_id == end_idx {
                break;
            }
            if best_id == 0 || best_id >= self.vocab.len() {
                continue;
            }
            let tok = &self.vocab[best_id];
            score_sum += f64::from(best_p);
            tokens.push(tok.clone());
            if matches!(tok.as_str(), "<td>" | "<td" | "<td></td>") && box_dim >= 8 {
                let raw = &b_vals[step * box_dim..step * box_dim + 8];
                if raw.iter().all(|&v| v == 0.0) {
                    cell_boxes.push(None);
                } else {
                    let xs = [0, 2, 4, 6].map(|i| f64::from(raw[i]) * sx);
                    let ys = [1, 3, 5, 7].map(|i| f64::from(raw[i]) * sy);
                    let x0 = xs.into_iter().fold(f64::INFINITY, f64::min).clamp(0.0, width as f64);
                    let x1 = xs.into_iter().fold(f64::NEG_INFINITY, f64::max).clamp(0.0, width as f64);
                    let y0 = ys.into_iter().fold(f64::INFINITY, f64::min).clamp(0.0, height as f64);
                    let y1 = ys.into_iter().fold(f64::NEG_INFINITY, f64::max).clamp(0.0, height as f64);
                    cell_boxes.push(Some([x0, y0, x1, y1]));
                }
            }
        }

        let conf = if tokens.is_empty() {
            0.0
        } else {
            (score_sum / tokens.len() as f64) as f32
        };
        Ok(parse_structure_tokens(&tokens, &cell_boxes, conf))
    }
}

/// Assign PDF words/lines inside `crop_bbox_pt` to their best-overlapping `SLANet_plus` cells,
/// returning a standard [`PdfTable`].
pub fn assign_page_words_to_grid(
    page: &Page,
    crop_bbox_pt: [f64; 4],
    crop_w: usize,
    crop_h: usize,
    grid: &SlanetGrid,
) -> PdfTable {
    let [cx0, cy0, cx1, cy1] = crop_bbox_pt;
    let sx = (cx1 - cx0).max(1.0) / crop_w.max(1) as f64;
    let sy = (cy1 - cy0).max(1.0) / crop_h.max(1) as f64;

    let pt_cells: Vec<[f64; 4]> = grid
        .cells
        .iter()
        .map(|c| {
            [
                cx0 + c.bbox[0] * sx,
                cy0 + c.bbox[1] * sy,
                cx0 + c.bbox[2] * sx,
                cy0 + c.bbox[3] * sy,
            ]
        })
        .collect();

    let mut xs = vec![cx0; grid.num_cols + 1];
    xs[grid.num_cols] = cx1;
    let mut col_edges: Vec<Vec<f64>> = vec![Vec::new(); grid.num_cols + 1];
    for (c, pt) in grid.cells.iter().zip(&pt_cells) {
        if pt[2] > pt[0] {
            col_edges[c.col].push(pt[0]);
            col_edges[c.col + c.col_span].push(pt[2]);
        }
    }
    for col in 1..grid.num_cols {
        if !col_edges[col].is_empty() {
            let mut vals = col_edges[col].clone();
            vals.sort_by(f64::total_cmp);
            xs[col] = vals[vals.len() / 2];
        } else {
            xs[col] = cx0 + (cx1 - cx0) * (col as f64 / grid.num_cols as f64);
        }
        if xs[col] < xs[col - 1] {
            xs[col] = xs[col - 1];
        }
    }

    let mut per_cell: Vec<Vec<(usize, usize)>> = vec![Vec::new(); grid.cells.len()];
    if !pt_cells.is_empty() {
        let overlap = |a: [f64; 4], b: [f64; 4]| {
            let ox = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let oy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            ox * oy
        };
        let assign_item = |bbox: [f64; 4]| -> Option<usize> {
            if overlap(bbox, crop_bbox_pt) <= 0.0 {
                return None;
            }
            let best_ov = pt_cells
                .iter()
                .enumerate()
                .map(|(idx, &cb)| (idx, overlap(bbox, cb)))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((idx, ov)) = best_ov {
                if ov > 0.0 {
                    return Some(idx);
                }
            }
            let wx = 0.5 * (bbox[0] + bbox[2]);
            let wy = 0.5 * (bbox[1] + bbox[3]);
            pt_cells
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = ((0.5 * (a[0] + a[2]) - wx).powi(2)) + ((0.5 * (a[1] + a[3]) - wy).powi(2));
                    let db = ((0.5 * (b[0] + b[2]) - wx).powi(2)) + ((0.5 * (b[1] + b[3]) - wy).powi(2));
                    da.total_cmp(&db)
                })
                .map(|(idx, _)| idx)
        };

        for (li, line) in page.lines.iter().enumerate() {
            if line.text.trim().is_empty() || overlap(line.bbox, crop_bbox_pt) <= 0.0 {
                continue;
            }
            if line.words.is_empty() {
                if let Some(ci) = assign_item(line.bbox) {
                    per_cell[ci].push((li, WHOLE));
                }
            } else {
                for (wi, word) in line.words.iter().enumerate() {
                    if !word.text.trim().is_empty() {
                        if let Some(ci) = assign_item(word.bbox) {
                            per_cell[ci].push((li, wi));
                        }
                    }
                }
            }
        }
    }

    let mut rows_map: BTreeMap<usize, (bool, Vec<(usize, crate::model::tables::TableCell)>)> = BTreeMap::new();
    for (idx, cell) in grid.cells.iter().enumerate() {
        let parts = pieces(page, std::mem::take(&mut per_cell[idx]));
        let mut tcell = cell_of(page, cell.col, parts);
        tcell.row_span = cell.row_span;
        tcell.column_span = cell.col_span;
        let entry = rows_map.entry(cell.row).or_insert((cell.header, Vec::new()));
        entry.0 |= cell.header;
        entry.1.push((cell.col, tcell));
    }

    let rows = rows_map
        .into_values()
        .map(|(header, mut cells)| {
            cells.sort_by_key(|(col, _)| *col);
            TableRow {
                header,
                cells: cells.into_iter().map(|(_, c)| c).collect(),
            }
        })
        .collect();

    PdfTable {
        rows,
        page_index: page.index,
        xs,
        top: cy0,
        bottom: cy1,
    }
}

/// Convert PDF point coordinates `[x0, y0, x1, y1]` (top-down origin matching `Page::lines`)
/// into padded image pixel bounds `[px0, py0, px1, py1]` and their aligned point box.
pub fn crop_bbox_to_pixels(
    page: &Page,
    pix_w: usize,
    pix_h: usize,
    crop_bbox_pt: [f64; 4],
    pad_px: usize,
) -> Option<([usize; 4], [f64; 4])> {
    if pix_w == 0 || pix_h == 0 || page.width <= 0.0 || page.height <= 0.0 {
        return None;
    }
    let scale_x = pix_w as f64 / page.width;
    let scale_y = pix_h as f64 / page.height;
    let pad = pad_px as isize;
    let px0 = ((crop_bbox_pt[0] * scale_x).floor() as isize - pad).clamp(0, pix_w as isize) as usize;
    let py0 = ((crop_bbox_pt[1] * scale_y).floor() as isize - pad).clamp(0, pix_h as isize) as usize;
    let px1 = ((crop_bbox_pt[2] * scale_x).ceil() as isize + pad).clamp(0, pix_w as isize) as usize;
    let py1 = ((crop_bbox_pt[3] * scale_y).ceil() as isize + pad).clamp(0, pix_h as isize) as usize;
    if px1 <= px0 || py1 <= py0 {
        return None;
    }
    let aligned_pt = [
        px0 as f64 / scale_x,
        py0 as f64 / scale_y,
        px1 as f64 / scale_x,
        py1 as f64 / scale_y,
    ];
    Some(([px0, py0, px1, py1], aligned_pt))
}

/// Render `page.index`, crop `crop_bbox_pt` (in top-down PDF points), run `SLANet_plus`,
/// and assign `page.lines` words/lines to the predicted grid.
pub fn recognize_page_table(
    recognizer: &mut SlanetTableRecognizer,
    renderer: &legal_pdf_core::render::PageRenderer<'_>,
    page: &Page,
    crop_bbox_pt: [f64; 4],
) -> Result<PdfTable, String> {
    let pixmap = renderer
        .render(page.index)
        .ok_or_else(|| format!("page {} renders to nothing", page.number))?;
    let pix_w = usize::from(pixmap.width());
    let pix_h = usize::from(pixmap.height());
    let ([px0, py0, px1, py1], aligned_pt) = crop_bbox_to_pixels(page, pix_w, pix_h, crop_bbox_pt, 6)
        .ok_or_else(|| format!("invalid table crop bbox on page {}", page.number))?;
    let crop_w = px1 - px0;
    let crop_h = py1 - py0;
    let rgba = pixmap.data_as_u8_slice();
    let mut rgb = Vec::with_capacity(crop_w * crop_h * 3);
    for y in py0..py1 {
        let row_start = (y * pix_w + px0) * 4;
        for x in 0..crop_w {
            let p = row_start + x * 4;
            rgb.push(rgba[p]);
            rgb.push(rgba[p + 1]);
            rgb.push(rgba[p + 2]);
        }
    }
    let grid = recognizer.recognize_crop(&rgb, crop_w, crop_h)?;
    Ok(assign_page_words_to_grid(page, aligned_pt, crop_w, crop_h, &grid))
}

/// Convert a [`PdfTable`] into per-line `(column, utf16_start, utf16_end)` cell spans
/// matching `legal_pdf_doc`'s `Move::cells` contract consumed by `legal_pdf_graph::write`.
pub fn table_to_line_cells(page: &Page, table: &PdfTable) -> HashMap<String, Vec<(u32, u32, u32)>> {
    let line_u16_len: HashMap<&str, u32> = page
        .lines
        .iter()
        .map(|l| (l.id.as_str(), l.text.encode_utf16().count() as u32))
        .collect();
    let mut out: HashMap<String, Vec<(u32, u32, u32)>> = HashMap::new();
    for row in &table.rows {
        for cell in &row.cells {
            let col = cell.column as u32;
            for part in &cell.parts {
                let Some(&full_len) = line_u16_len.get(part.line_id.as_str()) else {
                    continue;
                };
                let (s, e) = match part.chars {
                    Some((s, e)) => ((s as u32).min(full_len), (e as u32).min(full_len)),
                    None => (0, full_len),
                };
                if e > s {
                    out.entry(part.line_id.clone()).or_default().push((col, s, e));
                }
            }
        }
    }
    for spans in out.values_mut() {
        spans.sort_by_key(|&(col, s, e)| (s, col, e));
    }
    out
}

/// Group contiguous DOC `TABLE` regions per page into crop boxes `[x0, y0, x1, y1]` and line move indices `k`.
pub fn collect_page_table_clusters(
    pages: &[Page],
    slots: &crate::model::Slots,
    fences: &crate::model::fences::Fences,
    moves: &[crate::model::machine::machine::Move],
) -> Vec<(usize, [f64; 4], Vec<usize>)> {
    use crate::model::regions::{FURNITURE, LINE_LABEL, PAGE_LABEL, TABLE};
    let mut out = Vec::new();
    let mut cur_page: Option<usize> = None;
    let mut cur_ks: Vec<usize> = Vec::new();
    let mut cur_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

    let flush = |out: &mut Vec<(usize, [f64; 4], Vec<usize>)>, page: &mut Option<usize>, ks: &mut Vec<usize>, bb: &mut [f64; 4]| {
        if let Some(pg) = page.take() {
            if ks.len() >= 2 && bb[2] > bb[0] && bb[3] > bb[1] {
                out.push((pg, *bb, std::mem::take(ks)));
            } else {
                ks.clear();
            }
        }
        *bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    };

    for (k, mv) in moves.iter().enumerate() {
        let slot = fences.order[k];
        let pg = slots.page(slot);
        let reg = mv.region;
        if reg == TABLE {
            if cur_page.is_some_and(|p| p != pg) {
                flush(&mut out, &mut cur_page, &mut cur_ks, &mut cur_bbox);
            }
            cur_page = Some(pg);
            cur_ks.push(k);
            let line = slots.line(pages, slot);
            if !line.text.trim().is_empty() && line.bbox[2] > line.bbox[0] && line.bbox[3] > line.bbox[1] {
                cur_bbox[0] = cur_bbox[0].min(line.bbox[0]);
                cur_bbox[1] = cur_bbox[1].min(line.bbox[1]);
                cur_bbox[2] = cur_bbox[2].max(line.bbox[2]);
                cur_bbox[3] = cur_bbox[3].max(line.bbox[3]);
            }
        } else if cur_page == Some(pg) && matches!(reg, FURNITURE | PAGE_LABEL | LINE_LABEL) {
            continue;
        } else {
            flush(&mut out, &mut cur_page, &mut cur_ks, &mut cur_bbox);
        }
    }
    flush(&mut out, &mut cur_page, &mut cur_ks, &mut cur_bbox);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use legal_pdf_core::model::{Line, Word};

    #[test]
    fn parses_html_tokens_with_colspan_and_rowspan() {
        let toks: Vec<String> = [
            "<thead>", "<tr>",
            "<td", " colspan=\"2\"", ">", "</tr>",
            "</thead>", "<tbody>", "<tr>",
            "<td", " rowspan=\"2\"", ">", "<td></td>",
            "</tr>", "<tr>",
            "<td></td>",
            "</tr>", "</tbody>",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let boxes = vec![
            Some([0.0, 0.0, 200.0, 30.0]),
            Some([0.0, 30.0, 100.0, 90.0]),
            Some([100.0, 30.0, 200.0, 60.0]),
            Some([100.0, 60.0, 200.0, 90.0]),
        ];
        let grid = parse_structure_tokens(&toks, &boxes, 0.98);
        assert_eq!(grid.num_rows, 3);
        assert_eq!(grid.num_cols, 2);
        assert_eq!(grid.cells.len(), 4);
        assert!(grid.cells[0].header);
        assert_eq!((grid.cells[0].row, grid.cells[0].col, grid.cells[0].col_span), (0, 0, 2));
        assert_eq!((grid.cells[1].row, grid.cells[1].col, grid.cells[1].row_span), (1, 0, 2));
        assert_eq!((grid.cells[2].row, grid.cells[2].col), (1, 1));
        // Row 2 col 0 is occupied by rowspan=2 from row 1, so cell 3 shifts to col 1.
        assert_eq!((grid.cells[3].row, grid.cells[3].col), (2, 1));
    }

    #[test]
    fn assigns_page_words_into_slanet_pdf_table() {
        let grid = SlanetGrid {
            num_rows: 2,
            num_cols: 2,
            cells: vec![
                SlanetCell { row: 0, col: 0, row_span: 1, col_span: 1, header: true, bbox: [0.0, 0.0, 100.0, 50.0] },
                SlanetCell { row: 0, col: 1, row_span: 1, col_span: 1, header: true, bbox: [100.0, 0.0, 200.0, 50.0] },
                SlanetCell { row: 1, col: 0, row_span: 1, col_span: 1, header: false, bbox: [0.0, 50.0, 100.0, 100.0] },
                SlanetCell { row: 1, col: 1, row_span: 1, col_span: 1, header: false, bbox: [100.0, 50.0, 200.0, 100.0] },
            ],
            confidence: 0.99,
        };
        let page = Page {
            index: 0,
            number: 1,
            width: 600.0,
            height: 800.0,
            lines: vec![
                Line {
                    id: "l1".into(),
                    text: "Item Amount".into(),
                    bbox: [55.0, 110.0, 245.0, 130.0],
                    words: vec![
                        Word { id: "w1".into(), text: "Item".into(), bbox: [55.0, 110.0, 120.0, 130.0], start: 0, end: 4, underlined: false, struck: false, weight: 0.0 },
                        Word { id: "w2".into(), text: "Amount".into(), bbox: [160.0, 110.0, 245.0, 130.0], start: 5, end: 11, underlined: false, struck: false, weight: 0.0 },
                    ],
                    ..Default::default()
                },
                Line {
                    id: "l2".into(),
                    text: "Fee $50".into(),
                    bbox: [55.0, 160.0, 245.0, 180.0],
                    words: vec![
                        Word { id: "w3".into(), text: "Fee".into(), bbox: [55.0, 160.0, 120.0, 180.0], start: 0, end: 3, underlined: false, struck: false, weight: 0.0 },
                        Word { id: "w4".into(), text: "$50".into(), bbox: [160.0, 160.0, 245.0, 180.0], start: 4, end: 7, underlined: false, struck: false, weight: 0.0 },
                    ],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let table = assign_page_words_to_grid(&page, [50.0, 100.0, 250.0, 200.0], 200, 100, &grid);
        assert_eq!(table.rows.len(), 2);
        assert!(table.rows[0].header);
        assert!(!table.rows[1].header);
        assert_eq!(table.rows[0].cells[0].text(), "Item");
        assert_eq!(table.rows[0].cells[1].text(), "Amount");
        assert_eq!(table.rows[1].cells[0].text(), "Fee");
        assert_eq!(table.rows[1].cells[1].text(), "$50");
    }

    #[test]
    fn slanet_onnx_loads_and_runs_if_staged() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let model = root.join("runtime/table/slanet-plus.onnx");
        let dll = root.join("runtime/onnxruntime.dll");
        if !model.is_file() || !dll.is_file() {
            return;
        }
        init_runtime(&dll).expect("ort runtime init");
        let mut rec = SlanetTableRecognizer::load(&model, 1).expect("load slanet");
        assert_eq!(rec.vocab_len(), 50);
        // White 240x160 image with dark horizontal/vertical table grid lines.
        let (w, h) = (240usize, 160usize);
        let mut rgb = vec![255u8; w * h * 3];
        for x in 10..230 {
            for y in [10usize, 50, 100, 150] {
                let p = (y * w + x) * 3;
                rgb[p..p + 3].copy_from_slice(&[0, 0, 0]);
            }
        }
        for y in 10..150 {
            for x in [10usize, 120, 230] {
                let p = (y * w + x) * 3;
                rgb[p..p + 3].copy_from_slice(&[0, 0, 0]);
            }
        }
        let grid = rec.recognize_crop(&rgb, w, h).expect("recognize synthetic table");
        assert!(grid.num_rows >= 1 && !grid.cells.is_empty());
    }

    #[test]
    fn converts_bbox_pixels_and_table_to_line_cells() {
        let grid = SlanetGrid {
            num_rows: 1,
            num_cols: 2,
            cells: vec![
                SlanetCell { row: 0, col: 0, row_span: 1, col_span: 1, header: false, bbox: [0.0, 0.0, 100.0, 50.0] },
                SlanetCell { row: 0, col: 1, row_span: 1, col_span: 1, header: false, bbox: [100.0, 0.0, 200.0, 50.0] },
            ],
            confidence: 0.99,
        };
        let page = Page {
            index: 0,
            number: 1,
            width: 600.0,
            height: 800.0,
            lines: vec![Line {
                id: "l1".into(),
                text: "Fee $50".into(),
                bbox: [55.0, 110.0, 245.0, 130.0],
                words: vec![
                    Word { id: "w1".into(), text: "Fee".into(), bbox: [55.0, 110.0, 120.0, 130.0], start: 0, end: 3, underlined: false, struck: false, weight: 0.0 },
                    Word { id: "w2".into(), text: "$50".into(), bbox: [160.0, 110.0, 245.0, 130.0], start: 4, end: 7, underlined: false, struck: false, weight: 0.0 },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let ([px0, py0, px1, py1], aligned) = crop_bbox_to_pixels(&page, 1200, 1600, [50.0, 100.0, 250.0, 150.0], 4).unwrap();
        assert_eq!((px0, py0, px1, py1), (96, 196, 504, 304));
        assert!((aligned[0] - 48.0).abs() < 1e-6 && (aligned[2] - 252.0).abs() < 1e-6);

        let table = assign_page_words_to_grid(&page, [50.0, 100.0, 250.0, 150.0], 200, 50, &grid);
        let mapped = table_to_line_cells(&page, &table);
        assert_eq!(mapped.get("l1").map(Vec::as_slice), Some(&[(0, 0, 3), (1, 4, 7)][..]));
    }

    #[test]
    fn collect_page_table_clusters_groups_contiguous_table_lines_per_page() {
        use crate::model::regions::{FURNITURE, TABLE, TEXT};
        use crate::model::machine::machine::Move;
        use crate::model::fences::Fences;
        use crate::model::{Slot, Slots};
        let mk_line = |id: &str, bbox: [f64; 4]| Line {
            id: id.into(),
            text: "row".into(),
            bbox,
            ..Default::default()
        };
        let pages = vec![
            Page {
                index: 0,
                number: 1,
                width: 600.0,
                height: 800.0,
                lines: vec![
                    mk_line("p1-l1", [50.0, 100.0, 300.0, 120.0]),
                    mk_line("p1-l2", [50.0, 5.0, 300.0, 20.0]),
                    mk_line("p1-l3", [60.0, 125.0, 310.0, 145.0]),
                    mk_line("p1-l4", [50.0, 200.0, 500.0, 215.0]),
                    mk_line("p1-l5", [50.0, 300.0, 200.0, 315.0]),
                ],
                ..Default::default()
            },
            Page {
                index: 1,
                number: 2,
                width: 600.0,
                height: 800.0,
                lines: vec![
                    mk_line("p2-l1", [40.0, 80.0, 400.0, 100.0]),
                    mk_line("p2-l2", [45.0, 105.0, 420.0, 125.0]),
                ],
                ..Default::default()
            },
        ];
        let slots = Slots::of(&pages);
        let mut fences = Fences::default();
        fences.order = (0..7).map(|i| Slot(i)).collect();
        let moves = vec![
            Move::plain(TABLE, true),
            Move::plain(FURNITURE, false),
            Move::plain(TABLE, false),
            Move::plain(TEXT, true),
            Move::plain(TABLE, true),
            Move::plain(TABLE, true),
            Move::plain(TABLE, false),
        ];
        let clusters = collect_page_table_clusters(&pages, &slots, &fences, &moves);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].0, 0);
        assert_eq!(clusters[0].1, [50.0, 100.0, 310.0, 145.0]);
        assert_eq!(clusters[0].2, vec![0, 2]);
        assert_eq!(clusters[1].0, 1);
        assert_eq!(clusters[1].1, [40.0, 80.0, 420.0, 125.0]);
        assert_eq!(clusters[1].2, vec![5, 6]);
    }
}
