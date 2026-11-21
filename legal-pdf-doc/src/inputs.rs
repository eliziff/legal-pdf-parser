//! DOC inputs, in reading order, computed once from a document.
use crate::model::machine::lines::LineTable;
use super::*;

pub struct Inputs {
    /// Each line's own features as bytes on their scales (`scale`), WIDTH a line; the document's shape, SHAPE of them.
    pub own: Vec<i8>,
    pub shape: Vec<i8>,
    /// Each line's box (x0, y0, x1, y1) and type size, as measured.
    pub boxes: Vec<f32>,
    pub size: Vec<f32>,
    pub pages: Vec<usize>,
    pub looks: Vec<i64>,
    pub templates: Vec<i64>,
    pub anchors: Vec<u8>,
    /// Each template's measured row, ROW wide.
    pub rows: Vec<f32>,
    pub t0: Vec<u8>,
    /// Each line's first marker reading: its family, value and prefix's length (`reader::line_marker`).
    pub markers: Vec<(i64, i64, i64)>,
    /// Each line's tokens end to end, and each line's count of them, where a text model tokenized them.
    pub tokens: Option<(Vec<u32>, Vec<usize>)>,
}

impl Inputs {
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        slots: &Slots,
        fences: &Fences,
        decision: &Decision,
        table: &LineTable,
        texts: &[&str],
        tokenize: Option<&dyn Fn(&[&str]) -> Result<(Vec<u32>, Vec<usize>), String>>,
        measure_lines: &dyn Fn() -> crate::model::machine::lines::Measures,
    ) -> Result<Self, String> {
        let measures = measure_lines();
        let sheet = Stylesheet::read(slots, fences, table, &measures, decision);
        let n = fences.order.len();
        let rows = sheet.rows(table, &measures);
        Ok(Self {
            own: scale::quantized(&measures.own),
            shape: scale::shape(&measures.shape).to_vec(),
            boxes: reader::boxes(&measures),
            size: (0..n).map(|k| measures.row(k)[feature("size")]).collect(),
            pages: fences.order.iter().map(|&slot| slots.page(slot)).collect(),
            looks: table.looks.iter().map(|&l| i64::from(l)).collect(),
            templates: sheet.template.iter().map(|&t| i64::from(t)).collect(),
            anchors: sheet.anchor.iter().map(|&a| a as u8).collect(),
            rows: if rows.is_empty() {
                vec![0.0; stylesheet::ROW]
            } else {
                rows.concat()
            },
            t0: measures.t0.clone(),
            markers: reader::line_markers(table),
            tokens: tokenize.map(|tokenize| tokenize(texts)).transpose()?,
        })
    }
}
