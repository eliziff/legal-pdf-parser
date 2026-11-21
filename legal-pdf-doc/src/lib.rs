//! Detect-Order-Construct reads the line table and tier 0 decisions and returns one move per line.

// The crates this stage reads, by the names its paths use.
use legal_pdf_structure_model as model;
use legal_pdf_rules as rules;
use crate as doc;

use crate::model::machine::lines::LineTable;
use crate::model::decide::Decision;
use crate::model::fences::Fences;
use crate::model::Slots;
use legal_pdf_core::model::Page;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use crate::model::machine::{machine::*};
use crate::model::regions::*;
mod stylesheet;
pub use stylesheet::*;
pub use stylesheet::ROW;
#[cfg(feature = "encoder")]
#[macro_use]
mod onnx;
mod inputs;
pub use inputs::Inputs;
pub mod reader;
pub use reader::{region_boxes, resets, sections, DOC_KINDS, TABLE_COLS};
mod scale;
#[cfg(feature = "encoder")]
mod trees;
pub mod tensors;

/// Tier 1, DOC's stages loaded (`Doc::load`), which a parse reads with where it is given one; none without `encoder`.
#[cfg(feature = "encoder")]
pub use reader::Reader as Doc;
#[cfg(not(feature = "encoder"))]
pub enum Doc {}
#[cfg(not(feature = "encoder"))]
impl Doc {
    pub fn load(_: &Path, _: Option<&Path>, _: bool, _: usize) -> Result<Self, String> {
        Err("this parser was built without DOC (the encoder feature)".to_owned())
    }
}

/// The region-and-opening classes (`region * 2 + opens`) DOC's line head scores.
const CLASSES: usize = 34;

/// Read the document with the requested model, or keep tier 0 when no model is loaded.
#[cfg(feature = "encoder")]
#[allow(clippy::too_many_arguments)]
pub fn over_tier0(
    pages: &[Page],
    slots: &Slots,
    fences: &Fences,
    sha256: &str,
    decision: &Decision,
    table: &LineTable,
    views: &[LineView],
    doc: Option<&Doc>,
    measure_lines: &dyn Fn() -> model::machine::lines::Measures,
) -> Option<Vec<Move>> {
    let reader = doc?;
    let texts: Vec<_> = fences.order.iter()
        .map(|&slot| slots.line(pages, slot).text.as_str())
        .collect();
    let tokenize = |texts: &[&str]| reader.text().tokens(texts);
    let inputs = Inputs::of(slots, fences, decision, table, &texts, Some(&tokenize), measure_lines)
        .map_err(|error| eprintln!("DOC {sha256}: {error}")).ok()?;
    reader.read(&inputs, table, views, &texts, None)
        .map_err(|error| eprintln!("DOC {sha256}: {error}")).ok()
}
