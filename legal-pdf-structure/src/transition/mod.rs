//! Tier 1 over tier 0's reading: Detect-Order-Construct (`doc`, with `encoder`) reads the document's lines, measured over
//! tier 0's line table and decision, and gives each line a move (`machine::Move`); the writer takes them in place of tier
//! 0's, the notes aside (`crate::emit`). A parse given a `Doc` (the engine's, where the request names DOC and its mode
//! is promoted) reads with it. What else it reads is one value, `Settings`, filled once from the environment's
//! LEGALPDF_TRANSITION_ names for the harnesses:
//!   LEGALPDF_TRANSITION_DOC_ORDER=on, the reading's order read off the successor head; LEGALPDF_TRANSITION_DOC_TIMES,
//!   each document's stages' times;
//! - LEGALPDF_TRANSITION_CONFUSIONS, how recognition misreads the characters of a line's opening marker, counted over
//!   have it, in the line table both tiers read;
//!   beside them (`<sha>.json`).

use legal_pdf_core::model::Page;
use crate::decide::{Decision, Notes};
use crate::fences::Fences;
use crate::model::{Evidence, Slots};
use std::{collections::{HashMap, HashSet}, path::{Path, PathBuf}, sync::OnceLock};

use crate::emit;
use crate::machine::{lines::*, machine::*};
use crate::model::regions::*;
mod stylesheet;
pub(crate) use stylesheet::*;
#[cfg(feature = "encoder")]
#[macro_use]
mod onnx;
mod doc;

/// Tier 1, DOC's stages loaded (`Doc::load`), which a parse reads with where it is given one; none without `encoder`.
#[cfg(feature = "encoder")]
pub use doc::Reader as Doc;
#[cfg(not(feature = "encoder"))]
pub enum Doc {}
#[cfg(not(feature = "encoder"))]
impl Doc {
    pub fn load(_: &Path, _: Option<&Path>, _: bool, _: bool) -> Result<Self, String> {
        Err("this parser was built without DOC (the encoder feature)".to_owned())
    }
}

/// The region-and-opening classes (`region * 2 + opens`) DOC's line head scores.
const CLASSES: usize = 34;


pub(crate) struct Settings {
    #[cfg(feature = "encoder")]
    doc: Option<doc::Reader>,
    pub(crate) confusions: HashMap<char, Vec<(char, f32)>>,
}

/// The harnesses' settings, read once: the entry points' only source of them.
fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(Settings::from_environment)
}

impl Settings {
    /// The settings the LEGALPDF_TRANSITION_ names in the environment give.
    fn from_environment() -> Self {
        let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
        Settings {
            #[cfg(feature = "encoder")]
            doc: var("LEGALPDF_TRANSITION_DOC").and_then(|dir| {
                doc::Reader::load(&dir, None, std::env::var("LEGALPDF_TRANSITION_DOC_ORDER").is_ok_and(|v| v == "on"), std::env::var_os("LEGALPDF_TRANSITION_DOC_TIMES").is_some())
                    .map_err(|e| eprintln!("transition parser: {e}")).ok()
            }),
            confusions: var("LEGALPDF_TRANSITION_CONFUSIONS").map(|path| read_confusions(&path)).unwrap_or_default(),
        }
    }
}

/// How recognition misreads the characters of a line's opening marker (LEGALPDF_TRANSITION_CONFUSIONS), for the line
/// table both tiers read; none where it is not given.
pub(crate) fn confusions() -> &'static HashMap<char, Vec<(char, f32)>> {
    &settings().confusions
}

/// Little-endian 32-bit floats, four bytes each.
#[cfg_attr(not(feature = "encoder"), allow(dead_code))]
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// The confusion table at `path`: each misread character's meant ones, likeliest first.
fn read_confusions(path: &Path) -> HashMap<char, Vec<(char, f32)>> {
    let table: HashMap<String, HashMap<String, f32>> = std::fs::read_to_string(path).ok().and_then(|text| serde_json::from_str(&text).ok()).unwrap_or_else(|| {
        eprintln!("transition parser: no confusion table at {}", path.display());
        HashMap::new()
    });
    table.into_iter().filter_map(|(read, meant)| {
        let mut meant: Vec<(char, f32)> = meant.into_iter().filter_map(|(c, p)| Some((c.chars().next()?, p))).collect();
        meant.sort_by(|a, b| b.1.total_cmp(&a.1));
        Some((read.chars().next()?, meant))
    }).collect()
}


/// DOC's moves over tier 0's reading of a document (its notes and decision, `table` the line table both tiers read),
#[allow(clippy::too_many_arguments)]
pub(crate) fn over_tier0(pages: &[Page], slots: &Slots, evidence: &Evidence, fences: &Fences, geometry: &crate::layout::Geometry, sha256: &str,
    notes: &Notes, decision: &Decision, table: &LineTable, doc: Option<&Doc>) -> Option<Vec<Move>> {
    let s = settings();
    #[cfg(feature = "encoder")]
    let reader = doc.or(s.doc.as_ref());
    #[cfg(not(feature = "encoder"))]
    let reader = doc;
    let measures = table.measure(pages, slots, evidence, fences, geometry, notes, decision);
    let sheet = Stylesheet::read(slots, fences, table, &measures, decision);
    let views = LineView::all(evidence, fences, table);
    let texts: Vec<&str> = fences.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect();
    let ids: Vec<&str> = fences.order.iter().map(|&slot| slots.line(pages, slot).id.as_str()).collect();
    let line_pages: Vec<usize> = fences.order.iter().map(|&slot| slots.page(slot)).collect();
    let ranks: Vec<i64> = {
        ids.iter().map(|id| ranks.and_then(|r| r.get(&format!("{id}@0"))).copied().unwrap_or(-1)).collect()
    };
    let place: HashMap<&str, i64> = ids.iter().enumerate().map(|(k, &id)| (id, k as i64)).collect();
        if row[6] >= 0 {
            row[6] = pieces.and_then(|pieces| pieces.get(row[6] as usize)).and_then(|piece| place.get(piece.split('@').next().unwrap_or(piece))).copied().unwrap_or(-1);
        }
        row
    }).collect();
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(folder)?;
            let bytes: Vec<u8> = measures.features.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(folder.join(format!("{sha256}.lines.f32")), bytes)?;
            let meta = serde_json::json!({
                "sha256": sha256, "ids": ids, "lines": ids.len(), "line_width": ALL,
                "texts": texts, "looks": &table.looks, "pages": line_pages, "references": &table.references, "ranks": ranks,
                "templates": &sheet.template, "template_rows": sheet.rows(table, &measures), "anchors": &sheet.anchor, "t0": &measures.t0,
                "note_numbers": views.iter().zip(&texts).map(|(view, text)| doc::note_number(view, text).map_or(-1, i64::from)).collect::<Vec<_>>(),
            });
            std::fs::write(folder.join(format!("{sha256}.json")), serde_json::to_vec(&meta)?)
        };
    }
    }
    #[cfg(feature = "encoder")]
    return reader.and_then(|reader| reader.read(table, &measures, &views, &texts, &line_pages, &doc::Style::of(&sheet, table, &measures))
        .map_err(|error| eprintln!("transition parser DOC {sha256}: {error}")).ok());
    #[cfg(not(feature = "encoder"))]
    None
}
