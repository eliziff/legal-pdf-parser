//! Tier 1 over tier 0's reading: Detect-Order-Construct (`reader`, with `encoder`) reads the document's lines, measured over
//! tier 0's line table and decision, and gives each line a move (`machine::Move`); the writer takes them in place of tier
//! 0's, the notes aside. A parse given a `Doc` (the engine's, where the request names DOC and its mode is promoted) reads
//! with it. What else it reads is one value, `Settings`, filled once from the environment for the harnesses:
//!   each document's stages' times;

use legal_pdf_core::model::Page;
use crate::decide::{Decision, Notes};
use crate::fences::Fences;
use crate::model::{Evidence, Slots};
use std::{collections::{HashMap, HashSet}, path::{Path, PathBuf}, sync::OnceLock};

use crate::machine::{lines::*, machine::*};
use crate::model::regions::*;
mod stylesheet;
pub(crate) use stylesheet::*;
#[cfg(feature = "encoder")]
#[macro_use]
mod onnx;
mod entry;
pub use entry::Entry;
mod inputs;
pub(crate) use inputs::Inputs;
mod reader;
mod scale;
#[cfg(feature = "encoder")]
mod trees;
pub use targets::targets;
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


pub(crate) struct Settings {
    #[cfg(feature = "encoder")]
    doc: Option<reader::Reader>,
    #[cfg(feature = "encoder")]
    text: Option<reader::TextModel>,
}

/// The harnesses' settings, read once: the entry points' only source of them.
fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(Settings::from_environment)
}

impl Settings {
    /// The settings the LEGALPDF_DOC_ names in the environment give.
    fn from_environment() -> Self {
        let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
        Settings {
            #[cfg(feature = "encoder")]
            #[cfg(feature = "encoder")]
            doc: var("LEGALPDF_DOC").and_then(|dir| {
                reader::Reader::load(&dir, None, std::env::var_os("LEGALPDF_DOC_TIMES").is_some(), 1)
                    .map_err(|e| eprintln!("DOC: {e}")).ok()
            }),
        }
    }
}



struct Measured<'a> {
    texts: Vec<&'a str>,
    ids: Vec<&'a str>,
    inputs: Inputs,
    ranks: Vec<i64>,
    note_refs: Vec<i64>,
}

/// DOC's moves over tier 0's reading of a document (its notes and decision, `table` the line table both tiers read),
/// entry keeps it). None where neither reads: the output is tier 0's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn over_tier0(pages: &[Page], slots: &Slots, evidence: &Evidence, fences: &Fences, geometry: &crate::layout::Geometry, sha256: &str,
    let s = settings();
    #[cfg(feature = "encoder")]
    let reader = doc.or(s.doc.as_ref());
    #[cfg(not(feature = "encoder"))]
    let reader = doc;
        // (A parse kept for itself alone: DOC's inputs, its measuring's whole cost, are not made.)
        }
        return None;
    }
    let measured = measure(pages, slots, evidence, fences, geometry, sha256, notes, decision, table, reader)?;
    }
    }
    #[cfg(feature = "encoder")]
    return reader.and_then(|reader| reader.read(&measured.inputs, table, views, &measured.texts,
        .map_err(|error| eprintln!("DOC {sha256}: {error}")).ok());
    #[cfg(not(feature = "encoder"))]
    None
}

/// is written with.
#[allow(clippy::too_many_arguments)]
fn measure<'a>(pages: &'a [Page], slots: &Slots, evidence: &Evidence, fences: &Fences, geometry: &crate::layout::Geometry, sha256: &str,
    notes: &Notes, decision: &Decision, table: &LineTable, reader: Option<&Doc>) -> Option<Measured<'a>> {
    let s = settings();
    let texts: Vec<&str> = fences.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect();
    let ids: Vec<&str> = fences.order.iter().map(|&slot| slots.line(pages, slot).id.as_str()).collect();
    #[cfg(feature = "encoder")]
    let model = reader.map(|reader| reader.text()).or(s.text.as_ref());
    #[cfg(feature = "encoder")]
    let tokenize = model.map(|model| move |texts: &[&str]| model.tokens(texts));
    #[cfg(feature = "encoder")]
    let tokenize = tokenize.as_ref().map(|f| f as &dyn Fn(&[&str]) -> Result<(Vec<u32>, Vec<usize>), String>);
    #[cfg(not(feature = "encoder"))]
    let tokenize = { let _ = reader; None };
    let inputs = Inputs::of(pages, slots, evidence, fences, geometry, notes, decision, table, &texts, tokenize)
        .map_err(|error| eprintln!("DOC {sha256}: {error}")).ok()?;
    let ranks: Vec<i64> = {
        ids.iter().map(|id| ranks.and_then(|r| r.get(&format!("{id}@0"))).copied().unwrap_or(-1)).collect()
    };
    let place: HashMap<&str, i64> = ids.iter().enumerate().map(|(k, &id)| (id, k as i64)).collect();
    let line_of = |row: i64| pieces.and_then(|pieces| pieces.get(row as usize)).and_then(|piece| place.get(piece.split('@').next().unwrap_or(piece))).copied().unwrap_or(-1);
    let note_refs: Vec<i64> = {
        ids.iter().map(|id| refs.and_then(|r| r.get(&format!("{id}@0"))).map_or(-1, |&row| line_of(row))).collect()
    };
        if row[6] >= 0 {
            row[6] = line_of(row[6]);
        }
        row
    }).collect();
}


/// The entry is keyed by what the parse read, not by the build that read it: a document this build reads as the last one
/// did (the same arrays, lines and texts) keeps its targets and everything the fit made of them. The parse is kept under
/// `kept.key` (`read_key`), what its reader reads it back by.
fn keep(kept: crate::Keep<'_>, sha256: &str, measured: &Measured, table: &LineTable, views: &[LineView], parse: &[u8]) -> std::io::Result<()> {
    let folder = kept.folder;
    use std::hash::{Hash, Hasher};
    let note_numbers: Vec<i64> = views.iter().zip(texts).map(|(view, text)| reader::note_number(view, text).map_or(-1, i64::from)).collect();
    // What the fit reads, as arrays, each once and in the form the reader reads them. What DOC reads of the lines around
    // a line, of a region's lines, of every two lines or regions and of a tree's nodes it makes from these (its context
    // graph, the fit's step), so nothing here repeats a line.
    let arrays = inputs.tensors();
    let mut record = serde_json::json!({
        "sha256": sha256, "ids": ids, "lines": ids.len(), "pages": inputs.pages, "references": &table.references, "ranks": ranks,
        "note_numbers": note_numbers,
    });
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    arrays.iter().for_each(|t| { t.name.hash(&mut hasher); t.bytes.hash(&mut hasher); });
    serde_json::to_vec(&record)?.hash(&mut hasher);
    texts.hash(&mut hasher);
    let read = format!("{:016x}", hasher.finish());
    let mut entry = Entry::read(folder, sha256).unwrap_or_default();
    if entry.record["parse_hash"] == read.as_str() {
        // The same reading: its record, labels and targets stand; the parse is kept anew (the code that keeps it may have
        // changed what it holds, never what it read).
        entry.set_bytes("parse", parse);
        entry.record["read_key"] = serde_json::Value::from(kept.key);
        return entry.write(folder, sha256);
    }
    entry.set_part("targets", Vec::new());
        entry.set_part("targets", made);
        record["summary"] = summary;
    }
    entry.set_part("inputs", arrays);
    entry.set_bytes("parse", parse);
    record["parse_hash"] = serde_json::Value::from(read);
    record["read_key"] = serde_json::Value::from(kept.key);
    entry.record = record;
    entry.write(folder, sha256)
}
