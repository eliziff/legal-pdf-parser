//! The transition parser: one pass over a document's lines in reading order, each line making one
//! move (`machine::Move`) against what is open (`machine::State`), so that every competing reading of
//! a line meets in one decision, scored on the line's evidence and the state together. Nothing is
//! claimed first and given back later.
//!
//! region-and-opening class's log-probability on the line's evidence alone (`lines::LineTable`), read once
//! per line; and the ranker's correction, how the move fits the state, fitted from the local score as its
//! base. A move's score is the two summed. Every move competes but one the local scores hold all but
//! impossible and the state does not propose (`State::proposed`): no learned cut decides what may be
//! weighed. Tier 1 and tier 2 give the same moves other local scores; the parser stays the same.
//!
//! Tier 0 is its reader with nothing fitted (`tier0`): the rules' readings its candidates, its scorer compiled in, chosen by
//! `Reader::Machine` in the request and reading none of the names below.
//!
//! It runs beside the stage parser while it is fitted and measured. What it reads is one value, `Settings`, handed
//! down from its entry points; `Settings::from_environment` fills that value for the harnesses, and nothing else here
//! reads the environment's LEGALPDF_TRANSITION_ names:
//! - LEGALPDF_TRANSITION_LOCAL, a local forest (multiclass over `Move::class`; the product's, fitted
//!   LEGALPDF_TRANSITION_LOCAL_SCORES, a folder of each document's local probabilities from another
//!   tier's model (`<sha>.local.f32`, a line's `CLASSES` in reading order), or LEGALPDF_TRANSITION_ENCODER,
//!   a folder holding tier 1's or tier 2's document encoder (`encoder`), run in the engine;
//!   what the decoding and the moves can hold; LEGALPDF_TRANSITION_DOC_ORDER=on, the reading's order read off the
//!   successor head; LEGALPDF_TRANSITION_DOC_TIMES, each document's stages' times;
//! - LEGALPDF_TRANSITION_GRAMMAR, the grammar tables counted over legal text (`grammar`);
//! - LEGALPDF_TRANSITION_CONFUSIONS, how recognition misreads the characters of a line's opening marker,
//!   read too as each misreading would have it;
//!   read: the ranker's fit draws no more than a quarter of a round's lines);
//! - The parse's output is tier 0's (`tier0::output`) whatever the tier: LEGALPDF_TRANSITION_DOC has DOC score its moves.

use legal_pdf_core::model::{Page, PdfOutlineEntry};
use legal_pdf_decide::{Decision, Notes};
use legal_pdf_fences::Fences;
use legal_pdf_structure_model::evidence::WORD_SPEAKER;
use legal_pdf_structure_model::{Evidence, Slot, Slots};
use std::{collections::{HashMap, HashSet}, path::{Path, PathBuf}, sync::OnceLock};

pub use legal_pdf_machine::lines::*;
pub use legal_pdf_machine::machine::*;
mod trees;
use trees::Forest;
use legal_pdf_emit as emit;
pub use legal_pdf_machine::grammar::{self, Tables};
mod stylesheet;
pub use stylesheet::*;
mod joint;
#[cfg(feature = "encoder")]
#[macro_use]
mod encoder;
mod doc;

/// A class the local scores hold below this probability competes only where the state proposes it: a
/// guard on the parse's cost, not a judgement.
const FLOOR: f64 = 1e-4;
/// The region-and-opening classes.
const CLASSES: usize = 34;
/// A ranked candidate's features: its class's local log-probability and rank, its `CANDIDATE`
/// features, and the line's place, type and marker (`lines::LINE_FEATURES`'s first twenty and its marker's).
pub const RANKED: usize = 2 + CANDIDATES + 40 + 1;
/// The heading levels a local model's level distribution covers (0 unused).
pub const LEVEL_CLASSES: usize = 10;


enum LocalScores {
    One(Forest),
    /// Out of fold: a document read by the forest fitted on every fold but its own (`fold_of`).
    Folds(Vec<Forest>),
    /// Each document's probabilities as another tier's model read them, from this folder.
    Precomputed(PathBuf),
    #[cfg(feature = "encoder")]
    Encoder(encoder::Encoder),
}

pub struct Settings {
    local: Option<LocalScores>,
    labels: Option<PathBuf>,
    #[cfg(feature = "encoder")]
    doc: Option<doc::Reader>,
    grammar: Option<grammar::Grammar>,
    pub confusions: HashMap<char, Vec<(char, f32)>>,
}

/// The harnesses' settings, read once: the entry points' only source of them.
fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(Settings::from_environment)
}

/// What a model read from the environment's settings holds, its error written where it could not be read.
fn loaded<T>(read: Result<T, String>) -> Option<T> {
    read.map_err(|e| eprintln!("transition parser: {e}")).ok()
}

impl Settings {
    /// The settings the LEGALPDF_TRANSITION_ names in the environment give.
    fn from_environment() -> Self {
        let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
        let forest = |path: PathBuf| loaded(Forest::read(&path, ALL, CLASSES));
        let local = match (var("LEGALPDF_TRANSITION_LOCAL"), var("LEGALPDF_TRANSITION_LOCAL_FOLDS")) {
            #[cfg(feature = "encoder")]
            _ if var("LEGALPDF_TRANSITION_ENCODER").is_some() => var("LEGALPDF_TRANSITION_ENCODER").and_then(|dir| loaded(encoder::Encoder::load(&dir))).map(LocalScores::Encoder),
            _ if var("LEGALPDF_TRANSITION_LOCAL_SCORES").is_some() => var("LEGALPDF_TRANSITION_LOCAL_SCORES").map(LocalScores::Precomputed),
            (Some(path), _) => forest(path).map(LocalScores::One),
            (None, Some(folder)) => Some((0..).map(|k| folder.join(format!("fold{k}.txt"))).take_while(|path| path.exists()).filter_map(forest).collect::<Vec<Forest>>())
                .filter(|folds| !folds.is_empty()).map(LocalScores::Folds),
            (None, None) => None,
        };
        Settings {
            local,
            #[cfg(feature = "encoder")]
            doc: var("LEGALPDF_TRANSITION_DOC").and_then(|dir| loaded(doc::Reader::load(&dir, std::env::var("LEGALPDF_TRANSITION_DOC_ORDER").is_ok_and(|v| v == "on"),
                std::env::var_os("LEGALPDF_TRANSITION_DOC_TIMES").is_some()))),
            grammar: var("LEGALPDF_TRANSITION_GRAMMAR").and_then(|path| loaded(grammar::Grammar::read(&path))),
            confusions: var("LEGALPDF_TRANSITION_CONFUSIONS").map(|path| read_confusions(&path)).unwrap_or_default(),
        }
    }
}

/// Whether the transition parser runs on this parse.
/// How recognition misreads the characters of a line's opening marker (LEGALPDF_TRANSITION_CONFUSIONS), for the line
/// table both tiers read; none where it is not given.
pub fn confusions() -> &'static HashMap<char, Vec<(char, f32)>> {
    &settings().confusions
}

pub fn enabled() -> bool {
}

/// Little-endian 32-bit floats, four bytes each.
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




/// A line's local scores: each region-and-opening class's probability, and the classes best first.
pub struct Local {
    probabilities: Vec<f64>,
    ranked: Vec<usize>,
    /// Where the local model says it (tier 1's and tier 2's encoders): each heading level's
    /// probability were the line a heading's opening.
    levels: Option<Vec<f32>>,
}

/// A candidate move's ranked features: its class's local log-probability and rank, its fit to the
/// state, and the line's place, type and marker.
fn ranked_features(state: &State, line: &LineView, row: &[f32], local: &Local, candidate: &Move) -> [f32; RANKED] {
    let mut f = [0f32; RANKED];
    f[0] = local.probabilities[candidate.class()].max(1e-6).ln() as f32;
    f[1] = local.ranked.iter().position(|&c| c == candidate.class()).unwrap_or(CLASSES) as f32;
    f[2..2 + CANDIDATES].copy_from_slice(&state.features(line, candidate));
    f[2 + CANDIDATES..22 + CANDIDATES].copy_from_slice(&row[..20]);
    f[22 + CANDIDATES..42 + CANDIDATES].copy_from_slice(&row[72..92]);
    // The heading's level by the local model's own reading of it.
    f[42 + CANDIDATES] = match &local.levels {
        Some(levels) if candidate.opens && candidate.region == HEADING => levels[usize::from(candidate.level.max(0) as u8).min(LEVEL_CLASSES - 1)].max(1e-6).ln(),
        _ => -99.0,
    };
    f
}

/// The classes a line's candidates come from: every class the local scores hold at `FLOOR` or above,
    let mut classes: Vec<usize> = local.ranked.iter().copied().filter(|&c| local.probabilities[c] >= FLOOR).collect();
    state.proposed(line).into_iter().chain(golden.into_iter().flatten()).for_each(|c| if c < CLASSES && !classes.contains(&c) { classes.push(c); });
    classes
}

/// Each line as the state reads it, in reading order: tier 0's view of it (`tier0_views`, `tier0::line_views`, which
/// reads nothing the walk measures) with what the walk measures.
fn views_of<'a>(s: &'a Settings, pages: &[Page], slots: &Slots, fences: &Fences, table: &'a LineTable, tier0_views: &[LineView<'a>], locals: &[Local], sheet: &Stylesheet) -> Vec<LineView<'a>> {
    let grammar = s.grammar.as_ref();
    // Each look's lines as the local scores read them, before any move.
    let heading = usize::from(HEADING) * 2 + 1;
    let mut looks: HashMap<u32, (f64, usize, usize)> = HashMap::new();
    for (k, local) in locals.iter().enumerate() {
        let (p, entry) = (local.probabilities[heading], looks.entry(table.looks[k]).or_default());
        *entry = (entry.0 + p, entry.1 + 1, entry.2 + usize::from(p > 0.5));
    }
    // The openings the constituents reader names, and each line's place among its page's lines.
    let proposed: HashMap<&str, u8> = fences.starts.iter().map(|start| (start.line_id.as_str(), start.kind_code())).collect();
    let mut on_page: HashMap<usize, u32> = HashMap::new();
    tier0_views.iter().cloned().enumerate().map(|(k, view)| {
        let (sum, lines, likely) = looks[&table.looks[k]];
        let slot = table.order[k];
        let seen = on_page.entry(slots.page(slot)).or_default();
        *seen += 1;
        let text = &slots.line(pages, slot).text;
        let word = grammar::first_word(text, !table.readings[k].is_empty());
        LineView {
            // The source's own document opens on its first line; any later line's opening may open another
            // (a letter mid-page, the next message of an email chain).
            may_start: k > 0,
            start_kind: proposed.get(slots.line(pages, slot).id.as_str()).copied().unwrap_or(0),
            page_place: *seen - 1,
            grammar,
            heading_words: grammar.map_or([0.0; 2], |g| [&g.instruments, &g.others].map(|tables: &Tables| tables.heading_word(&word).unwrap_or(0.0))),
            look_heading: (sum / lines.max(1) as f64) as f32,
            look_heading_lines: (1.0 + likely as f32).ln(),
            template: *sheet.of(k),
            anchor: sheet.anchor[k],
            listed: sheet.listed[k],
            regime: sheet.regime[k],
            title_key: if text.chars().count() <= 160 { legal_pdf_headings::headings::bookmarks::normalize_title(text) } else { String::new() },
            contents_title: sheet.contents_titles[k].clone(),
            left: table.row(k)[feature("x0")],
            ..view
        }
    }).collect()
}

/// The walk, where it is asked for: the moves the DOC tier reads of the document, where its reader is given
/// (LEGALPDF_TRANSITION_DOC), each move's `reading` naming one of the line's readings in tier 0's table (`table`, which
/// the walk measures in a copy of its own: each line's features and t0 row); and what the scorer is fitted on and the
/// (`tier0::output`).
///
/// The walk over tier 0's reading of a document (its notes and decision, read once by `tier0::output`): its lines read
/// (`LineTable`, the decision among their evidence), its stylesheet (`Stylesheet`), and the moves they make in reading
/// order, read twice: a first greedy reading, whose reading of each template the second reads; and, as its environment
#[allow(clippy::too_many_arguments)]
pub fn over_tier0(pages: &[Page], slots: &Slots, evidence: &Evidence, fences: &Fences, geometry: &legal_pdf_decide::Geometry, outline: &[PdfOutlineEntry], sha256: &str,
    notes: &Notes, decision: &Decision, table: &LineTable, tier0_views: &[LineView]) -> Option<Vec<Move>> {
    let s = settings();
    #[cfg(feature = "encoder")]
    let doc = s.doc.is_some();
    #[cfg(not(feature = "encoder"))]
    let doc = false;
    if !doc && !enabled() { return None; }
    let mut table = table.clone();
    table.measure(pages, slots, evidence, fences, geometry, notes, decision);
    // Each line's template, which the local scores and the stylesheet both read.
    let template = template_ids(&table);
    let locals = locals_of(s, pages, slots, &table, &template, sha256);
    let mut sheet = Stylesheet::read(pages, slots, evidence, fences, geometry, outline, &table, template, &locals);
    let moves = parse(s, pages, slots, fences, sha256, &table, tier0_views, &locals, &mut sheet);
    doc.then_some(moves)
}

/// Each line's local scores, read once.
#[cfg_attr(not(feature = "encoder"), allow(unused_variables))]
fn locals_of(s: &Settings, pages: &[Page], slots: &Slots, table: &LineTable, template: &[u32], sha256: &str) -> Vec<Local> {
    let n = table.order.len();
    // Another tier's probabilities, where they cover the document's lines.
    let read = |path: PathBuf, width: usize| -> Option<Vec<f32>> {
        let fits = std::fs::read(&path).ok().map(|bytes| f32s(&bytes)).filter(|values| values.len() == n * width);
        if fits.is_none() { eprintln!("transition parser: no local scores for {} lines at {}", n, path.display()); }
        fits
    };
    let (precomputed, levels): (Option<Vec<f32>>, Option<Vec<f32>>) = match &s.local {
        #[cfg(feature = "encoder")]
        Some(LocalScores::Encoder(model)) => {
            let texts: Vec<&str> = table.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect();
            model.probabilities(table, &texts, template).map_or_else(|e| {
                eprintln!("transition parser {sha256}: {e}");
                (None, None)
            }, |(classes, levels)| (Some(classes), Some(levels)))
        }
        Some(LocalScores::Precomputed(folder)) => (read(folder.join(format!("{sha256}.local.f32")), CLASSES), read(folder.join(format!("{sha256}.levels.f32")), LEVEL_CLASSES)),
        _ => (None, None),
    };
    (0..n).map(|k| {
        let probabilities = match (&s.local, &precomputed) {
            (Some(LocalScores::One(forest)), _) => forest.probabilities(table.row(k)),
            (Some(LocalScores::Folds(folds)), _) => folds[fold_of(sha256, folds.len())].probabilities(table.row(k)),
            (_, Some(precomputed)) => precomputed[k * CLASSES..(k + 1) * CLASSES].iter().map(|&p| f64::from(p)).collect(),
            _ => vec![1.0 / CLASSES as f64; CLASSES],
        };
        let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
        ranked.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
        let levels = levels.as_ref().map(|levels| levels[k * LEVEL_CLASSES..(k + 1) * LEVEL_CLASSES].to_vec());
        Local { probabilities, ranked, levels }
    }).collect()
}



/// counting on nothing. With `record` (the document's sha256 and the share of its lines
/// drawn), each drawn line's candidates as the scorer is fitted on them.
    let mut reading = Reading::default();
    let mut moves = Vec::with_capacity(views.len());
    for k in 0..views.len() {
        let (line, local, state) = (&views[k], &locals[k], &reading.state);
        let features: Vec<[f32; RANKED]> = candidates.iter().map(|m| ranked_features(&state, line, table.row(k), local, m)).collect();
        let choice = best_oracle.unwrap_or_else(|| candidates.iter().position(|m| m.class() == local.ranked[0] && m.reading.is_none() && m.note.is_none() && m.level <= 1
            && !m.resume && !m.starts && (m.depth == 0 || usize::from(m.depth) == state.stack_depth(line, m))).unwrap_or(0));
        if record.is_some_and(|(sha256, share)| drawn(sha256, k, share)) {
            for (c, f) in features.iter().enumerate() {
            }
        }
        reading.step(k, line, &candidates[choice]);
        moves.push(candidates[choice]);
    }
}

/// it takes up another unit), document start, paired reference (a line a note answered), a heading's level step, a
/// marker, the first line of the unit it takes up, a body unit's depth step.
#[derive(Default)]
struct Reading {
    state: State,
    streams: Streams,
    labels: Vec<[i64; 8]>,
    /// The lines whose marks the notes answered: a mark may stand after its note, so its line is labelled at the end.
    paired: Vec<usize>,
}

impl Reading {
    /// The reading over `moves` made elsewhere (DOC's).
    fn over(views: &[LineView], moves: &[Move]) -> Self {
        let mut reading = Self::default();
        for (k, (line, chosen)) in views.iter().zip(moves).enumerate() {
            reading.step(k, line, chosen);
        }
        reading
    }

    /// The reading after line `k` makes `chosen`.
    fn step(&mut self, k: usize, line: &LineView, chosen: &Move) {
        let key = (self.state.ctx(line, chosen.starts), stream_of(chosen.region));
        let stands = self.streams.stands(key, chosen);
        if chosen.region != 0 { self.streams.step(key, chosen.region, stands, k); }
        let made = self.state.apply(line, chosen);
        self.paired.extend(made.paired.into_iter().chain(made.also.into_iter().flatten()).map(|(line, ..)| line as usize));
        let (start, pointer) = match stands {
            Stands::Resumes(first) => (2, first as i64),
            _ => (i64::from(chosen.opens), -1),
        };
        let marked = chosen.opens && chosen.reading.is_some();
        self.labels.push([i64::from(chosen.region), start, i64::from(chosen.starts), 0, made.level_step, i64::from(marked), pointer, made.depth_step]);
    }

    /// Each line's label, its marks' answers set.
    fn labels(mut self) -> Vec<[i64; 8]> {
        for line in self.paired {
            self.labels[line][3] = 1;
        }
        self.labels
    }
}

#[allow(clippy::too_many_arguments)]
fn parse(s: &Settings, pages: &[Page], slots: &Slots, fences: &Fences, sha256: &str, table: &LineTable, tier0_views: &[LineView], locals: &[Local], sheet: &mut Stylesheet) -> Vec<Move> {
    let n = table.order.len();
    let ranks_of = || -> Vec<i64> {
        table.order.iter().map(|&slot| ranks.and_then(|r| r.get(&format!("{}@0", slots.line(pages, slot).id))).copied().unwrap_or(-1)).collect()
    };
    let ids: Vec<String> = table.order.iter().map(|&slot| slots.line(pages, slot).id.clone()).collect();
    let place: HashMap<&str, i64> = ids.iter().enumerate().map(|(k, id)| (id.as_str(), k as i64)).collect();
        if row[6] >= 0 {
            row[6] = pieces.and_then(|pieces| pieces.get(row[6] as usize)).and_then(|piece| place.get(piece.split('@').next().unwrap_or(piece))).copied().unwrap_or(-1);
        }
        row
    }).collect();
    let views = views_of(s, pages, slots, fences, table, tier0_views, locals, sheet);
    let texts: Vec<&str> = table.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect();
    let line_pages: Vec<usize> = table.order.iter().map(|&slot| slots.page(slot)).collect();
    // Detect-Order-Construct's reading, where its stages are given.
    #[cfg(feature = "encoder")]
    let read = read.or_else(|| s.doc.as_ref().and_then(|reader| {
        reader.read(table, &views, &texts, &line_pages, &doc::Style::of(sheet, table)).map_err(|error| eprintln!("transition parser DOC {sha256}: {error}")).ok()
    }));
    if let Some(moves) = read {
        if s.labels.is_some() {
        }
        return moves;
    }
    // templates); each template then carries how it read.
    sheet.read_back(&walk(table, &views, locals, None, None).0);
    let views = views_of(s, pages, slots, fences, table, tier0_views, locals, sheet);
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(folder)?;
            let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            std::fs::write(folder.join(format!("{sha256}.lines.f32")), bytes(&table.features))?;
            let meta = serde_json::json!({
                "sha256": sha256, "ids": ids, "lines": n, "line_width": ALL, "move_width": RANKED,
                "texts": texts, "looks": &table.looks, "pages": line_pages, "references": &table.references, "ranks": ranks_of(), "templates": &sheet.template,
                "template_rows": joint::template_rows(sheet, table), "held": joint::held_templates(sheet),
                "openers": (0..n).map(|k| opener(table, k)).collect::<Vec<_>>(), "anchors": &sheet.anchor, "t0": &table.t0,
                "note_numbers": (0..n).map(|k| doc::note_number(&views[k], texts[k]).map_or(-1, i64::from)).collect::<Vec<_>>(),
                "regions": REGIONS, "line_features": LINE_FEATURES, "candidate_features": CANDIDATE,
                "chosen": moves.iter().map(Move::class).collect::<Vec<_>>(),
            });
            std::fs::write(folder.join(format!("{sha256}.json")), serde_json::to_vec(&meta)?)
        };
    }
    moves
}


/// Which of `folds` folds a source falls in: the CRC-32 of its sha256 (zlib's), modulo `folds`.
fn fold_of(sha256: &str, folds: usize) -> usize {
    let mut crc = 0xffff_ffffu32;
    for byte in sha256.bytes() {
        crc ^= u32::from(byte);
        (0..8).for_each(|_| crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 });
    }
    (!crc as usize) % folds.max(1)
}
