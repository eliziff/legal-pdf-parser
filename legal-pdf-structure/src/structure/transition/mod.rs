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
//! - LEGALPDF_TRANSITION_RANKER, a ranker forest: its score, added to a candidate's local log-probability,
//!   from the candidate's `RANKED` features;
//! - LEGALPDF_TRANSITION_BEAM, how many whole readings a beam keeps (1, greedy, by default);
//! - LEGALPDF_TRANSITION_WHOLE: the document read whole (`whole`): every line's move chosen at once by
//!   its roles, numbers, notes and outline agreeing, in place of the walk; LEGALPDF_TRANSITION_HEADS, the
//!   folder of its learned heads (LEGALPDF_TRANSITION_HEADS_FOLDS, a folder of k fitted out of fold,
//!   what the decoding and the moves can hold; LEGALPDF_TRANSITION_DOC_ORDER=on, the reading's order read off the
//!   successor head; LEGALPDF_TRANSITION_DOC_TIMES, each document's stages' times;
//! - LEGALPDF_TRANSITION_JOINT, `weight,penalty`: the reading the joint stylesheet solve makes (`joint`),
//!   the template prior's term weighted `weight` and a move against its template's role costing
//!   `penalty`; LEGALPDF_TRANSITION_PRIOR, the template prior's forest (none: the roles weighed on the
//!   reading alone);
//! - LEGALPDF_TRANSITION_GRAMMAR, the grammar tables counted over legal text (`grammar`);
//! - LEGALPDF_TRANSITION_CONFUSIONS, how recognition misreads the characters of a line's opening marker,
//!   read too as each misreading would have it;
//!   read: the ranker's fit draws no more than a quarter of a round's lines);
//! - LEGALPDF_TRANSITION_EMIT: the parse's output is the transition parser's structure (`emit`).

use super::*;

mod lines;
pub(crate) use lines::*;
mod machine;
pub(crate) use machine::*;
mod trees;
use trees::Forest;
mod emit;
mod grammar;
pub(crate) use grammar::{Grammar, Tables};
mod stylesheet;
pub(crate) use stylesheet::*;
mod joint;
mod whole;
#[cfg(feature = "encoder")]
mod encoder;
mod doc;
pub(crate) mod tier0;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A class the local scores hold below this probability competes only where the state proposes it: a
/// guard on the parse's cost, not a judgement.
const FLOOR: f64 = 1e-4;
/// The region-and-opening classes.
const CLASSES: usize = 34;
/// The origin the transition parser's nodes name.
pub(crate) const ORIGIN: &str = super::TRANSITION_ORIGIN;
/// A ranked candidate's features: its class's local log-probability and rank, its `CANDIDATE`
/// features, and the line's place, type and marker (`lines::LINE_FEATURES`'s first twenty and its marker's).
pub(crate) const RANKED: usize = 2 + CANDIDATES + 40 + 1;
/// The heading levels a local model's level distribution covers (0 unused).
pub(crate) const LEVEL_CLASSES: usize = 10;


enum LocalScores {
    One(Forest),
    /// Out of fold: a document read by the forest fitted on every fold but its own (`fold_of`).
    Folds(Vec<Forest>),
    /// Each document's probabilities as another tier's model read them, from this folder.
    Precomputed(PathBuf),
    #[cfg(feature = "encoder")]
    Encoder(encoder::Encoder),
}

pub(crate) struct Settings {
    local: Option<LocalScores>,
    ranker: Option<Forest>,
    labels: Option<PathBuf>,
    beam: usize,
    joint: Option<(f64, f64)>,
    whole: bool,
    heads: Option<whole::Heads>,
    heads_folds: Vec<whole::Heads>,
    whole_dump: Option<PathBuf>,
    whole_weights: [f64; whole::WEIGHTS],
    prior: Option<Forest>,
    #[cfg(feature = "encoder")]
    doc: Option<doc::Reader>,
    emit: bool,
    grammar: Option<grammar::Grammar>,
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
        let forest = |path: PathBuf, width: usize, classes: usize| Forest::read(&path, width, classes).map_err(|e| eprintln!("transition parser: {e}")).ok();
        let local = match (var("LEGALPDF_TRANSITION_LOCAL"), var("LEGALPDF_TRANSITION_LOCAL_FOLDS")) {
            #[cfg(feature = "encoder")]
            _ if var("LEGALPDF_TRANSITION_ENCODER").is_some() => var("LEGALPDF_TRANSITION_ENCODER")
                .and_then(|dir| encoder::Encoder::load(&dir).map_err(|e| eprintln!("transition parser: {e}")).ok()).map(LocalScores::Encoder),
            _ if var("LEGALPDF_TRANSITION_LOCAL_SCORES").is_some() => var("LEGALPDF_TRANSITION_LOCAL_SCORES").map(LocalScores::Precomputed),
            (Some(path), _) => forest(path, ALL, CLASSES).map(LocalScores::One),
            (None, Some(folder)) => {
                let folds: Vec<Forest> = (0..).map(|k| folder.join(format!("fold{k}.txt"))).take_while(|path| path.exists())
                    .filter_map(|path| forest(path, ALL, CLASSES)).collect();
                (!folds.is_empty()).then_some(LocalScores::Folds(folds))
            }
            (None, None) => None,
        };
        Settings {
            local,
            ranker: var("LEGALPDF_TRANSITION_RANKER").and_then(|path| forest(path, RANKED, 1)),
            beam: std::env::var("LEGALPDF_TRANSITION_BEAM").ok().and_then(|w| w.parse().ok()).unwrap_or(1),
            joint: std::env::var("LEGALPDF_TRANSITION_JOINT").ok().and_then(|v| {
                let (weight, penalty) = v.split_once(',')?;
                Some((weight.trim().parse().ok()?, penalty.trim().parse().ok()?))
            }),
            whole: std::env::var_os("LEGALPDF_TRANSITION_WHOLE").is_some(),
            heads: var("LEGALPDF_TRANSITION_HEADS").and_then(|dir| whole::Heads::read(&dir).map_err(|e| eprintln!("transition parser: {e}")).ok()),
            heads_folds: var("LEGALPDF_TRANSITION_HEADS_FOLDS").map(|dir| (0..).map(|k| dir.join(format!("fold{k}"))).take_while(|d| d.exists())
                .filter_map(|d| whole::Heads::read(&d).map_err(|e| eprintln!("transition parser: {e}")).ok()).collect()).unwrap_or_default(),
            whole_weights: var("LEGALPDF_TRANSITION_WHOLE_WEIGHTS").and_then(|path| whole::read_weights(&path).map_err(|e| eprintln!("transition parser: {e}")).ok()).unwrap_or(whole::PRIOR_WEIGHTS),
            prior: var("LEGALPDF_TRANSITION_PRIOR").and_then(|path| forest(path, joint::PRIOR, joint::ROLES)),
            #[cfg(feature = "encoder")]
            doc: var("LEGALPDF_TRANSITION_DOC").and_then(|dir| {
                let reorder = std::env::var("LEGALPDF_TRANSITION_DOC_ORDER").is_ok_and(|v| v == "on");
                let times = std::env::var_os("LEGALPDF_TRANSITION_DOC_TIMES").is_some();
                doc::Reader::load(&dir, reorder, times).map_err(|e| eprintln!("transition parser: {e}")).ok()
            }),
            emit: std::env::var_os("LEGALPDF_TRANSITION_EMIT").is_some(),
            grammar: var("LEGALPDF_TRANSITION_GRAMMAR").and_then(|path| grammar::Grammar::read(&path).map_err(|e| eprintln!("transition parser: {e}")).ok()),
            confusions: var("LEGALPDF_TRANSITION_CONFUSIONS").map(|path| read_confusions(&path)).unwrap_or_default(),
        }
    }
}


/// Whether the transition parser runs on this parse.
pub(crate) fn enabled() -> bool {
    let s = settings();
}

/// Whether the transition parser's reading is the parse's output (LEGALPDF_TRANSITION_EMIT).
pub(crate) fn emitting() -> bool {
    settings().emit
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
pub(crate) struct Local {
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
        regions.iter().map(|&r| r as usize * 2 + usize::from(g[1] == 1)).collect::<Vec<_>>()
    });
    for c in state.proposed(line).into_iter().chain(golden.into_iter().flatten()) {
        if c < CLASSES && !classes.contains(&c) {
            classes.push(c);
        }
    }
    classes
}

/// Each line as the state reads it, in reading order.
fn views_of<'a>(s: &'a Settings, pages: &[Page], slots: &Slots, evidence: &Evidence, fences: &Fences, table: &'a LineTable, locals: &[Local], sheet: &Stylesheet) -> Vec<LineView<'a>> {
    let grammar = s.grammar.as_ref();
    // Each look's lines as the local scores read them, before any move.
    let heading = usize::from(HEADING) * 2 + 1;
    let mut looks: HashMap<u32, (f64, usize, usize)> = HashMap::new();
    for (k, local) in locals.iter().enumerate() {
        let entry = looks.entry(table.looks[k]).or_default();
        entry.0 += local.probabilities[heading];
        entry.1 += 1;
        entry.2 += usize::from(local.probabilities[heading] > 0.5);
    }
    // The openings the constituents reader names, and each line's place among its page's lines.
    let proposed: HashMap<&str, u8> = fences.starts.iter().map(|start| (start.line_id.as_str(), start.kind_code())).collect();
    let mut on_page: HashMap<usize, u32> = HashMap::new();
    (0..table.order.len()).map(|k| {
        let (sum, lines, likely) = looks[&table.looks[k]];
        let slot = table.order[k];
        let at = slot.index();
        let page_place = {
            let seen = on_page.entry(slots.page(slot)).or_default();
            *seen += 1;
            *seen - 1
        };
        let start_kind = proposed.get(slots.line(pages, slot).id.as_str()).copied().unwrap_or(0);
        LineView {
            translation: fences.translation[at],
            // The source's own document opens on its first line; any later line's opening may open another
            // (a letter mid-page, the next message of an email chain).
            may_start: k > 0,
            start_kind,
            page_place,
            readings: &table.readings[k],
            label: evidence.label[at].map(|l| l.value),
            line_number: slots.line(pages, slot).text.trim().parse::<u32>().ok().filter(|_| evidence.line_number[at]),
            look: table.looks[k],
            references: &table.references[k],
            place: k as u32,
            grammar,
            heading_words: {
                let word = grammar::first_word(&slots.line(pages, slot).text, !table.readings[k].is_empty());
                let odds = |tables: &Tables| tables.heading_word(&word).unwrap_or(0.0);
                grammar.map_or([0.0; 2], |g| [odds(&g.instruments), odds(&g.others)])
            },
            operative: evidence.operative,
            look_heading: (sum / lines.max(1) as f64) as f32,
            look_heading_lines: (1.0 + likely as f32).ln(),
            template: *sheet.of(k),
            anchor: sheet.anchor[k],
            listed: sheet.listed[k],
            regime: sheet.regime[k],
            title_key: {
                let text = &slots.line(pages, slot).text;
                if text.chars().count() <= 160 { crate::structure::headings::bookmarks::normalize_title(text) } else { String::new() }
            },
            contents_title: sheet.contents_titles[k].clone(),
            page: slots.page(slot) as u32,
            left: table.row(k)[LINE_FEATURES.iter().position(|n| *n == "x0").unwrap_or(0)],
            margin: table.margins.get(&k).and_then(|&margin| Some((margin as u32, table.readings[margin].first()?))),
            count: fences.paragraphs.count[at],
        }
    }).collect()
}

/// One document parsed: its lines read (`LineTable`), its stylesheet (`Stylesheet`), and the moves
/// they make in reading order (greedily, or by a beam of whole readings where LEGALPDF_TRANSITION_BEAM
/// says how wide), read twice: a first greedy reading, whose reading of each template the second reads;
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(analysis: &dyn StructureAnalysis, pages: &[Page], slots: &Slots, evidence: &Evidence, fences: &Fences, runs: &Runs, outline: &[PdfOutlineEntry], sha256: &str) -> (LineTable, Vec<Local>, Stylesheet, Vec<Move>) {
    let s = settings();
    let (notes, decision) = tier0::decided(analysis, pages, slots, evidence, fences, runs, outline);
    let table = LineTable::read(pages, slots, evidence, fences, &notes, &decision, &runs.before, &s.confusions);
    let locals = locals_of(s, pages, slots, &table, sha256);
    let mut sheet = Stylesheet::read(pages, slots, evidence, fences, outline, &table, &locals);
    let moves = parse(s, pages, slots, evidence, fences, sha256, &table, &locals, &mut sheet);
    (table, locals, sheet, moves)
}

/// Each line's local scores, read once.
#[cfg_attr(not(feature = "encoder"), allow(unused_variables))]
fn locals_of(s: &Settings, pages: &[Page], slots: &Slots, table: &LineTable, sha256: &str) -> Vec<Local> {
    let n = table.order.len();
    // Another tier's probabilities, where they cover the document's lines.
    let read = |path: PathBuf, width: usize| -> Option<Vec<f32>> {
        let values = std::fs::read(&path).ok().map(|bytes| bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<f32>>());
        let fits = values.filter(|values| values.len() == n * width);
        if fits.is_none() {
            eprintln!("transition parser: no local scores for {} lines at {}", n, path.display());
        }
        fits
    };
    let (precomputed, levels): (Option<Vec<f32>>, Option<Vec<f32>>) = match &s.local {
        #[cfg(feature = "encoder")]
        Some(LocalScores::Encoder(model)) => {
            let texts: Vec<&str> = table.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect();
            match model.probabilities(table, &texts) {
                Ok((classes, levels)) => (Some(classes), Some(levels)),
                Err(e) => {
                    eprintln!("transition parser {sha256}: {e}");
                    (None, None)
                }
            }
        }
        Some(LocalScores::Precomputed(folder)) => (read(folder.join(format!("{sha256}.local.f32")), CLASSES), read(folder.join(format!("{sha256}.levels.f32")), LEVEL_CLASSES)),
        _ => (None, None),
    };
    let probabilities = |k: usize, row: &[f32]| -> Vec<f64> {
        match &s.local {
            Some(LocalScores::One(forest)) => forest.probabilities(row),
            Some(LocalScores::Folds(folds)) => folds[fold_of(sha256, folds.len())].probabilities(row),
            _ if precomputed.is_some() => {
                precomputed.as_ref().unwrap()[k * CLASSES..(k + 1) * CLASSES].iter().map(|&p| f64::from(p)).collect()
            }
            _ => vec![1.0 / CLASSES as f64; CLASSES],
        }
    };
    (0..n).map(|k| {
        let probabilities = probabilities(k, table.row(k));
        let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
        ranked.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
        let levels = levels.as_ref().map(|levels| levels[k * LEVEL_CLASSES..(k + 1) * LEVEL_CLASSES].to_vec());
        Local { probabilities, ranked, levels }
    }).collect()
}



/// counting on nothing. With `record` (the document's sha256 and the share of its lines
/// drawn), each drawn line's candidates as the scorer is fitted on them.
    let mut state = State::default();
    let mut moves = Vec::with_capacity(views.len());
    for k in 0..views.len() {
        let (line, local) = (&views[k], &locals[k]);
        let features: Vec<[f32; RANKED]> = candidates.iter().map(|m| ranked_features(&state, line, table.row(k), local, m)).collect();
        let choice = match &s.ranker {
            Some(ranker) => {
                let scores: Vec<f64> = features.iter().map(|f| move_score(ranker, f)).collect();
                (0..candidates.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a))).unwrap_or(0)
            }
            None => best_oracle.unwrap_or_else(|| {
                candidates.iter().position(|m| m.class() == local.ranked[0] && m.reading.is_none() && m.note.is_none() && m.level <= 1 && !m.resume && !m.starts
                    && (m.depth == 0 || usize::from(m.depth) == state.stack_depth(line, m))).unwrap_or(0)
            }),
        };
        if record.is_some_and(|(sha256, share)| drawn(sha256, k, share)) {
            for (c, f) in features.iter().enumerate() {
            }
        }
        state.apply(line, &candidates[choice]);
        moves.push(candidates[choice]);
    }
}


#[allow(clippy::too_many_arguments)]
fn parse(s: &Settings, pages: &[Page], slots: &Slots, evidence: &Evidence, fences: &Fences, sha256: &str, table: &LineTable, locals: &[Local], sheet: &mut Stylesheet) -> Vec<Move> {
    let n = table.order.len();
    let ranks_of = || -> Vec<i64> { ids_ranks(s, sha256, &table.order, pages, slots) };
    let ids: Vec<String> = table.order.iter().map(|&slot| slots.line(pages, slot).id.clone()).collect();
    let place: HashMap<&str, i64> = ids.iter().enumerate().map(|(k, id)| (id.as_str(), k as i64)).collect();
        if row[6] >= 0 {
            row[6] = pieces.and_then(|pieces| pieces.get(row[6] as usize)).and_then(|piece| place.get(piece.split('@').next().unwrap_or(piece))).copied().unwrap_or(-1);
        }
        row
    }).collect();
    let views = views_of(s, pages, slots, evidence, fences, table, locals, sheet);
    let texts: Vec<&str> = table.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect();
    let line_pages: Vec<usize> = table.order.iter().map(|&slot| slots.page(slot)).collect();
        return moves;
    }
    // Detect-Order-Construct's reading, where its stages are given.
    #[cfg(feature = "encoder")]
    if let Some(reader) = &s.doc {
        match reader.read(table, &views, &texts, &line_pages, &doc::Style::of(sheet, table)) {
            Ok(moves) => {
                return moves;
            }
            Err(error) => eprintln!("transition parser DOC {sha256}: {error}"),
        }
    }
    // The document read whole: every line's move chosen at once from the evidence alone, no first reading.
    if s.whole {
        let heads = if s.heads_folds.is_empty() { s.heads.as_ref() } else { Some(&s.heads_folds[fold_of(sha256, s.heads_folds.len())]) };
        return moves;
    }
    // templates); each template then carries how it read.
    let first = walk(s, table, &views, locals, None, None).0;
    sheet.read_back(&first);
    let views = views_of(s, pages, slots, evidence, fences, table, locals, sheet);
    let moves = match (&s.ranker, s.beam) {
            let (weight, penalty) = s.joint.unwrap_or_default();
            joint::solve(ranker, s.prior.as_ref(), weight, penalty, table, &views, locals, sheet)
        }
        _ => {
                let write = || -> std::io::Result<()> {
                    std::fs::create_dir_all(folder)?;
                    let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                    std::fs::write(folder.join(format!("{sha256}.lines.f32")), bytes(&table.features))?;
                    std::fs::write(folder.join(format!("{sha256}.moves.f32")), bytes(&move_rows))?;
                    let meta = serde_json::json!({
                        "sha256": sha256, "ids": ids, "lines": n, "line_width": ALL, "move_width": RANKED,
                        "texts": table.order.iter().map(|&slot| slots.line(pages, slot).text.as_str()).collect::<Vec<_>>(),
                        "looks": &table.looks,
                        "pages": table.order.iter().map(|&slot| slots.page(slot)).collect::<Vec<_>>(),
                        "references": &table.references,
                        "ranks": ranks_of(),
                        "templates": &sheet.template,
                        "template_rows": joint::template_rows(sheet, table), "held": joint::held_templates(sheet),
                        "openers": (0..n).map(|k| opener(table, k)).collect::<Vec<_>>(),
                        "anchors": &sheet.anchor,
                        "t0": &table.t0,
                        "note_numbers": (0..n).map(|k| doc::note_number(&views[k], &slots.line(pages, table.order[k]).text).map_or(-1, i64::from)).collect::<Vec<_>>(),
                        "regions": REGIONS, "line_features": LINE_FEATURES, "candidate_features": CANDIDATE,
                        "chosen": moves.iter().map(Move::class).collect::<Vec<_>>(),
                    });
                    std::fs::write(folder.join(format!("{sha256}.json")), serde_json::to_vec(&meta)?)
                };
                if let Err(error) = write() {
                }
            }
            moves
        }
    };
    moves
}


/// The document's structure as the transition parser reads it, its reading through `emit`: what
/// `derive` gives consumers in place of the stage parser's where LEGALPDF_TRANSITION_EMIT is set.
pub(crate) fn output(analysis: &dyn StructureAnalysis, pages: &mut [Page], slots: &Slots, evidence: &Evidence, fences: &Fences, runs: &Runs, outline: &[PdfOutlineEntry], identity: &StructureIdentity) -> Result<StructureOutput> {
    let (table, locals, sheet, moves) = run(analysis, pages, slots, evidence, fences, runs, outline, &identity.source_sha256);
    let views = views_of(settings(), pages, slots, evidence, fences, &table, &locals, &sheet);
    let (structure_graph, paragraphs, footnotes) = emit::structure_graph(pages, slots, evidence, fences, &table, &views, &moves, identity, None)?;
    Ok(StructureOutput { paragraphs, footnotes, diagnostics: Vec::new(), structure_graph, heading_sources: HashMap::new() })
}

/// The best whole reading a beam of `width` keeps: every reading kept extended by each of the line's
/// candidates, scored by the ranker's log-probability of the candidate among the line's (its scores
/// softmaxed per line) summed over the reading; the best `width` go on.
fn beam(ranker: &Forest, width: usize, table: &LineTable, views: &[LineView], locals: &[Local]) -> Vec<Move> {
    // Each move made, with the move before it on its reading.
    let mut made: Vec<(Option<usize>, Move)> = Vec::new();
    let mut readings: Vec<(State, f64, Option<usize>)> = vec![(State::default(), 0.0, None)];
    for k in 0..views.len() {
        let (line, local) = (&views[k], &locals[k]);
        let mut extended: Vec<(usize, Move, f64)> = Vec::new();
        for (r, (state, score, _)) in readings.iter().enumerate() {
            let candidates = state.candidates(line, &classes_of(state, line, local, None));
            let scores: Vec<f64> = candidates.iter().map(|m| move_score(ranker, &ranked_features(state, line, table.row(k), local, m))).collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let total: f64 = scores.iter().map(|x| (x - top).exp()).sum();
            for (m, x) in candidates.into_iter().zip(scores) {
                extended.push((r, m, score + (x - top) - total.ln()));
            }
        }
        extended.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        extended.truncate(width);
        readings = extended.into_iter().map(|(r, m, score)| {
            let mut state = readings[r].0.clone();
            state.apply(line, &m);
            made.push((readings[r].2, m));
            (state, score, Some(made.len() - 1))
        }).collect();
    }
    let mut moves = Vec::with_capacity(views.len());
    let mut at = readings.first().and_then(|r| r.2);
    while let Some(k) = at {
        moves.push(made[k].1);
        at = made[k].0;
    }
    moves.reverse();
    moves
}


/// A candidate's score: its class's local log-probability, and the ranker's correction for its fit to the
/// state (fitted from the local score as its base).
fn move_score(ranker: &Forest, features: &[f32; RANKED]) -> f64 {
    f64::from(features[0]) + ranker.scores(features)[0]
}

/// Which of `folds` folds a source falls in: the CRC-32 of its sha256 (zlib's), modulo `folds`.
fn fold_of(sha256: &str, folds: usize) -> usize {
    let mut crc = 0xffff_ffffu32;
    for byte in sha256.bytes() {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    (!crc as usize) % folds.max(1)
}
