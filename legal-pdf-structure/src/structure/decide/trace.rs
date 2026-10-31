//! naming a folder, each document's `<source sha256>.trace.json.gz` there holds each line's id and
//! page, what each stage read of it (the evidence, fences and runs, the notes, the decision), and
//! each weighed choice with the evidence it weighed (`ResidualRecord`). The parse is the same with a
//! trace or without one.

use super::*;

/// The folder traces are written to, once read from the environment.
pub(crate) fn trace_folder() -> Option<&'static std::path::Path> {
    static FOLDER: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
}

/// One residual candidate as the residual weighed it: its lines (slots), its reading context and look
/// (an index among the context's looks), the indicators its own log-odds sum (`OWN`, in order), the
/// measures they were read from, the vetoes that bar it (`VETO_*`), its look's signs (`LOOK`, in
/// order) and members, and the scores and outcome.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct ResidualRecord {
    pub(crate) lines: Vec<u32>,
    pub(crate) context: u32,
    pub(crate) look: u32,
    pub(crate) terms: [bool; OWN.len()],
    pub(crate) alone: bool,
    pub(crate) above: f64,
    pub(crate) below: Option<f64>,
    pub(crate) words: u32,
    pub(crate) caps: bool,
    pub(crate) body: bool,
    pub(crate) larger: bool,
    pub(crate) numbered: bool,
    pub(crate) vetoes: u16,
    pub(crate) signs: [bool; LOOK.len()],
    pub(crate) members: u32,
    pub(crate) own: f64,
    pub(crate) score: f64,
    pub(crate) heading: bool,
}

/// A testimony's line, or a transcript's on a page of speakers' turns or a turn or event itself.
pub(crate) const VETO_TESTIMONY: u16 = 1;
/// A marker alone whose text goes on into the next line, or ends a sentence.
pub(crate) const VETO_RUNS_ON: u16 = 1 << 1;
/// An editorial line (`numbered_paragraphs::editorial_line`).
pub(crate) const VETO_EDITORIAL: u16 = 1 << 2;
/// Ending on a period, comma or semicolon.
pub(crate) const VETO_ENDS: u16 = 1 << 3;
/// A label (`rules::label`) or a date alone.
pub(crate) const VETO_LABEL: u16 = 1 << 4;
/// Over twenty words.
pub(crate) const VETO_WORDS: u16 = 1 << 5;
/// Tagged a heading by its source, but no numbered one, of several lines, in the body's type in
/// capitals, or not larger with more space under it than over it.
pub(crate) const VETO_TAGGED: u16 = 1 << 6;

#[derive(serde::Serialize)]
struct NotesTrace<'a> {
    note: &'a [Option<NoteKind>],
    paragraph_label: &'a [bool],
    suppressed: &'a [bool],
    running_head: &'a [bool],
    heading: &'a [bool],
}

#[derive(serde::Serialize)]
struct DecisionTrace<'a> {
    role: &'a [Role],
    rule: &'a [Rule],
    unit: &'a [Option<Opening>],
    joined: &'a [bool],
    given: &'a [u8],
    level: &'a [u8],
    anchor: &'a [u32],
}

#[derive(serde::Serialize)]
struct Trace<'a> {
    source_sha256: &'a str,
    ids: Vec<&'a str>,
    pages: Vec<u32>,
    evidence: &'a Evidence,
    fences: &'a Fences,
    runs: &'a Runs,
    notes: NotesTrace<'a>,
    decision: DecisionTrace<'a>,
    residual: &'a [ResidualRecord],
}

