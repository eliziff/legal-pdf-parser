//! Reasons a proposed section marker was rejected.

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
