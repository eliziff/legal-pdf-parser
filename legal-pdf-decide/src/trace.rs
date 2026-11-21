//! Reasons a proposed section marker was rejected.

/// A testimony's line, or a transcript's on a page of speakers' turns or a turn or event itself.
pub const VETO_TESTIMONY: u16 = 1;
/// A marker alone whose text goes on into the next line, or ends a sentence.
pub const VETO_RUNS_ON: u16 = 1 << 1;
/// An editorial line (`numbered_paragraphs::editorial_line`).
pub const VETO_EDITORIAL: u16 = 1 << 2;
/// Ending on a period, comma or semicolon.
pub const VETO_ENDS: u16 = 1 << 3;
/// A label (`rules::label`) or a date alone.
pub const VETO_LABEL: u16 = 1 << 4;
/// Over twenty words.
pub const VETO_WORDS: u16 = 1 << 5;
/// Tagged a heading by its source, but no numbered one, of several lines, in the body's type in
/// capitals, or not larger with more space under it than over it.
pub const VETO_TAGGED: u16 = 1 << 6;
/// (TEMP lever "residual-fragment".) No heading's words: a lone enumerator ("4°", "(7.)") or a scan layer's glyphs
/// ("©", "eee", "otc").
pub const VETO_FRAGMENT: u16 = 1 << 7;
