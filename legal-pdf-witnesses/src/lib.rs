//! The structure decisions composed over every line's witnesses.
//!
//! Each counted line (body or heading, outside notes and furniture) gets one witness vector, read
//! against its own page and document: its type (bold, italic, size, a font of its own, an
//! underline), its geometry (height, width, indent, centring, the space around it), its words (its
//! ending, its marker's family, a lead-in before it, a court's name, an address, a party's label,
//! a citation), and its document (the style ladder, the backbone counts, the contents list, the
//! pages set at another width or switching between scan and type, the text repeated page after
//! page), with the readers' verdicts so far (a heading, a quotation, a table cell, a layout title).
//!
//! A decision is a union of conjunctions over these witnesses, one set for typeset lines and one for
//! recognized lines, loaded as data (`LEGALPDF_COMPOSITIONS`, or the compositions shipped in

mod compositions;
mod lexicon;
mod outline;
mod witness;

pub use compositions::{compositions, compositions_sha256, Compositions, Decision};
pub use outline::{assemble_outline, Context as OutlineContext};
pub use witness::{list_lead_in, witnesses, Context, Row, Table, NAMES, PACKAGE_UNITS};

/// What the structure stage read while a `capture` ran: every witness table, by stage, and the
/// outline's own evidence: each bookmarked heading line's parent heading line (`None`: at the top)
/// and each heading line's level on the document's ladder.
#[derive(Default)]
pub struct Captured {
    pub witnesses: Vec<(String, Row)>,
    pub navigation: std::collections::HashMap<String, Option<String>>,
    pub heading_levels: std::collections::HashMap<String, usize>,
}

thread_local! {
    static CAPTURED: std::cell::RefCell<Option<Captured>> = const { std::cell::RefCell::new(None) };
}

/// Run `read`, keeping what the structure stage reads on this thread meanwhile: each line's
pub fn capture<R>(read: impl FnOnce() -> R) -> (R, Captured) {
    CAPTURED.with(|captured| *captured.borrow_mut() = Some(Captured::default()));
    let result = read();
    (result, CAPTURED.with(|captured| captured.borrow_mut().take()).unwrap_or_default())
}

fn keep(add: impl FnOnce(&mut Captured)) {
    CAPTURED.with(|captured| {
        if let Some(captured) = captured.borrow_mut().as_mut() {
            add(captured);
        }
    });
}



