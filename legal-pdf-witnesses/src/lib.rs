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
mod model;
mod numbering;
mod outline;
mod profile;
mod scopes;
mod spans;
mod witness;

pub use compositions::{compositions, compositions_sha256, Compositions, Decision};
pub use model::{parent_model, span_model};
pub use outline::{
};
pub use witness::{bind_source_fragments, source_witnesses, witnesses, Context, Row, Table, NAMES};



pub use scopes::{
};

mod membership;
