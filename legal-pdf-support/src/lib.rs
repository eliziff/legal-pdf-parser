pub use legal_pdf_core::profile;
mod projection;

pub use projection::{
    brief_occurrence_pages, BriefOccurrence, BriefUnit, PassageGeometry, PassageLine, PassageTarget, PlacedPassage, PdfDocument, PdfLookupPage,
    PdfLookupRequest, PdfLookupStatus, PdfLookupUnit, PdfStatus, PdfStructureLookup, PdfSummary, PrintedParagraph,
};
