//! The scorer's frame: source lines, reading order, blocks over exact source spans, annotations
//! lines and units; a parser structure through the composition the apps read.
use crate::{FrameAnnotation, FrameBlock, FrameLine, FrameLink, FrameLinks, SourceSpan};
use legal_structure_model::DocumentStructure;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub struct Line {
    pub id: String,
    pub page: usize,
    pub text: Vec<char>,
    pub spatial: (usize, f64, f64),
}

pub struct State {
    pub lines: Vec<Line>,
    pub index: HashMap<String, usize>,
    pub reading_order: Vec<usize>,
    /// columns share source lines, so reading order is finer than line order. A parser's state
    /// has none and reads in line order.
    pub span_rank: HashMap<(usize, usize), usize>,
    pub groups: Vec<FrameBlock>,
    pub annotations: Vec<FrameAnnotation>,
    pub continuations: FrameLinks,
}

impl State {
    pub fn line(&self, id: &str) -> &Line {
        &self.lines[self.index[id]]
    }

    pub fn composition_lines(&self) -> Vec<FrameLine> {
        let line = |line: &Line| FrameLine { id: line.id.clone(), text: line.text.iter().collect(), page: line.page, evidence: BTreeMap::new() };
        self.lines.iter().map(line).collect()
    }

    pub fn order_ids(&self) -> Vec<String> {
        self.reading_order.iter().map(|&n| self.lines[n].id.clone()).collect()
    }
}

pub fn anchor(span: &SourceSpan) -> String {
    format!("{}@{}", span.line_id, span.start)
}

/// A block's identity: its declared id, or its first span.
pub fn block_id(block: &FrameBlock) -> String {
    if !block.id.is_empty() {
        return block.id.clone();
    }
    block.spans.first().map_or_else(|| format!("{}@0", block.line_ids[0]), anchor)
}

fn unique_ids(spans: &[SourceSpan]) -> Vec<String> {
    let mut seen = HashSet::new();
    spans.iter().filter(|s| seen.insert(s.line_id.clone())).map(|s| s.line_id.clone()).collect()
}

fn link(next: String, separator: Option<&str>, kind: &str) -> FrameLink {
    FrameLink { next, separator: separator.map(str::to_owned), attributes: BTreeMap::from([("kind".to_owned(), json!(kind))]) }
}

/// Each part's first span linked to the next part's as `kind` goes on (with a space), and as a list
/// goes on where the unit is a list's item.
fn link_parts(continuations: &mut FrameLinks, heads: &[String], kind: &str, list: bool) {
    for pair in heads.windows(2) {
        continuations.entry(kind.into()).or_default().insert(pair[0].clone(), link(pair[1].clone(), Some(" "), kind));
        if list {
            continuations.entry("list".into()).or_default().insert(pair[0].clone(), link(pair[1].clone(), None, "list"));
        }
    }
}

/// How many of the reading positions before each some unit holds text on (`held`, by position).
fn held_before(held: &[bool]) -> Vec<usize> {
    let mut before = vec![0usize; held.len() + 1];
    for (p, &h) in held.iter().enumerate() {
        before[p + 1] = before[p] + usize::from(h);
    }
    before
}

fn attributes(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

/// A document's annotation opening at `id` on `line_ids`, of `kind`, under `parent` as its `relationship`.
fn document(id: String, line_ids: Vec<String>, spans: Vec<SourceSpan>, kind: Value, parent: Value, relationship: Value) -> FrameAnnotation {
    let attributes = attributes(json!({"kind": kind, "parent": parent, "relationship": relationship, "title": [], "facets": {}}));
    FrameAnnotation { id, kind: "document".into(), line_ids, spans, attributes }
}

#[derive(Deserialize)]
pub struct Prediction {
    pub schema_version: String,
    pub source_sha256: String,
    #[serde(default)]
    pub parser: Value,
    pub lines: Vec<PredictionLine>,
    pub typed: Vec<Typed>,
    pub units: Vec<Unit>,
    pub notes: Vec<NotePair>,
}

#[derive(Deserialize)]
pub struct PredictionLine {
    pub id: String,
    pub page: usize,
    pub text: String,
    #[serde(default)]
    pub corrected: Option<String>,
}

#[derive(Deserialize)]
pub struct Typed {
    pub region: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub spans: Vec<SourceSpan>,
    #[serde(default)]
    pub markers: Vec<Vec<SourceSpan>>,
    #[serde(default)]
    pub references: Vec<Reference>,
    #[serde(default)]
    pub cells: Option<Vec<Vec<SourceSpan>>>,
    /// A transcript line number printed on the line it numbers, which the extraction read into it.
    #[serde(default)]
    pub line_number: Vec<SourceSpan>,
    /// The label that opens a speaker's turn on this line ("Q.", "MR. SMITH:").
    #[serde(default)]
    pub speaker: Vec<SourceSpan>,
}

#[derive(Deserialize)]
pub struct Reference {
    #[serde(default)]
    pub spans: Vec<SourceSpan>,
}

#[derive(Deserialize)]
pub struct Unit {
    pub lines: Vec<usize>,
    /// and the scorer reads none.
    #[serde(default)]
    pub parent: Option<usize>,
    /// A heading's level, as the model gave it: 1 the outermost in its document.
    #[serde(default)]
    pub level: Option<usize>,
    /// A body unit's depth, as the model gave it: 1 directly under the headings, 2 inside a unit
    /// of depth 1; a unit sits inside the nearest unit before it of a smaller depth.
    #[serde(default)]
    pub depth: Option<usize>,
    #[serde(default)]
    pub starts_document: bool,
    /// On a document's first unit, what the document is, as the document pass gave it.
    #[serde(default)]
    pub document_type: Option<String>,
}

/// numbered body unit is by the document's type (a provision in a contract or legislation, a quote
pub fn regions(prediction: &Prediction) -> Vec<&str> {
    prediction.units.iter().map(|unit| prediction.typed[unit.lines[0]].region.as_str()).collect()
}

#[derive(Deserialize)]
pub struct NotePair {
    pub line: usize,
    pub reference: Option<usize>,
    pub note: Option<usize>,
}

/// A numbered unit of the parser's is a list item when the parser located it as one; numbered
/// paragraphs, sections and clauses are not, however the number is written.
pub fn parser_list_item(block: &FrameBlock) -> bool {
    block.attributes.get("locator_kind").and_then(Value::as_str) == Some("list_item")
}


/// The scorer's kinds for typed regions; the rest are running text (block quotes, notes and
/// tables inside their annotations, list items with a list_item locator).
fn kind_of(region: &str) -> &str {
    match region {
        "title" | "heading" | "caption" | "headnote" | "marginal_note" | "furniture" | "page_label" | "line_label" | "contents" => region,
        // A block quotation inside a note is scored as note until the parser tells them apart.
        "note_quote" => "note",
        _ => "text",
    }
}

fn own(region: &str) -> bool {
    matches!(region, "furniture" | "page_label" | "line_label")
}



/// A parser structure in the scorer's frame, through the same composition the apps read.
pub fn parsed(structure: &DocumentStructure) -> Result<State, String> {
    if structure.offset_unit != "utf16" {
        return Err("Expected the native UTF-16 structure contract".into());
    }
    let units: Vec<u16> = structure.text.encode_utf16().collect();
    let slice = |start: usize, end: usize| -> Result<String, String> {
        String::from_utf16(units.get(start..end).ok_or("Invalid native source fragment")?).map_err(|e| e.to_string())
    };
    let mut sources: Vec<(String, String, usize, usize, usize)> = Vec::new();
    if !structure.source_fragments.is_empty() {
        for fragment in &structure.source_fragments {
            let (start, end) = (fragment.range.start, fragment.range.end);
            sources.push((fragment.id.clone(), slice(start, end)?, fragment.page_index + 1, start, end));
        }
    } else {
        for page in structure.nodes.iter().filter(|n| n.kind == legal_structure_model::NodeKind::Page) {
            let (mut start, end) = (page.range.start, page.range.end);
            let content = slice(start, end)?;
            if page.line_ids.is_empty() && content.split('\n').next().unwrap_or("").is_empty() {
                continue;
            }
            let pieces: Vec<&str> = content.split('\n').collect();
            if pieces.len() != page.line_ids.len() {
                return Err("Native page source IDs do not match its text range".into());
            }
            for (id, text) in page.line_ids.iter().zip(pieces) {
                let stop = start + text.encode_utf16().count();
                sources.push((id.clone(), text.to_owned(), page.page_indexes[0] + 1, start, stop));
                start = stop + 1;
            }
        }
    }
    if sources.iter().map(|s| s.0.as_str()).collect::<HashSet<_>>().len() != sources.len() {
        return Err("Duplicate native line ID".into());
    }
    let (mut lines, mut composition) = (Vec::new(), Vec::new());
    for (k, (id, text, page, start, end)) in sources.iter().enumerate() {
        // The parser's reading order is its text order, so the alignment's page-local diff follows it,
        // columns of a two-column page.
        lines.push(Line { id: id.clone(), page: *page, text: text.chars().collect(), spatial: (*page, k as f64, 0.0) });
        let evidence = BTreeMap::from([("range".to_owned(), json!({"start": start, "end": end}))]);
        composition.push(FrameLine { id: id.clone(), text: text.clone(), page: *page, evidence });
    }
    let prepared = crate::parser_frame(crate::ParserFrameRequest { structure: structure.clone(), lines: composition })?;
    let index: HashMap<String, usize> = lines.iter().enumerate().map(|(n, l)| (l.id.clone(), n)).collect();
    let mut groups = prepared.groups;
    // A node that states its region (a tagger's, the transition parser's: its grammar `region:<name>`)
    // is read so; reading list items off the locator (parser_list_item) is for the stage parser's nodes.
    let tagged: HashMap<&str, &str> = structure.nodes.iter().filter_map(|n| region_of(n).map(|region| (n.id.as_str(), region))).collect();
    for group in &mut groups {
        if let Some(region) = group.attributes.get("native_id").and_then(Value::as_str).and_then(|id| tagged.get(id)) {
            group.attributes.insert("region".into(), json!(region));
        }
    }
    // line of another block that comes between, its parts linked as a unit's parts are. The
    // and a continuation; the two say the same.
    let mut continuations = prepared.continuations;
    let members_of = |g: &FrameBlock| -> Vec<SourceSpan> {
        if !g.spans.is_empty() {
            return g.spans.iter().filter(|s| index.contains_key(&s.line_id)).cloned().collect();
        }
        g.line_ids.iter().filter_map(|id| index.get(id).map(|&n| SourceSpan { line_id: id.clone(), start: 0, end: lines[n].text.len() })).collect()
    };
    let mut held = vec![false; lines.len()];
    for s in groups.iter().flat_map(members_of) {
        held[index[&s.line_id]] = true;
    }
    let before = held_before(&held);
    let mut parted = Vec::with_capacity(groups.len());
    for g in groups {
        let mut spans = members_of(&g);
        spans.sort_by_key(|s| (index[&s.line_id], s.start));
        let (mut parts, mut last): (Vec<Vec<SourceSpan>>, Option<usize>) = (Vec::new(), None);
        for s in spans {
            let line = index[&s.line_id];
            if last.is_none_or(|previous| lines[previous].page != lines[line].page || line > previous + 1 && before[line] > before[previous + 1]) {
                parts.push(Vec::new());
            }
            parts.last_mut().expect("part").push(s);
            last = Some(line);
        }
        let kind = match g.kind.as_str() {
            "heading" => "heading",
            "note" => "note",
            "furniture" | "page_label" | "line_label" => "",
            _ => "paragraph",
        };
        if parts.len() <= 1 || kind.is_empty() {
            parted.push(g);
            continue;
        }
        let heads: Vec<String> = parts.iter().map(|p| anchor(&p[0])).collect();
        // A link the block already had onward leaves from its last part.
        for layer in continuations.values_mut() {
            if let Some(onward) = layer.remove(&heads[0]) {
                layer.insert(heads[heads.len() - 1].clone(), onward);
            }
        }
        link_parts(&mut continuations, &heads, kind, parser_list_item(&g));
        for (k, spans) in parts.into_iter().enumerate() {
            let mut part = g.clone();
            // A later part is known by its first span, as the links to it name it.
            if k > 0 {
                part.id = String::new();
                // The block's printed spans (its marker, a turn's speaker, a line's number) are the
                // first part's, read once.
                for key in ["marker", "speaker", "line_number"] {
                    if part.attributes.contains_key(key) {
                        part.attributes.insert(key.into(), json!([]));
                    }
                }
            }
            part.line_ids = unique_ids(&spans);
            part.spans = spans;
            parted.push(part);
        }
    }
    // A PDF parser's constituents are sections under the package's own document.
    let mut annotations = prepared.annotations;
    let root = annotations.iter().find(|a| a.kind == "document").cloned();
    annotations.retain(|a| a.kind != "document");
    if let Some(root) = root {
        let first = root.line_ids[0].clone();
        annotations.push(root);
        // One document opens on a line: a constituent opening where the root or an earlier
        let mut opened: HashSet<String> = HashSet::from([first.clone()]);
        let constituent = |n: &&legal_structure_model::StructureNode| {
            n.kind == legal_structure_model::NodeKind::Section && n.grammar.as_deref().is_some_and(|g| g.starts_with("constituent_")) && !n.line_ids.is_empty()
        };
        for node in structure.nodes.iter().filter(constituent) {
            if !opened.insert(node.line_ids[0].clone()) {
                continue;
            }
            let kind = &node.grammar.as_deref().unwrap()["constituent_".len()..];
            let relationship = match kind {
                "exhibit" => "exhibit",
                "schedule" => "schedule",
                "annex" => "attachment",
                _ => "component",
            };
            annotations.push(document(node.id.clone(), node.line_ids.clone(), Vec::new(), json!(kind), json!(first), json!(relationship)));
        }
    }
    let reading_order = (0..lines.len()).collect();
    Ok(State { lines, index, reading_order, span_rank: HashMap::new(), groups: parted, annotations, continuations })
}

/// The region a node states it reads as, from `grammar: region:<name>` (the transition parser's nodes).
pub fn region_of(node: &legal_structure_model::StructureNode) -> Option<&str> {
    node.grammar.as_deref().and_then(|grammar| grammar.strip_prefix("region:"))
}
