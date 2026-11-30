//! Detect-Order-Construct (Wang et al., Pattern Recognition 2024) in the engine: the stages `docparse.py`
//! fits on the gold and exports (`doc.safetensors`: pruned Unigram vocabulary, 4-bit text embeddings, row-wise
//! INT8 neural weights, and `config` metadata), and the paper's decoding of what they score into the parser's moves:
//! - Detect, a page at a time, its lines' states then given their templates' across the document (the parser's
//!   stylesheet, `stylesheet`: each template a node of its measured row and its lines' states) and each line its
//!   outline anchor (the level the bookmarks name it at): each line's role, its successor
//!   and predecessor among its page's lines, and
//!   two flags (a unit opening on its printed marker, a line opening a constituent document); the page's
//!   lines grouped into regions by union-find over the links both heads choose (or the successor's sure
//!   ones, over a half), none into a line whose role opens a unit; each region's role its lines' plurality;
//! - Order, over the document's regions (rotary positions over the parser's order; each pair of regions within a
//!   page of each other scored on their places too: their boxes, pages, distance in order, roles, and whether a
//!   note's number is a mark the other sets): the region a unit goes on in (a paragraph past a page or a
//!   quotation), and a note's region the region holding its reference mark; the lines are read in the parser's
//!   order (the successor head's reading of another was never written: it is not read);
//! - Construct, over the headings that open a unit and over the body's: each node's parent and left sibling
//!   among the nodes before it, the tree built by the paper's Algorithm 1 (each node the right-most child of
//!   the node on the tree's right-most path whose parent score times its child's sibling score is greatest),
//!   a constituent document's start emptying it; a heading's level, or a body unit's depth, its parent's and
//!   its gap (how many levels under its parent it stands: the print may skip one).
//!
//! The decoding after the heads is the oracle's too (LEGALPDF_DOC_ORACLE, the gold given): the
//! heads' answers read off the gold, so that what it grades below the gold's own is what the decoding and
//! the moves cannot hold, not what the heads miss.
//!
//! A line's text is the text model's reading of it as Model2Vec reads one: its tokens (no special ones, the
//! unknown token left out) averaged and scaled to unit length.

#[cfg(feature = "encoder")]
use crate::model::machine::lines::SHAPE;
#[cfg(feature = "encoder")]
use crate::model::machine::lines::T0;
use crate::model::machine::lines::marker_family;
use crate::model::machine::lines::WIDTH;
use crate::model::machine::lines::Measures;
use crate::model::machine::lines::LineTable;
use super::*;

/// The regions whose units take a depth in the body's tree (`docparse.BODY`): all that the gold's depth steps chain
/// over (`RANKED_BODY`).
const BODY: [u8; 7] = RANKED_BODY;
/// A heading's or body unit's gap under its parent is one of 1..=GAPS levels.
#[cfg(feature = "encoder")]
pub const GAPS: usize = 4;

/// What the line heads say, as the decoding reads it: each line's role (`region * 2 + opens`), whether it
/// opens a unit on its printed marker, whether it opens a constituent document, and the line it links to as
/// its region's next (itself: none).
struct Lines {
    roles: Vec<usize>,
    marked: Vec<bool>,
    starts: Vec<bool>,
    links: Vec<usize>,
}

/// What the region heads say over the regions read (those of a role): each one's earlier part where it goes
/// on in an earlier region's unit, its level or depth where it opens a heading or a body unit, and a note's
/// region the region holding its mark.
struct Units {
    before: Vec<Option<usize>>,
    level: Vec<usize>,
    note: Vec<Option<usize>>,
}

/// The regions: the lines' groups under their links, each in reading order and the groups by their first
/// lines; each one's role its lines' plurality (the first line's on a tie); the regions read (those of a role),
/// and each read region's first line.
struct Regions {
    lines: Vec<Vec<usize>>,
    roles: Vec<u8>,
    read: Vec<usize>,
    firsts: Vec<usize>,
}

impl Regions {
    fn of(lines: &Lines) -> Self {
        let n = lines.roles.len();
        let strict = |r: u8| !(BODY.contains(&r) && r != TABLE);
        let mut group: Vec<usize> = (0..n).collect();
        for (k, &next) in lines
            .links
            .iter()
            .enumerate()
            .filter(|&(k, &next)| next != k)
        {
            let (rk, rn) = ((lines.roles[k] / 2) as u8, (lines.roles[next] / 2) as u8);
            if rk == 0 || rn == 0 || ((strict(rk) || strict(rn)) && rk != rn) {
                continue;
            }
            let (a, b) = (find(&mut group, k), find(&mut group, next));
            group[a.max(b)] = a.min(b);
        }
        let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
        (0..n).for_each(|k| members.entry(find(&mut group, k)).or_default().push(k));
        let mut regions: Vec<Vec<usize>> = members.into_values().collect();
        regions.sort_by_key(|lines| lines[0]);
        let roles: Vec<u8> = regions
            .iter()
            .map(|members| {
                let counts = members.iter().fold([0usize; 17], |mut counts, &k| {
                    counts[lines.roles[k] / 2] += 1;
                    counts
                });
                (0..17).fold(lines.roles[members[0]] / 2, |best, r| {
                    if counts[r] > counts[best] {
                        r
                    } else {
                        best
                    }
                }) as u8
            })
            .collect();
        let read: Vec<usize> = (0..regions.len()).filter(|&r| roles[r] != 0).collect();
        let firsts = read.iter().map(|&r| regions[r][0]).collect();
        Self {
            lines: regions,
            roles,
            read,
            firsts,
        }
    }

    /// Each region's role its lines' summed type probabilities' likeliest (`type_probs`, 17 a line), not their argmaxes'
    /// plurality (LEGALPDF_DOC_DECODE `vote`); the regions read again (those of a role).
    #[cfg(feature = "encoder")]
    fn vote(&mut self, type_probs: &[f32]) {
        for (members, role) in self.lines.iter().zip(self.roles.iter_mut()) {
            let mut sums = [0f32; 17];
            members
                .iter()
                .for_each(|&k| (0..17).for_each(|r| sums[r] += type_probs[k * 17 + r]));
            let start = usize::from(*role);
            *role =
                (0..17).fold(start, |best, r| if sums[r] > sums[best] { r } else { best }) as u8;
        }
        self.read = (0..self.lines.len())
            .filter(|&r| self.roles[r] != 0)
            .collect();
        self.firsts = self.read.iter().map(|&r| self.lines[r][0]).collect();
    }

    /// A read region's role.
    fn role(&self, i: usize) -> u8 {
        self.roles[self.read[i]]
    }

    /// Each of `n` lines' place among the regions read (`usize::MAX` for a line in none).
    fn of_lines(&self, n: usize) -> Vec<usize> {
        let mut of_line = vec![usize::MAX; n];
        self.read
            .iter()
            .enumerate()
            .for_each(|(i, &r)| self.lines[r].iter().for_each(|&k| of_line[k] = i));
        of_line
    }
}

fn find(group: &mut [usize], k: usize) -> usize {
    let mut root = k;
    while group[root] != root {
        root = group[root];
    }
    let mut at = k;
    while group[at] != root {
        at = std::mem::replace(&mut group[at], root);
    }
    root
}

#[cfg(feature = "encoder")]
fn roman_folio_value(raw: &str) -> Option<i32> {
    let s = raw.trim();
    if s.is_empty() || s.len() > 10 {
        return None;
    }
    let val_of = |b: u8| -> Option<i32> {
        match b.to_ascii_lowercase() {
            b'i' => Some(1),
            b'v' => Some(5),
            b'x' => Some(10),
            b'l' => Some(50),
            b'c' => Some(100),
            b'd' => Some(500),
            b'm' => Some(1000),
            _ => None,
        }
    };
    let bytes = s.as_bytes();
    let mut total = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        let cur = val_of(bytes[i])?;
        if let Some(&nb) = bytes.get(i + 1) {
            let nxt = val_of(nb)?;
            if cur < nxt {
                if !matches!((cur, nxt), (1, 5) | (1, 10) | (10, 50) | (10, 100) | (100, 500) | (100, 1000)) {
                    return None;
                }
                total += nxt - cur;
                i += 2;
                continue;
            }
        }
        total += cur;
        i += 1;
    }
    (1..=400).contains(&total).then_some(total)
}

/// Parse a candidate page-label string into `(family, ordinal, has_explicit_kw)`:
/// family 1 = Arabic page number, 2 = Roman numeral, 3 = prefixed section folio (`A-4`).
#[cfg(feature = "encoder")]
fn parse_folio_candidate(raw: &str) -> Option<(u8, i32, bool)> {
    let t = raw.trim();
    if t.is_empty() || t.chars().count() > 40 || t.contains("...") {
        return None;
    }
    if !t.chars().any(|c| c.is_alphanumeric()) {
        return None;
    }
    let low = t.to_ascii_lowercase();
    let has_page_kw = low
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| matches!(w, "page" | "folio" | "pg"))
        || low.starts_with("p.")
        || low.starts_with("p ");
    let words: Vec<&str> = t.split_whitespace().collect();
    if !has_page_kw && !t.chars().any(|c| c.is_ascii_digit()) && (words.len() >= 4 || t.chars().count() >= 35) {
        return None;
    }
    let parse_token = |tok: &str| -> Option<(u8, i32)> {
        let c = tok.trim_matches(|ch: char| {
            matches!(ch, '[' | ']' | '(' | ')' | '-' | '\u{2013}' | '\u{2014}' | '.' | ',' | ':' | ';')
        });
        if c.is_empty() || c.contains('/') || c.contains('$') {
            return None;
        }
        if c.len() <= 4 && c.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(v) = c.parse::<i32>() {
                if (1..=9999).contains(&v) {
                    return Some((1, v));
                }
            }
        }
        if let Some(v) = roman_folio_value(c) {
            return Some((2, v));
        }
        if let Some((pref, suf)) = c.rsplit_once('-') {
            if !pref.is_empty()
                && pref.len() <= 6
                && pref.chars().all(|ch| ch.is_alphanumeric() || ch == '.')
                && !suf.is_empty()
                && suf.len() <= 4
                && suf.bytes().all(|b| b.is_ascii_digit())
            {
                if let Ok(v) = suf.parse::<i32>() {
                    if (1..=999).contains(&v) {
                        return Some((3, v));
                    }
                }
            }
        }
        None
    };

    if words.len() == 1 {
        if let Some((pref, suf)) = words[0].split_once(':') {
            let p_low = pref.trim().to_ascii_lowercase();
            if matches!(p_low.as_str(), "page" | "pg" | "folio" | "p") {
                if let Some((f, v)) = parse_token(suf) {
                    return Some((f, v, true));
                }
            }
        }
        let explicit_dash = words[0].starts_with(['-', '\u{2013}', '[']) && words[0].ends_with(['-', '\u{2013}', ']']);
        return parse_token(words[0]).map(|(f, v)| (f, v, explicit_dash));
    }
    if has_page_kw && words.len() <= 6 {
        for (idx, w) in words.iter().enumerate() {
            let lw = w.trim_matches(|ch: char| !ch.is_alphanumeric()).to_ascii_lowercase();
            if matches!(lw.as_str(), "page" | "pg" | "folio" | "p") {
                for next_w in &words[idx + 1..] {
                    if next_w.chars().all(|c| !c.is_alphanumeric()) {
                        continue;
                    }
                    if let Some((f, v)) = parse_token(next_w) {
                        return Some((f, v, true));
                    }
                    break;
                }
            }
        }
        if let Some(first_p) = parse_token(words[0]) {
            if words.get(1).is_some_and(|w| w.eq_ignore_ascii_case("of")) {
                return Some((first_p.0, first_p.1, true));
            }
        }
    }
    // Dashed / bracketed spaced forms like "- 5 -", "[ 12 ]", "5 of 20"
    let stripped = t.trim_matches(|ch: char| {
        matches!(ch, '[' | ']' | '(' | ')' | '-' | '\u{2013}' | '\u{2014}' | ' ')
    });
    if !stripped.contains(' ') {
        if let Some((f, v)) = parse_token(stripped) {
            return Some((f, v, true));
        }
    }
    if words.len() == 3 && words[1].eq_ignore_ascii_case("of") {
        if let Some((f, v)) = parse_token(words[0]) {
            if parse_token(words[2]).is_some() {
                return Some((f, v, true));
            }
        }
    }
    None
}

/// Extract UTF-16 `(start, end)` speaker-turn prefix spans when `detect.speaker` flags a line.
/// Falls back beyond `rules::layout::speaker_labels` to quoted/dashed transcript forms
/// (`“ Q.`, `“ Mr. Travis—`), honorific+name+period openings (`Mr. Blank.`, `Dr. C.`), bare `Q`/`A`,
/// and colon prefixes.
#[cfg(feature = "encoder")]
fn extract_speaker_spans(text: &str) -> Vec<(u32, u32)> {
    let to_u16 = |b: usize| text[..b.min(text.len())].encode_utf16().count() as u32;
    let base = crate::rules::layout::speaker_labels(text);
    if !base.is_empty() {
        return base.into_iter().map(|(s, e)| (to_u16(s), to_u16(e))).collect();
    }
    let lead_trimmed = text.trim_start_matches(|c: char| {
        c.is_whitespace() || matches!(c, '"' | '\'' | '\u{201C}' | '\u{2018}' | '\u{00AB}')
    });
    if lead_trimmed.is_empty() {
        return Vec::new();
    }
    let start = text.len() - lead_trimmed.len();
    let rest = &text[start..];

    // 1. Bare "Q" / "A" or "Q." / "A." (optionally after opening quotes)
    if let Some(first) = rest.chars().next() {
        if matches!(first, 'Q' | 'A') {
            let after_letter = &rest[first.len_utf8()..];
            let end_offset = if after_letter.starts_with('.') {
                first.len_utf8() + 1
            } else {
                first.len_utf8()
            };
            let tail = &rest[end_offset..];
            if tail.is_empty() || tail.chars().next().is_some_and(char::is_whitespace) {
                return vec![(to_u16(start), to_u16(start + end_offset))];
            }
        }
    }

    // 2. Speaker before em-dash / en-dash (e.g. "Mr. Travis—I object", "The Commissioner—...")
    if let Some(dash_idx) = rest.find(['\u{2014}', '\u{2013}']) {
        let colon_before = rest[..dash_idx].contains(':');
        let dash_ch = rest[dash_idx..].chars().next().unwrap_or('\u{2014}');
        if !colon_before && rest[..dash_idx].encode_utf16().count() <= 45 {
            let end_byte = start + dash_idx + dash_ch.len_utf8();
            if !rest[..dash_idx].trim().is_empty() {
                return vec![(to_u16(start), to_u16(end_byte))];
            }
        }
    }

    // 3. Honorific or role prefix ending at '.' ("Mr. Blank.", "Dr. C.", "The Court.")
    let low = rest.to_ascii_lowercase();
    let role_prefixes = [
        "mr. ", "mrs. ", "ms. ", "dr. ", "hon. ", "prof. ", "me ",
        "justice ", "judge ", "counsel ", "witness ", "clerk ",
        "chairman ", "commissioner ", "the court.", "la cour.",
    ];
    if role_prefixes.iter().any(|p| low.starts_with(p)) {
        let search_from = rest.find(' ').map_or(0, |sp| sp + 1);
        if let Some(rel_dot) = rest[search_from..].find('.') {
            let dot_end = search_from + rel_dot + 1;
            let after_dot = &rest[dot_end..];
            if dot_end <= 48
                && rest[..dot_end].encode_utf16().count() <= 35
                && (after_dot.is_empty() || after_dot.chars().next().is_some_and(char::is_whitespace))
            {
                return vec![(to_u16(start), to_u16(start + dot_end))];
            }
        }
    }

    // 4. Generic speaker label before ':' within 45 UTF-16 code units
    if let Some(colon) = rest.find(':') {
        let up_to_colon = &rest[..=colon];
        if !up_to_colon[..colon].trim().is_empty() && up_to_colon.encode_utf16().count() <= 45 {
            return vec![(to_u16(start), to_u16(start + colon + 1))];
        }
    }

    Vec::new()
}

/// Global cross-page Viterbi decoder for `PAGE_LABEL` across pages `0..P-1`, enforcing folio
/// progression, consistent or duplex-mirrored margin geometry, document boundary resets, and
/// constant calendar-year suppression.
#[cfg(feature = "encoder")]
fn decode_page_labels_viterbi(
    regions: &mut Regions,
    pages: &[usize],
    boxes: &[f32],
    type_probs: &[f32],
    texts: &[&str],
    starts: &[bool],
) {
    let num_pages = pages.iter().copied().max().map_or(0, |p| p + 1);
    if num_pages == 0 || regions.read.is_empty() {
        return;
    }
    let page_idx = usize::from(PAGE_LABEL);
    let mut year_pages: HashMap<String, HashSet<usize>> = HashMap::new();
    for &r_idx in &regions.read {
        if regions.lines[r_idx].len() != 1 {
            continue;
        }
        let k = regions.lines[r_idx][0];
        let t = texts[k].trim();
        if t.len() == 4
            && t.bytes().all(|b| b.is_ascii_digit())
            && t.parse::<u32>().is_ok_and(|y| (1900..=2100).contains(&y))
        {
            year_pages.entry(t.to_owned()).or_default().insert(pages[k]);
        }
    }
    let mut doc_reset = vec![false; num_pages];
    for (k, &s) in starts.iter().enumerate() {
        if s && pages.get(k).is_some_and(|&p| p < num_pages) {
            doc_reset[pages[k]] = true;
        }
    }

    #[derive(Clone)]
    struct Cand {
        r_idx: usize,
        p_pl: f32,
        parsed: Option<(u8, i32, bool)>,
        cx: f32,
        cy: f32,
        in_edge_band: bool,
    }

    let mut page_cands: Vec<Vec<Cand>> = vec![Vec::new(); num_pages];
    let mut existing_pl_regions: Vec<usize> = Vec::new();
    for &r_idx in &regions.read {
        if regions.roles[r_idx] == PAGE_LABEL {
            existing_pl_regions.push(r_idx);
        }
        if regions.lines[r_idx].len() != 1 {
            continue;
        }
        let k = regions.lines[r_idx][0];
        let pg = pages[k];
        if pg >= num_pages || type_probs.len() < (k + 1) * 17 || boxes.len() < (k + 1) * 4 {
            continue;
        }
        let t = texts[k].trim();
        let is_const_year = t.len() == 4
            && t.bytes().all(|b| b.is_ascii_digit())
            && year_pages.get(t).is_some_and(|s| s.len() >= 3);
        let parsed = parse_folio_candidate(t);
        if is_const_year {
            continue;
        }
        if regions.roles[r_idx] == PAGE_LABEL && parsed.is_none() {
            if !t.chars().any(|c| c.is_alphanumeric())
                || (!t.chars().any(|c| c.is_ascii_digit())
                    && (t.split_whitespace().count() >= 4 || t.chars().count() >= 35))
            {
                continue;
            }
        }
        let p_pl = type_probs[k * 17 + page_idx];
        let (x0, y0, x1, y1) = (boxes[k * 4], boxes[k * 4 + 1], boxes[k * 4 + 2], boxes[k * 4 + 3]);
        let in_edge_band = y0 <= 0.18 || y1 >= 0.82;
        let accept = p_pl >= 0.015
            || regions.roles[r_idx] == PAGE_LABEL
            || (in_edge_band && parsed.is_some() && p_pl >= 0.002);
        if accept {
            page_cands[pg].push(Cand {
                r_idx,
                p_pl,
                parsed,
                cx: 0.5 * (x0 + x1),
                cy: 0.5 * (y0 + y1),
                in_edge_band,
            });
        }
    }

    // States for page p: state 0 = None, states 1..=page_cands[p].len() = Cand index + 1.
    let mut unary_none = vec![0.0f32; num_pages];
    let mut unary_cand: Vec<Vec<f32>> = vec![Vec::new(); num_pages];
    for p in 0..num_pages {
        let max_p = page_cands[p].iter().map(|c| c.p_pl).fold(0.0f32, f32::max);
        unary_none[p] = (1.0f32 - max_p).clamp(1e-5, 1.0 - 1e-5).ln();
        unary_cand[p] = page_cands[p]
            .iter()
            .map(|c| {
                let mut u = c.p_pl.clamp(1e-5, 1.0 - 1e-5).ln();
                if c.in_edge_band && c.parsed.is_some() {
                    u += 0.8;
                    if c.parsed.is_some_and(|(_, _, kw)| kw) {
                        u += 1.4;
                    }
                }
                u
            })
            .collect();
    }

    let trans_score = |a: &Cand, b: &Cand, page_delta: i32| -> f32 {
        let same_y = (a.cy - b.cy).abs() <= 0.045;
        let same_or_mirrored_x =
            (a.cx - b.cx).abs() <= 0.09 || (a.cx - (1.0 - b.cx)).abs() <= 0.09;
        let same_band = same_y && same_or_mirrored_x;
        match (a.parsed, b.parsed) {
            (Some((fa, va, _)), Some((fb, vb, _))) if fa == fb => {
                if vb - va == page_delta {
                    if same_band { 3.2 } else { 1.4 }
                } else if vb > va && vb - va <= page_delta + 4 {
                    if same_band { 1.2 } else { 0.2 }
                } else {
                    -1.8
                }
            }
            (Some((2, _, _)), Some((1, 1, _))) if page_delta == 1 && same_band => 1.5,
            (Some(_), Some(_)) if same_band => 0.5,
            _ => {
                if same_band { 0.2 } else { -1.8 }
            }
        }
    };

    // dp[p][s], back[p][s] = Some((prev_page, prev_state))
    let mut dp: Vec<Vec<f32>> = (0..num_pages)
        .map(|p| vec![f32::NEG_INFINITY; 1 + page_cands[p].len()])
        .collect();
    let mut back: Vec<Vec<Option<(usize, usize)>>> = (0..num_pages)
        .map(|p| vec![None; 1 + page_cands[p].len()])
        .collect();

    for p in 0..num_pages {
        let start_fresh = p == 0 || doc_reset[p];
        if start_fresh {
            dp[p][0] = unary_none[p];
            for (ci, &u) in unary_cand[p].iter().enumerate() {
                dp[p][1 + ci] = u;
            }
            continue;
        }
        // State 0 (None): best predecessor from p - 1
        let mut best_none = (0usize, dp[p - 1][0]);
        for s in 1..dp[p - 1].len() {
            if dp[p - 1][s] > best_none.1 {
                best_none = (s, dp[p - 1][s]);
            }
        }
        dp[p][0] = best_none.1 + unary_none[p];
        back[p][0] = Some((p - 1, best_none.0));

        // States 1..=C (Candidate lines)
        for (ci, cand) in page_cands[p].iter().enumerate() {
            let mut best_sc = dp[p - 1][0] + unary_cand[p][ci];
            let mut best_prev = (p - 1, 0usize);
            let mut skip_none = 0.0f32;
            let max_back = p.min(3);
            for d in 1..=max_back {
                let prev_p = p - d;
                if d > 1 {
                    skip_none += unary_none[prev_p + 1];
                }
                for (pci, pcand) in page_cands[prev_p].iter().enumerate() {
                    let cand_sc = dp[prev_p][1 + pci]
                        + skip_none
                        + trans_score(pcand, cand, d as i32)
                        + unary_cand[p][ci];
                    if cand_sc > best_sc {
                        best_sc = cand_sc;
                        best_prev = (prev_p, 1 + pci);
                    }
                }
                if doc_reset[prev_p] {
                    break;
                }
            }
            dp[p][1 + ci] = best_sc;
            back[p][1 + ci] = Some(best_prev);
        }
    }

    let mut seg_ends: Vec<usize> = (1..num_pages).filter(|&p| doc_reset[p]).map(|p| p - 1).collect();
    seg_ends.push(num_pages - 1);
    let mut chosen_regions: HashSet<usize> = HashSet::new();
    for end_p in seg_ends {
        let mut cur_s = (0..dp[end_p].len())
            .max_by(|&a, &b| dp[end_p][a].total_cmp(&dp[end_p][b]))
            .unwrap_or(0);
        let mut cur_p = Some(end_p);
        while let Some(p) = cur_p {
            if cur_s > 0 {
                chosen_regions.insert(page_cands[p][cur_s - 1].r_idx);
            }
            if let Some((pp, ps)) = back[p][cur_s] {
                cur_p = Some(pp);
                cur_s = ps;
            } else {
                cur_p = None;
            }
        }
    }

    for r_idx in existing_pl_regions {
        if !chosen_regions.contains(&r_idx) {
            if let Some(&k) = regions.lines[r_idx].first() {
                if regions.lines[r_idx].len() == 1 {
                    let t = texts[k].trim();
                    let is_const_year = t.len() == 4
                        && t.bytes().all(|b| b.is_ascii_digit())
                        && year_pages.get(t).is_some_and(|s| s.len() >= 3);
                    let is_punct = !t.chars().any(|c| c.is_alphanumeric());
                    let is_long_prose = !t.chars().any(|c| c.is_ascii_digit())
                        && (t.split_whitespace().count() >= 4 || t.chars().count() >= 35);
                    let p_pl = type_probs.get(k * 17 + page_idx).copied().unwrap_or(0.0);
                    if !is_const_year && !is_punct && !is_long_prose && p_pl >= 0.45 {
                        continue;
                    }
                }
            }
            let fallback = regions.lines[r_idx]
                .first()
                .and_then(|&k| type_probs.get(k * 17..(k + 1) * 17))
                .and_then(|row| {
                    (1..17usize)
                        .filter(|&r| r != page_idx)
                        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                        .filter(|&best| row[best] >= 0.15)
                        .map(|best| best as u8)
                })
                .unwrap_or(FURNITURE);
            regions.roles[r_idx] = fallback;
        }
    }
    for r_idx in chosen_regions {
        regions.roles[r_idx] = PAGE_LABEL;
    }
}

/// Each line's marker from the line table: its numbering's family (its count and wrap, 0 for none), value (-1 for none)
/// and prefix length. Where a line prints an ambiguous marker (Roman vs. alphabetic, such as `(i)`, `(v)` or `(x)`), the
/// reading that continues a family seen earlier in the document is chosen over the first reading, so Construct's tree
/// codes and the dump's targets see the active sequence.
pub fn line_markers(table: &LineTable) -> Vec<(i64, i64, i64)> {
    let encode = |reading: &crate::model::MarkerReading| -> (i64, i64, i64) {
        let (_, count, wrap) = marker_family(reading);
        (
            count.unwrap_or(0) as i64 * 5 + wrap.unwrap_or(0) as i64 + 1,
            i64::from(reading.value),
            reading.prefix.len() as i64,
        )
    };
    let mut last_value: HashMap<&str, u32> = HashMap::new();
    table
        .readings
        .iter()
        .map(|readings| {
            let Some(first) = readings.first() else {
                return (0, -1, 0);
            };
            let chosen = if readings.len() > 1 {
                readings
                    .iter()
                    .find(|r| {
                        last_value
                            .get(r.family.as_str())
                            .is_some_and(|&v| r.value == v + 1)
                    })
                    .or_else(|| {
                        readings
                            .iter()
                            .find(|r| r.value == 1 && !last_value.contains_key(r.family.as_str()))
                    })
                    .unwrap_or(first)
            } else {
                first
            };
            last_value.insert(chosen.family.as_str(), chosen.value);
            encode(chosen)
        })
        .collect()
}

/// Whether a region is a note's.
fn is_note(region: u8) -> bool {
    region == NOTE || region == NOTE_QUOTE
}

/// The paragraphs t0 decided in the regions' links: a line the judgment reader reads opening a numbered paragraph
/// (`LineView::count`) takes no link from any other line. The margin's paragraph numbers (`LineTable::margin_rows`):
/// a number and the row's line it numbers are one region, the number its first line (it is read just before it);
/// the row's line and its twin's in the other column take no link from any other line, each opening its column's
/// paragraph, nor does the number.
#[cfg(feature = "encoder")]
fn margin_links(
    links: &mut [usize],
    margin_rows: &HashMap<usize, (usize, Option<usize>)>,
    views: &[LineView],
) {
    let mut opened: HashSet<usize> = margin_rows
        .iter()
        .flat_map(|(&margin, &(row, twin))| [margin, row].into_iter().chain(twin))
        .collect();
    opened.extend((0..views.len()).filter(|&k| views[k].count().is_some()));
    links
        .iter_mut()
        .enumerate()
        .filter(|(k, next)| opened.contains(*next) && !margin_rows.contains_key(k))
        .for_each(|(k, next)| *next = k);
    margin_rows
        .iter()
        .for_each(|(&margin, &(row, _))| links[margin] = row);
}

/// A body region whose first line Detect reads going on (its role's opening bit unset, or t0 proved a cross-page/column
/// continuation onto it with no marker reading of its own) and that Order puts in no earlier unit goes on in the last
/// region before it of its role in its column's language (a paragraph past the page's foot, or read past the other
/// column's lines): the region read last of that role and language, on its page or the page before (as Order pairs
/// regions), its unit the one open in that stream. A region the margin numbers opens.
/// Whether a region is eligible to trigger `side_by_side_pages` column reordering checks.
#[cfg(feature = "encoder")]
fn is_side_by_side_candidate(regions: &Regions, region_boxes: &[f32], r: usize) -> bool {
    let role = regions.role(r);
    if matches!(role, FURNITURE | PAGE_LABEL | LINE_LABEL | TABLE) {
        return false;
    }
    if regions.lines[regions.read[r]].len() < 2 {
        return false;
    }
    let width = region_boxes[r * 4 + 2] - region_boxes[r * 4];
    width >= 0.18
}

/// Demotes unlabeled mid-page `NOTE` lines positioned above a page's labeled footnote band (or strictly trapped
/// between body lines in the same horizontal column) back to `QUOTE`, and demotes narrow bare 1-3 digit `TABLE`
/// superscripts to `TEXT` before region grouping.
#[cfg(feature = "encoder")]
fn clamp_mid_page_notes(
    lines: &mut Lines,
    type_probs: &mut [f32],
    pages: &[usize],
    boxes: &[f32],
    views: &[LineView],
    texts: &[&str],
) {
    let n = lines.roles.len();
    let mut min_labeled_note_y0: HashMap<usize, f32> = HashMap::new();
    let mut max_body_y0: HashMap<usize, f32> = HashMap::new();
    let mut body_spans_by_page: HashMap<usize, Vec<(f32, f32, f32)>> = HashMap::new();
    for k in 0..n {
        let role = (lines.roles[k] / 2) as u8;
        let (x0, y0, x1) = (boxes[k * 4], boxes[k * 4 + 1], boxes[k * 4 + 2]);
        let pg = pages[k];
        if role == NOTE && note_number(&views[k], texts[k]).is_some() {
            min_labeled_note_y0
                .entry(pg)
                .and_modify(|m| *m = m.min(y0))
                .or_insert(y0);
        } else if (BODY.contains(&role) && role != TABLE) || role == HEADING {
            max_body_y0
                .entry(pg)
                .and_modify(|m| *m = m.max(y0))
                .or_insert(y0);
            body_spans_by_page.entry(pg).or_default().push((y0, x0, x1));
        }
    }
    let note_idx = usize::from(NOTE);
    let note_quote_idx = usize::from(NOTE_QUOTE);
    let quote_idx = usize::from(QUOTE);
    let table_idx = usize::from(TABLE);
    let text_idx = usize::from(TEXT);
    for k in 0..n {
        let role = (lines.roles[k] / 2) as u8;
        if role == TABLE {
            let trimmed = texts[k].trim();
            let width = boxes[k * 4 + 2] - boxes[k * 4];
            if !trimmed.is_empty()
                && trimmed.len() <= 3
                && trimmed.bytes().all(|b| b.is_ascii_digit())
                && width < 0.08
            {
                let pg = pages[k];
                let cy = 0.5 * (boxes[k * 4 + 1] + boxes[k * 4 + 3]);
                let in_table_context = (k > 0
                    && pages[k - 1] == pg
                    && (lines.roles[k - 1] / 2) as u8 == TABLE)
                    || (k + 1 < n
                        && pages[k + 1] == pg
                        && (lines.roles[k + 1] / 2) as u8 == TABLE)
                    || (k.saturating_sub(4)..=(k + 4).min(n - 1)).any(|j| {
                        j != k
                            && pages[j] == pg
                            && (lines.roles[j] / 2) as u8 == TABLE
                            && (0.5 * (boxes[j * 4 + 1] + boxes[j * 4 + 3]) - cy).abs() < 0.06
                    });
                if !in_table_context {
                    lines.roles[k] = text_idx * 2 + (lines.roles[k] % 2);
                    if type_probs.len() >= (k + 1) * 17 {
                        let base = k * 17;
                        type_probs[base + text_idx] += type_probs[base + table_idx];
                        type_probs[base + table_idx] = 0.0;
                    }
                }
            }
            continue;
        }
        // Bridge 1-3 short non-furniture/non-note lines tightly bracketed between two same-page
        // TABLE lines so wrapped cells, short numeric cells, or table subheaders don't shatter one table.
        if k > 0
            && (lines.roles[k - 1] / 2) as u8 == TABLE
            && pages[k - 1] == pages[k]
        {
            let pg = pages[k];
            let mut gap_end = k;
            while gap_end < n
                && gap_end - k < 3
                && pages[gap_end] == pg
            {
                let gr = (lines.roles[gap_end] / 2) as u8;
                if gr == TABLE {
                    break;
                }
                let is_table_caption = gr == HEADING && {
                    let low = texts[gap_end].trim_start().to_ascii_lowercase();
                    low.starts_with("table ") || low.starts_with("tableau ")
                };
                if !matches!(gr, TEXT | LIST_ITEM | QUOTE | PROVISION | HEADING) || is_table_caption {
                    gap_end = k;
                    break;
                }
                gap_end += 1;
            }
            if gap_end > k
                && gap_end < n
                && pages[gap_end] == pg
                && (lines.roles[gap_end] / 2) as u8 == TABLE
            {
                let prev_y0 = boxes[(k - 1) * 4 + 1];
                let prev_y1 = boxes[(k - 1) * 4 + 3];
                let next_y0 = boxes[gap_end * 4 + 1];
                let next_y1 = boxes[gap_end * 4 + 3];
                let y_lo = prev_y0.min(next_y0) - 0.03;
                let y_hi = prev_y1.max(next_y1) + 0.03;
                let span_ok = (next_y0 - prev_y1) <= 0.06 && (k..gap_end).all(|m| {
                    let cy = 0.5 * (boxes[m * 4 + 1] + boxes[m * 4 + 3]);
                    cy >= y_lo && cy <= y_hi
                });
                if span_ok {
                    for m in k..gap_end {
                        let mr = (lines.roles[m] / 2) as u8;
                        lines.roles[m] = table_idx * 2 + (lines.roles[m] % 2);
                        if type_probs.len() >= (m + 1) * 17 {
                            let base = m * 17;
                            let r_idx = usize::from(mr);
                            type_probs[base + table_idx] += type_probs[base + r_idx];
                            type_probs[base + r_idx] = 0.0;
                        }
                    }
                    continue;
                }
            }
        }
        if role != NOTE || note_number(&views[k], texts[k]).is_some() {
            continue;
        }
        let pg = pages[k];
        let (x0, y0, x1) = (boxes[k * 4], boxes[k * 4 + 1], boxes[k * 4 + 2]);
        let above_labeled_note = min_labeled_note_y0.get(&pg).is_some_and(|&ny| y0 < ny - 1e-3)
            && max_body_y0.get(&pg).is_some_and(|&by| y0 < by - 1e-3);
        let trapped_between_body = min_labeled_note_y0.get(&pg).is_none()
            && body_spans_by_page.get(&pg).is_some_and(|spans| {
                let above = spans
                    .iter()
                    .any(|&(by, bx0, bx1)| by < y0 - 1e-3 && bx0 < x1 + 0.15 && x0 < bx1 + 0.15);
                let below = spans
                    .iter()
                    .any(|&(by, bx0, bx1)| by > y0 + 1e-3 && bx0 < x1 + 0.15 && x0 < bx1 + 0.15);
                above && below
            });
        if above_labeled_note || trapped_between_body {
            lines.roles[k] = quote_idx * 2 + (lines.roles[k] % 2);
            if type_probs.len() >= (k + 1) * 17 {
                let base = k * 17;
                type_probs[base + quote_idx] +=
                    type_probs[base + note_idx] + type_probs[base + note_quote_idx];
                type_probs[base + note_idx] = 0.0;
                type_probs[base + note_quote_idx] = 0.0;
            }
        }
    }
}

/// The blocks a page's lines form under `links`, as `Moves` from those lines.
#[cfg(feature = "encoder")]
fn goes_on_in_column(
    before: &mut [Option<usize>],
    regions: &Regions,
    line_roles: &[usize],
    marked: &[bool],
    t0: &[u8],
    views: &[LineView],
    pages: &[usize],
    boxes: &[f32],
    texts: &[&str],
) {
    let mut last: HashMap<(u8, bool), usize> = HashMap::new();
    for (i, &first) in regions.firsts.iter().enumerate() {
        let key = (regions.role(i), views[first].translation());
        let t0_continues = t0.get(first * T0 + 20).copied().unwrap_or(0) != 0
            && !marked[first]
            && views[first].readings().is_empty()
            && first > 0
            && pages[first] > pages[first - 1];
        let first_low_or_cont = texts[first].trim_start().chars().next().is_some_and(|c| {
            c.is_lowercase() || matches!(c, ',' | ';' | ')' | ']')
        });
        let mid_sent_cross = first > 0
            && pages[first] == pages[first - 1] + 1
            && !marked[first]
            && views[first].readings().is_empty()
            && first_low_or_cont;
        if before[i].is_none()
            && BODY.contains(&key.0)
            && (line_roles[first] % 2 == 0 || t0_continues || mid_sent_cross)
            && views[first].margin().is_none()
            && views[first].count().is_none()
        {
            before[i] = last.get(&key).copied().filter(|&earlier| {
                let r_lines = &regions.lines[regions.read[earlier]];
                let prev_last = r_lines.last().copied().unwrap_or(regions.firsts[earlier]);
                let prev_page = pages[regions.firsts[earlier]];
                if prev_page + 1 < pages[first] {
                    return false;
                }
                if !first_low_or_cont {
                    let ha = boxes[prev_last * 4 + 3] - boxes[prev_last * 4 + 1];
                    let hb = boxes[first * 4 + 3] - boxes[first * 4 + 1];
                    if ha.min(hb) > 4.0 && (ha - hb).abs() > 0.35 * ha.max(hb) {
                        return false;
                    }
                }
                if prev_page < pages[first] && r_lines.len() >= 2 {
                    let max_w = r_lines
                        .iter()
                        .map(|&k| boxes[k * 4 + 2] - boxes[k * 4])
                        .fold(0.0f32, f32::max);
                    if let Some(&last_k) = r_lines.last() {
                        let last_w = boxes[last_k * 4 + 2] - boxes[last_k * 4];
                        let t_clean = texts[last_k]
                            .trim()
                            .trim_end_matches(['"', '\u{201D}', '\u{2019}', '\'', ')', ']']);
                        if last_w < 0.72 * max_w && t_clean.ends_with(['.', '!', '?']) {
                            return false;
                        }
                    }
                }
                true
            });
        }
        if BODY.contains(&key.0) {
            if key.0 == crate::model::regions::QUOTE {
                last.retain(|k, _| k.0 == crate::model::regions::TEXT || *k == key);
            } else {
                last.retain(|k, _| *k == key);
            }
            last.insert(key, i);
        } else if matches!(
            key.0,
            crate::model::regions::TABLE
                | crate::model::regions::PROVISION
                | crate::model::regions::CONTENTS
                | crate::model::regions::HEADING
                | crate::model::regions::TITLE
        ) {
            last.clear();
        }
    }
}

/// The paper's Algorithm 1 over `n` nodes: each node in turn the right-most child of the node on the tree's
/// right-most path (the root first) whose parent probability times the node's sibling probability for that
/// node's last child (itself where it has none) is greatest; `resets[i]` empties the tree before node `i`.
/// Each node's level: its parent's (0 for the root) and its gap.
#[cfg(feature = "encoder")]
fn insert_scored(
    scores: &super::trees::Scores,
    gaps: &[usize],
    n: usize,
    resets: &[bool],
) -> Vec<usize> {
    let mut path: Vec<usize> = Vec::new();
    let mut levels = vec![0usize; n];
    for i in 0..n {
        if resets[i] {
            path.clear();
        }
        // A parent's and a sibling's probabilities are each a softmax over the node's row, the same for every candidate:
        // the candidate with the greatest product of the two has the greatest sum of their scores.
        let score =
            |parent: usize, sibling: usize| scores.score(i, parent).0 + scores.score(i, sibling).1;
        let mut best = (0usize, score(i, path.first().copied().unwrap_or(i)));
        for (at, &node) in path.iter().enumerate() {
            let candidate = score(node, path.get(at + 1).copied().unwrap_or(i));
            if candidate > best.1 {
                best = (at + 1, candidate);
            }
        }
        path.truncate(best.0);
        levels[i] = path.last().map_or(0, |&node| levels[node]) + gaps[i].max(1);
        path.push(i);
    }
    levels
}

/// The same decoding over every pair's probabilities (`parent`, `sibling`, n a row), as the oracle reads them.
fn insert(
    parent: &[f32],
    sibling: &[f32],
    gaps: &[usize],
    n: usize,
    resets: &[bool],
) -> Vec<usize> {
    let mut path: Vec<usize> = Vec::new();
    let mut levels = vec![0usize; n];
    for i in 0..n {
        if resets[i] {
            path.clear();
        }
        let (p, s) = (|j: usize| parent[i * n + j], |j: usize| sibling[i * n + j]);
        // Under the root: no parent (itself), its sibling the root's last child, the path's first node.
        let mut best = (0usize, p(i) * s(path.first().copied().unwrap_or(i)));
        for (at, &node) in path.iter().enumerate() {
            let score = p(node) * s(path.get(at + 1).copied().unwrap_or(i));
            if score > best.1 {
                best = (at + 1, score);
            }
        }
        path.truncate(best.0);
        levels[i] = path.last().map_or(0, |&node| levels[node]) + gaps[i].max(1);
        path.push(i);
    }
    levels
}

/// A note's number: its label's where the label reader found one, else an arabic reading's, else the figures
/// its text opens on ("27" of "27 Ibid", as the gold's notes are numbered), else 0 for a note symbol, as a reference
/// mark's value is (`evidence::references`).
pub fn note_number(line: &LineView, text: &str) -> Option<u32> {
    let not_year = |n: u32| !(1800..=2100).contains(&n);
    line.label()
        .filter(|&n| not_year(n))
        .or_else(|| {
            line.readings()
                .iter()
                .find(|r| r.family.chars().all(|c| !c.is_alphabetic()) && not_year(r.value))
                .map(|r| r.value)
        })
        .or_else(|| {
            crate::rules::text::leading_figures(text)
                .map(|(figures, _)| figures)
                .filter(|&n| not_year(n))
        })
        .or_else(|| {
            text.trim_start()
                .starts_with(['*', '\u{2217}', '\u{2020}', '\u{2021}', '\u{a7}'])
                .then_some(0)
        })
}

/// The document's moves from the heads' answers: each region's lines its role's; a unit's first line opens it
/// (at its level or depth, counting on its marker where the line is marked, a note on its number); a line of a
/// unit another unit of its stream came before goes on with it by name (its first line); a note answers the
/// marks of its number in the region its link names.
fn moves_of(
    lines: &Lines,
    regions: &Regions,
    units: &Units,
    views: &[LineView],
    texts: &[&str],
    only: Option<&[bool]>,
) -> Vec<Move> {
    let mut moves: Vec<Move> = lines
        .starts
        .iter()
        .map(|&starts| Move {
            starts,
            ..Move::plain(0, false)
        })
        .collect();
    // Each region's unit, its first line: a region going on in an earlier one's unit is in that unit.
    let mut unit: Vec<usize> = Vec::with_capacity(regions.read.len());
    regions.firsts.iter().enumerate().for_each(|(i, &first)| {
        unit.push(
            units.before[i]
                .filter(|&earlier| earlier < i)
                .map_or(first, |earlier| unit[earlier]),
        )
    });
    // The open marker frames per context for disambiguating Roman vs. alphabetic readings (e.g. `(i)`, `(v)`, `(x)`).
    let mut doc_id = 0u16;
    let mut stacks: HashMap<u16, Open> = HashMap::new();
    for (k, &i) in regions.of_lines(lines.roles.len()).iter().enumerate() {
        doc_id = doc_id.saturating_add(u16::from(lines.starts[k]));
        if i == usize::MAX {
            continue;
        }
        let region = regions.role(i);
        let mv = &mut moves[k];
        mv.region = region;
        // A line of a unit opened before it is in that unit, by its first line.
        if unit[i] != k {
            mv.resumes = Some(unit[i] as u32);
            continue;
        }
        let open = stacks
            .entry(doc_id.saturating_mul(2) + u16::from(views[k].translation()))
            .or_default();
        open.opens(region);
        // DOC's own pick among several readings: the one that goes on from an open frame (the next number of its family).
        let chosen_reading = (!is_note(region) && lines.marked[k]).then(|| {
            views[k].opening(|| {
                (views[k].readings().len() > 1)
                    .then(|| {
                        views[k].readings().iter().position(|r| {
                            open.frames()
                                .iter()
                                .rev()
                                .any(|f| f.family == r.family && r.value == f.value + 1)
                        })
                    })
                    .flatten()
            })
        });
        if let Some(reading) = views[k].reading(chosen_reading) {
            open.count(reading, region);
        }
        mv.opens = true;
        if region == HEADING {
            mv.level = units.level[i].clamp(1, 9) as u8;
        } else if BODY.contains(&region) {
            mv.depth = units.level[i].clamp(1, 9) as u8;
        }
        if is_note(region) {
            mv.note = note_number(&views[k], texts[k]);
        } else {
            mv.reading = chosen_reading;
        }
    }
    for (i, target) in units.note.iter().enumerate() {
        let first = regions.firsts[i];
        if !(moves[first].opens && is_note(regions.role(i))) {
            continue;
        }
        // Of the region's marks of its number, those on the lines `only` names, where it names any (the gold's). A note
        // the heads pair with no mark, or one of no number, answers none: never the last of its number the text set.
        let marks: Vec<(u32, u32, u32)> = moves[first]
            .note
            .into_iter()
            .flat_map(|value| {
                target
                    .iter()
                    .flat_map(|&target| &regions.lines[regions.read[target]])
                    .filter(|&&k| only.is_none_or(|lines| lines[k]))
                    .flat_map(move |&k| {
                        views[k]
                            .references()
                            .iter()
                            .filter(move |&&(v, ..)| v == value)
                            .map(move |&(_, s, e)| (views[k].place, s, e))
                    })
            })
            .collect();
        moves[first].answers = Some(marks);
    }
    moves
}

/// A constituent document's start between each node and the one before (the first: from the document's top)
/// empties the tree before it.
pub fn resets(firsts: &[usize], starts: &[bool]) -> Vec<bool> {
    (0..firsts.len())
        .map(|i| (if i == 0 { 0 } else { firsts[i - 1] + 1 }..=firsts[i]).any(|k| starts[k]))
        .collect()
}

/// Each line's box (its x0, y0, x1, y1), four a line: what the reader and the fit read of where a line stands.
pub fn boxes(measures: &Measures) -> Vec<f32> {
    let corners = [feature("x0"), feature("y0"), feature("x1"), feature("y1")];
    measures
        .own
        .chunks_exact(WIDTH)
        .flat_map(|row| corners.map(|c| row[c]))
        .collect()
}

/// Each region's box, the union of its lines' (`boxes`, four a line; `lines` each line with its region), four a region.
pub fn region_boxes(
    boxes: &[f32],
    lines: impl Iterator<Item = (usize, usize)>,
    count: usize,
) -> Vec<f32> {
    let mut out = [f32::MAX, f32::MAX, f32::MIN, f32::MIN].repeat(count);
    for (k, i) in lines {
        for c in 0..2 {
            out[i * 4 + c] = out[i * 4 + c].min(boxes[k * 4 + c]);
            out[i * 4 + c + 2] = out[i * 4 + c + 2].max(boxes[k * 4 + c + 2]);
        }
    }
    out
}

/// What the trees read of where each region stands: its section (the constituent documents begun, `reset`, and the
/// opening headings, `opening_heading`, up to it) and the opening heading it stands under (none past a document's start).
pub fn sections(
    reset: &[bool],
    opening_heading: impl Fn(usize) -> bool,
) -> (Vec<i64>, Vec<Option<usize>>) {
    let (mut sections, mut enclosing) = (vec![0i64; reset.len()], vec![None; reset.len()]);
    let (mut section, mut last) = (0i64, None);
    for i in 0..reset.len() {
        if reset[i] {
            (section, last) = (section + 1, None);
        }
        enclosing[i] = last;
        if opening_heading(i) {
            (section, last) = (section + 1, Some(i));
        }
        sections[i] = section;
    }
    (sections, enclosing)
}

// ------------------------------------------------------------------------------------------------- the oracle
/// The gold's region of a row (an unmarked body line: text).
fn gold_region(g: &[i64; 8]) -> i64 {
    if g[0] == UNMARKED_BODY {
        1
    } else {
        g[0]
    }
}

/// The document's moves as the decoding makes them from the heads' answers read off the gold (`gold`, each
/// line's row): each line's role, its flags and its next line in its unit on its page; each region's earlier
/// part, its tree (each node under the nearest open node of a smaller level, the left sibling that parent's
/// last child), its gap, and a note's region the region before it (two pages back at most) holding a mark of
/// its number the gold pairs; read through the same `insert` and `moves_of` as the model's.
pub fn oracle(
    gold: &[[i64; 8]],
    views: &[LineView],
    texts: &[&str],
    pages: &[usize],
    ranks: &[i64],
    placed: &crate::Placed,
) -> Vec<Move> {
    let n = gold.len();
    let (lines, unit) = gold_lines(gold, pages);
    let regions = Regions::of(&lines);
    let count = regions.read.len();
    let mut moves = oracle_units(gold, views, texts, n, lines, unit, regions, count);
    // What the gold prints is given as it prints it, wherever tier 0 read it or did not: each unit's markers (a note's
    // its label), and each note's reference marks.
    for opening in moves.iter_mut().filter(|chosen| chosen.opens) {
        opening.markers = Some(Vec::new());
        if is_note(opening.region) {
            opening.answers = Some(Vec::new());
        }
    }
    let mark = |quad: &[i64; 4]| (quad[1] as u32, quad[2] as u32, quad[3] as u32);
    for quad in &placed.markers {
        if let Some(markers) = moves
            .get_mut(quad[0] as usize)
            .and_then(|opening| opening.markers.as_mut())
        {
            markers.push(mark(quad));
        }
    }
    for quad in &placed.references {
        if let Some(answers) = moves
            .get_mut(quad[0] as usize)
            .and_then(|opening| opening.answers.as_mut())
        {
            answers.push(mark(quad));
        }
    }
    // A table row's cells, as the gold prints them on each of its lines.
    for chosen in moves.iter_mut().filter(|chosen| chosen.region == TABLE) {
        chosen.cells = Some(Vec::new());
    }
    for quad in &placed.cells {
        if let Some(cells) = moves
            .get_mut(quad[0] as usize)
            .and_then(|chosen| chosen.cells.as_mut())
        {
            cells.push(mark(quad));
        }
    }
    // The labels that open speakers' turns (every line names its own, most none), and the documents' types: the
    // source's own on its first line, each document's on the line that starts it.
    for chosen in &mut moves {
        chosen.speakers = Some(Vec::new());
    }
    for quad in &placed.speakers {
        if let Some(speakers) = moves
            .get_mut(quad[0] as usize)
            .and_then(|chosen| chosen.speakers.as_mut())
        {
            speakers.push((quad[1] as u32, quad[2] as u32));
        }
    }
    for (place, kind) in &placed.documents {
        let own = *place < 0;
        if let Some(chosen) = moves
            .get_mut(if own { 0 } else { *place as usize })
            .filter(|chosen| chosen.starts != own)
        {
            chosen.document = Some(kind.clone());
        }
    }
    // The lines in the gold's order: a line the gold ranks by its rank, one it does not after the ranked line before
    // it in the parser's order.
    let mut before = -1;
    let follows: Vec<i64> = ranks
        .iter()
        .map(|&rank| {
            before = if rank >= 0 { rank } else { before };
            before
        })
        .collect();
    let mut order: Vec<usize> = (0..n.min(ranks.len())).collect();
    order.sort_by_key(|&k| (follows[k], ranks[k] < 0, k));
    for (position, k) in order.into_iter().enumerate() {
        moves[k].rank = Some(position as u32);
    }
    moves
}

/// The line heads' answers read off the gold: each line's role, its flags and its next line in its unit on its page; and
/// each line's unit (its first line), as the gold's decoder reads the rows (`docparse.gold_units`).
fn gold_lines(gold: &[[i64; 8]], pages: &[usize]) -> (Lines, Vec<usize>) {
    let n = gold.len();
    // Each line's unit, as the gold's decoder reads its rows (`docparse.gold_units`).
    let mut unit = vec![usize::MAX; n];
    let mut open: HashMap<usize, usize> = HashMap::new();
    // A line the gold reads first in a unit the parser reads later (the two orders differ) names a line after it: that
    // line goes on in this one's unit.
    let named_later: HashMap<usize, usize> = gold
        .iter()
        .enumerate()
        .filter(|(k, g)| g[1] == 2 && usize::try_from(g[6]).is_ok_and(|p| p > *k))
        .map(|(k, g)| (g[6] as usize, k))
        .collect();
    for (k, g) in gold.iter().enumerate().filter(|(_, g)| gold_region(g) > 0) {
        let region = gold_region(g);
        let stream = stream_of(region as u8);
        let pointer = usize::try_from(g[6])
            .ok()
            .filter(|&p| p < k && unit[p] != usize::MAX);
        unit[k] = match (g[1], pointer, open.get(&stream), named_later.get(&k)) {
            (_, _, _, Some(&earlier)) if unit[earlier] != usize::MAX => unit[earlier],
            (2, Some(p), ..) => unit[p],
            (0, _, Some(&u), _) if gold_region(&gold[u]) == region => u,
            _ => k,
        };
        open.insert(stream, unit[k]);
    }
    // Each line's next in its unit on its page.
    let mut links: Vec<usize> = (0..n).collect();
    let mut last: HashMap<(usize, usize), usize> = HashMap::new();
    (0..n).filter(|&k| unit[k] != usize::MAX).for_each(|k| {
        if let Some(before) = last.insert((unit[k], pages[k]), k) {
            links[before] = k;
        }
    });
    let lines = Lines {
        roles: gold
            .iter()
            .map(|g| gold_region(g).max(0) as usize * 2 + usize::from(g[1] == 1))
            .collect(),
        marked: gold.iter().map(|g| g[1] == 1 && g[5] == 1).collect(),
        starts: gold.iter().map(|g| g[2] == 1).collect(),
        links,
    };
    (lines, unit)
}

/// The region heads' answers read off the gold over the gold's own regions, and the moves they make.
#[allow(clippy::too_many_arguments)]
fn oracle_units(
    gold: &[[i64; 8]],
    views: &[LineView],
    texts: &[&str],
    n: usize,
    lines: Lines,
    unit: Vec<usize>,
    regions: Regions,
    count: usize,
) -> Vec<Move> {
    // A unit's later regions go on in its earlier ones.
    let mut unit_region: HashMap<usize, usize> = HashMap::new();
    let before: Vec<Option<usize>> = regions
        .firsts
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            Some(unit[k])
                .filter(|&u| u != usize::MAX)
                .and_then(|u| unit_region.insert(u, i))
        })
        .collect();
    // The trees, from the gold's levels (`docparse.absolute`, `docparse.tree`), read through `insert`.
    let mut level = vec![0usize; count];
    for (column, wanted) in [(4usize, &[HEADING][..]), (7, &BODY[..])] {
        let mut absolute = vec![0usize; n];
        let mut current = 0i64;
        for (k, g) in gold.iter().enumerate() {
            if g[2] == 1 {
                current = 0;
            }
            if wanted.contains(&(gold_region(g).max(0) as u8)) && g[1] == 1 {
                if g[column] < 0 {
                    current = 0;
                    continue;
                }
                current = (current.max(1) + g[column] - 10).clamp(1, 9);
                absolute[k] = current as usize;
            }
        }
        let nodes: Vec<usize> = (0..count)
            .filter(|&i| before[i].is_none() && wanted.contains(&regions.role(i)))
            .collect();
        let h = nodes.len();
        if h == 0 {
            continue;
        }
        let (mut parent, mut sibling, mut gaps) =
            (vec![0f32; h * h], vec![0f32; h * h], vec![1usize; h]);
        let firsts: Vec<usize> = nodes.iter().map(|&i| regions.firsts[i]).collect();
        let reset = resets(&firsts, &lines.starts);
        let (mut stack, mut last_child): (Vec<usize>, HashMap<Option<usize>, usize>) =
            (Vec::new(), HashMap::new());
        // A node's level: its first line's (one at least).
        let at = |b: usize| absolute[firsts[b]].max(1);
        for (a, &k) in firsts.iter().enumerate() {
            if reset[a] {
                stack.clear();
                last_child.clear();
            }
            // A node of unknown level stands one under the open node.
            let mine = if absolute[k] > 0 {
                absolute[k]
            } else {
                stack.last().map_or(1, |&b| at(b) + 1)
            };
            while stack.last().is_some_and(|&b| at(b) >= mine) {
                stack.pop();
            }
            let p = stack.last().copied();
            parent[a * h + p.unwrap_or(a)] = 1.0;
            sibling[a * h + last_child.get(&p).copied().unwrap_or(a)] = 1.0;
            gaps[a] = mine - p.map_or(0, at);
            last_child.insert(p, a);
            stack.push(a);
        }
        nodes
            .iter()
            .zip(insert(&parent, &sibling, &gaps, h, &reset))
            .for_each(|(&i, l)| level[i] = l);
    }
    // A note's region: the gold's paired mark of its number nearest before it, else after it, wherever it stands.
    let region_of = regions.of_lines(n);
    // Each mark is one note's; a parallel report's two notes of a number take the marks of their own languages.
    let mut taken: HashSet<(usize, u32)> = HashSet::new();
    let note = regions
        .firsts
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            if !is_note(regions.role(i)) || before[i].is_some() {
                return None;
            }
            let value = note_number(&views[k], texts[k])?;
            let paired = |j: &usize| {
                gold[*j][3] == 1
                    && !taken.contains(&(*j, value))
                    && region_of[*j] != usize::MAX
                    && views[*j].references().iter().any(|&(v, ..)| v == value)
            };
            let same = |j: &usize| views[*j].translation() == views[k].translation();
            let found = (0..k)
                .rev()
                .filter(paired)
                .find(same)
                .or_else(|| (k + 1..n).filter(paired).find(same))
                .or_else(|| (0..k).rev().find(paired))
                .or_else(|| (k + 1..n).find(paired));
            if let Some(j) = found {
                taken.insert((j, value));
            }
            found.map(|j| region_of[j])
        })
        .collect();
    let gold_marks: Vec<bool> = gold.iter().map(|g| g[3] == 1).collect();
    moves_of(
        &lines,
        &regions,
        &Units {
            before,
            level,
            note,
        },
        views,
        texts,
        Some(&gold_marks),
    )
}

pub const DOC_KINDS: [&str; 15] = [
    "none",
    "judgment",
    "order",
    "affidavit",
    "pleading",
    "submission",
    "notice",
    "contract",
    "correspondence",
    "transcript",
    "legislation",
    "form",
    "report",
    "article",
    "other",
];
pub const TABLE_COLS: usize = 16;

/// The decoding's options (LEGALPDF_DOC_DECODE, comma-separated): `marginal`, each line's opening from the
/// opening's probability summed over the region types and its type from the type's summed over opening and going on,
/// not the 34 classes' argmax; `vote`, each region's role from its lines' summed type probabilities; `joint` (default
/// true, disabled by `no_joint`), unified log-odds line-chain linking over successor, predecessor, and opening probs;
/// `order` (default true, disabled by `no_order`), reading-order decoding via `Order.successor`; `cells` (default true,
/// disabled by `no_cells`), table-column decoding; `speakers` (default true, disabled by `no_speakers`), transcript
/// speaker-label decoding; `order_w=X`, weight on `Order`'s document-level region role refinement head (default 1.2);
/// `sure=X`, the successor's probability past which its link is kept unmatched by the predecessor's in non-joint mode
/// (else 0.5); `start=X`, the probability past which a line starts a constituent document (else 0.5), as a logit.
#[cfg(feature = "encoder")]
pub struct Decode {
    pub marginal: bool,
    pub vote: bool,
    pub joint: bool,
    pub order: bool,
    pub cells: bool,
    pub speakers: bool,
    pub order_w: f32,
    pub sure: f32,
    pub start: f32,
}

#[cfg(feature = "encoder")]
pub fn decode_options() -> &'static Decode {
    static DECODE: std::sync::OnceLock<Decode> = std::sync::OnceLock::new();
    DECODE.get_or_init(|| {
        let named = std::env::var("LEGALPDF_DOC_DECODE").unwrap_or_default();
        let parts: Vec<&str> = named.split(',').map(str::trim).collect();
        let sure = parts
            .iter()
            .find_map(|p| p.strip_prefix("sure="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5);
        let order_w = parts
            .iter()
            .find_map(|p| p.strip_prefix("order_w="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.2);
        let start: f32 = parts
            .iter()
            .find_map(|p| p.strip_prefix("start="))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5);
        Decode {
            marginal: !parts.contains(&"no_marginal"),
            vote: !parts.contains(&"no_vote"),
            joint: !parts.contains(&"no_joint"),
            order: !parts.contains(&"no_order"),
            cells: !parts.contains(&"no_cells"),
            speakers: !parts.contains(&"no_speakers"),
            order_w,
            sure,
            start: (start / (1.0 - start)).ln(),
        }
    })
}

/// The line heads' answers LEGALPDF_DOC_ORACLE_PARTS names (any of `region`, `opens`, `links`, `starts`,
/// `marked`, comma-separated), read off the gold in place of the model's, on the lines the gold knows: what each head's
/// misses cost the units it decodes. A machine-aligned gold's unmarked body (text, a quotation or a list item) keeps the
/// model's region, which that gold does not decide.
pub fn oracle_parts() -> &'static HashSet<String> {
    static PARTS: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
    PARTS.get_or_init(|| {
        std::env::var("LEGALPDF_DOC_ORACLE_PARTS")
            .unwrap_or_default()
            .split(',')
            .map(|part| part.trim().to_owned())
            .filter(|part| !part.is_empty())
            .collect()
    })
}

#[cfg_attr(not(feature = "encoder"), allow(dead_code))]
fn partial_oracle(lines: &mut Lines, gold: &[[i64; 8]], pages: &[usize]) {
    let parts = oracle_parts();
    if parts.is_empty() || gold.len() != lines.roles.len() {
        return;
    }
    let (truth, _) = gold_lines(gold, pages);
    for (k, g) in gold.iter().enumerate().filter(|(_, g)| g[0] >= 0) {
        if parts.contains("region") && g[0] != UNMARKED_BODY {
            lines.roles[k] = truth.roles[k] / 2 * 2 + lines.roles[k] % 2;
        }
        if parts.contains("opens") {
            lines.roles[k] = lines.roles[k] / 2 * 2 + truth.roles[k] % 2;
        }
        if parts.contains("starts") {
            lines.starts[k] = truth.starts[k];
        }
        if parts.contains("marked") {
            lines.marked[k] = truth.marked[k];
        }
        if parts.contains("links") {
            lines.links[k] = truth.links[k];
        }
    }
    if (parts.contains("region") || parts.contains("opens")) && !parts.contains("links") {
        for k in 0..lines.links.len() {
            let next = lines.links[k];
            if next != k {
                let (rk, rn) = ((lines.roles[k] / 2) as u8, (lines.roles[next] / 2) as u8);
                if (parts.contains("region") && rk != rn)
                    || (parts.contains("opens") && lines.roles[next] % 2 == 1)
                {
                    lines.links[k] = k;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------- the model
#[cfg(feature = "encoder")]
pub use model::Reading;
#[cfg(feature = "encoder")]
pub use model::{Reader, TextModel};

#[cfg(feature = "encoder")]
mod model {
    use super::*;
    use super::net::{softmax_rows, Meta, Net};
    use super::tensors::{read_bytes_with_metadata, Tensor};

    #[derive(Default)]
    struct TrieNode {
        edges: Vec<(u8, u32)>,
        token: Option<(u32, f32)>,
    }

    impl TrieNode {
        fn child(&self, b: u8) -> Option<u32> {
            if self.edges.len() <= 8 {
                self.edges.iter().find(|&&(eb, _)| eb == b).map(|&(_, id)| id)
            } else {
                self.edges
                    .binary_search_by_key(&b, |&(eb, _)| eb)
                    .ok()
                    .map(|idx| self.edges[idx].1)
            }
        }

        fn insert_edge(&mut self, b: u8, next: u32) {
            match self.edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                Ok(idx) => self.edges[idx].1 = next,
                Err(idx) => self.edges.insert(idx, (b, next)),
            }
        }
    }

    struct Unigram {
        nodes: Vec<TrieNode>,
        vocab_size: usize,
        unknown: u32,
        unk_score: f32,
    }

    impl Unigram {
        fn from_pieces<'a>(
            pieces: impl Iterator<Item = (&'a str, f32)>,
            unknown: u32,
        ) -> Self {
            let mut nodes = vec![TrieNode::default()];
            let mut vocab_size = 0usize;
            let mut min_score = 0.0f32;
            let mut has_score = false;
            for (id, (piece, score)) in pieces.enumerate() {
                vocab_size = id + 1;
                if id >= 2 && piece != "[PAD]" && piece != "[UNK]" && !piece.is_empty() {
                    if !has_score || score < min_score {
                        min_score = score;
                        has_score = true;
                    }
                    let mut cur = 0usize;
                    for &b in piece.as_bytes() {
                        if let Some(next) = nodes[cur].child(b) {
                            cur = next as usize;
                        } else {
                            let next = nodes.len() as u32;
                            nodes.push(TrieNode::default());
                            nodes[cur].insert_edge(b, next);
                            cur = next as usize;
                        }
                    }
                    nodes[cur].token = Some((id as u32, score));
                }
            }
            Self {
                nodes,
                vocab_size,
                unknown,
                unk_score: if has_score { min_score - 10.0 } else { -20.0 },
            }
        }

        fn from_safetensors(
            tensors: &HashMap<String, Tensor>,
            unknown: u32,
        ) -> std::result::Result<Self, String> {
            let vbytes = tensors
                .get("vocab.bytes")
                .ok_or_else(|| "missing vocab.bytes tensor".to_owned())?;
            let vlens = tensors
                .get("vocab.lens")
                .ok_or_else(|| "missing vocab.lens tensor".to_owned())?;
            let vscores = tensors
                .get("vocab.scores")
                .ok_or_else(|| "missing vocab.scores tensor".to_owned())?;
            let scores = vscores.f32s();
            if vlens.bytes.len() != scores.len() {
                return Err("vocab.lens and vocab.scores length mismatch".to_owned());
            }
            let mut at = 0usize;
            let mut pieces = Vec::with_capacity(scores.len());
            for (&len, &score) in vlens.bytes.iter().zip(&scores) {
                let end = at + usize::from(len);
                let slice = vbytes
                    .bytes
                    .get(at..end)
                    .ok_or_else(|| "vocab.bytes truncated".to_owned())?;
                let piece = std::str::from_utf8(slice)
                    .map_err(|e| format!("vocab UTF-8 error: {e}"))?;
                pieces.push((piece, score));
                at = end;
            }
            Ok(Self::from_pieces(pieces.into_iter(), unknown))
        }

        fn encode(&self, text: &str, out: &mut Vec<u32>) {
            let norm = normalize_text(text);
            if norm.is_empty() {
                return;
            }
            let mut input = String::with_capacity(norm.len() + 4);
            input.push('\u{2581}');
            for ch in norm.chars() {
                input.push(if ch == ' ' { '\u{2581}' } else { ch });
            }
            let bytes = input.as_bytes();
            let n = bytes.len();
            let mut dp = vec![(f32::NEG_INFINITY, 0usize, self.unknown); n + 1];
            dp[0] = (0.0, 0, 0);
            let mut pos = 0usize;
            while pos < n {
                let base = dp[pos].0;
                if base.is_finite() {
                    let mut cur = 0usize;
                    let mut at = pos;
                    while at < n {
                        let Some(next) = self.nodes[cur].child(bytes[at]) else {
                            break;
                        };
                        cur = next as usize;
                        at += 1;
                        if let Some((id, score)) = self.nodes[cur].token {
                            let cand = base + score;
                            if cand > dp[at].0 {
                                dp[at] = (cand, pos, id);
                            }
                        }
                    }
                    let char_len = input[pos..].chars().next().map_or(1, char::len_utf8);
                    let next_pos = pos + char_len;
                    let cand = base + self.unk_score;
                    if cand > dp[next_pos].0 {
                        dp[next_pos] = (cand, pos, self.unknown);
                    }
                }
                pos += input[pos..].chars().next().map_or(1, char::len_utf8);
            }
            let start = out.len();
            let mut cur = n;
            while cur > 0 {
                let (_, prev, id) = dp[cur];
                if id != self.unknown && id != 0 && (id as usize) < self.vocab_size {
                    out.push(id);
                }
                if prev >= cur {
                    break;
                }
                cur = prev;
            }
            out[start..].reverse();
        }
    }

    fn normalize_text(input: &str) -> String {
        let mut out = String::with_capacity(input.len() + 8);
        let mut prev_space = true;
        let push_char = |out: &mut String, prev_space: &mut bool, ch: char| {
            let is_punct = matches!(
                ch,
                '!' | '"'
                    | '#'
                    | '$'
                    | '%'
                    | '&'
                    | '\''
                    | '('
                    | ')'
                    | '*'
                    | '+'
                    | ','
                    | '-'
                    | '.'
                    | '/'
                    | ':'
                    | ';'
                    | '<'
                    | '='
                    | '>'
                    | '?'
                    | '@'
                    | '['
                    | '\\'
                    | ']'
                    | '^'
                    | '_'
                    | '`'
                    | '{'
                    | '|'
                    | '}'
                    | '~'
            );
            if ch == ' ' {
                if !*prev_space {
                    out.push(' ');
                    *prev_space = true;
                }
            } else if is_punct {
                if !*prev_space {
                    out.push(' ');
                }
                out.push(ch);
                out.push(' ');
                *prev_space = true;
            } else {
                out.push(ch);
                *prev_space = false;
            }
        };
        let push_str = |out: &mut String, prev_space: &mut bool, s: &str| {
            for c in s.chars() {
                push_char(out, prev_space, c);
            }
        };
        for ch in input.chars() {
            match ch {
                '\u{0000}'..='\u{0008}'
                | '\u{000E}'..='\u{001B}'
                | '\u{007F}'
                | '\u{200B}'..='\u{200D}'
                | '\u{FEFF}' => {}
                '\t'
                | '\n'
                | '\u{000B}'..='\u{000D}'
                | '\u{001C}'..='\u{001F}'
                | ' '
                | '\u{00A0}'
                | '\u{1680}'
                | '\u{2000}'..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}' => push_char(&mut out, &mut prev_space, ' '),
                '\u{00B2}' => push_char(&mut out, &mut prev_space, '2'),
                '\u{00B3}' => push_char(&mut out, &mut prev_space, '3'),
                '\u{00B9}' => push_char(&mut out, &mut prev_space, '1'),
                '\u{00BC}' => push_str(&mut out, &mut prev_space, "1/4"),
                '\u{00BD}' => push_str(&mut out, &mut prev_space, "1/2"),
                '\u{00BE}' => push_str(&mut out, &mut prev_space, "3/4"),
                '\u{2026}' => push_str(&mut out, &mut prev_space, "..."),
                '\u{2116}' => push_str(&mut out, &mut prev_space, "No"),
                '\u{2122}' => push_str(&mut out, &mut prev_space, "TM"),
                '\u{FB00}' => push_str(&mut out, &mut prev_space, "ff"),
                '\u{FB01}' => push_str(&mut out, &mut prev_space, "fi"),
                '\u{FB02}' => push_str(&mut out, &mut prev_space, "fl"),
                '\u{FB03}' => push_str(&mut out, &mut prev_space, "ffi"),
                '\u{FB04}' => push_str(&mut out, &mut prev_space, "ffl"),
                '\u{FF01}'..='\u{FF5E}' => {
                    if let Some(mapped) = char::from_u32(ch as u32 - 0xFEE0) {
                        push_char(&mut out, &mut prev_space, mapped);
                    }
                }
                other => push_char(&mut out, &mut prev_space, other),
            }
        }
        if out.ends_with(' ') {
            out.pop();
        }
        out
    }

    struct Embeddings4 {
        dim: usize,
        packed_dim: usize,
        q: Vec<u8>,
        min: Vec<f32>,
        scale: Vec<f32>,
    }

    impl Embeddings4 {
        fn from_tensors(
            tensors: &HashMap<String, Tensor>,
            vocab_size: usize,
            dim: usize,
        ) -> std::result::Result<Self, String> {
            let tq = tensors
                .get("text.q")
                .ok_or_else(|| "missing text.q tensor".to_owned())?;
            let tmin = tensors
                .get("text.min")
                .ok_or_else(|| "missing text.min tensor".to_owned())?;
            let tscale = tensors
                .get("text.scale")
                .ok_or_else(|| "missing text.scale tensor".to_owned())?;
            let packed_dim = dim / 2;
            if dim == 0
                || dim % 2 != 0
                || tq.shape != [vocab_size, packed_dim]
                || tq.bytes.len() != vocab_size * packed_dim
            {
                return Err(format!("text.q shape mismatch for vocab={vocab_size}, dim={dim}"));
            }
            let min = tmin.f32s();
            let scale = tscale.f32s();
            if min.len() != vocab_size || scale.len() != vocab_size {
                return Err("text.min/text.scale length mismatch".to_owned());
            }
            Ok(Self {
                dim,
                packed_dim,
                q: tq.bytes.clone(),
                min,
                scale,
            })
        }

        fn accum_into(&self, id: u32, dst: &mut [f32]) {
            let idx = id as usize;
            if idx >= self.min.len() {
                return;
            }
            let mn = self.min[idx];
            let sc = self.scale[idx];
            let row = &self.q[idx * self.packed_dim..(idx + 1) * self.packed_dim];
            for (k, &byte) in row.iter().enumerate() {
                dst[2 * k] += mn + sc * f32::from(byte & 0x0F);
                dst[2 * k + 1] += mn + sc * f32::from(byte >> 4);
            }
        }

        fn write_into(&self, id: u32, dst: &mut [f32]) {
            let idx = id as usize;
            if idx >= self.min.len() {
                dst.fill(0.0);
                return;
            }
            let mn = self.min[idx];
            let sc = self.scale[idx];
            let row = &self.q[idx * self.packed_dim..(idx + 1) * self.packed_dim];
            for (k, &byte) in row.iter().enumerate() {
                dst[2 * k] = mn + sc * f32::from(byte & 0x0F);
                dst[2 * k + 1] = mn + sc * f32::from(byte >> 4);
            }
        }
    }

    /// Pure-Rust Unigram tokenizer and 4-bit asymmetric embedding table loaded from `doc.safetensors`
    /// (or a legacy Unigram `tokenizer.json` folder when tokenizing training dumps).
    pub struct TextModel {
        unigram: Unigram,
        embeddings: Option<Embeddings4>,
        normalize: bool,
    }

    fn resolve_bundle_path(path: &Path) -> PathBuf {
        if path.is_file() {
            path.to_path_buf()
        } else {
            path.join("doc.safetensors")
        }
    }

    impl TextModel {
        pub fn load(path: &Path) -> std::result::Result<Self, String> {
            let bundle = resolve_bundle_path(path);
            if bundle.is_file() {
                let bytes = std::fs::read(&bundle)
                    .map_err(|e| format!("{}: {e}", bundle.display()))?;
                return Self::load_bytes(&bytes);
            }
            // Training dumps (`LEGALPDF_DOC_TEXT`) may supply a folder of `docparse.json` + Unigram `tokenizer.json`.
            #[derive(serde::Deserialize)]
            struct Fields {
                normalize: bool,
            }
            #[derive(serde::Deserialize)]
            struct TokJson {
                model: TokModel,
            }
            #[derive(serde::Deserialize)]
            struct TokModel {
                unk_id: Option<u32>,
                vocab: Vec<(String, f32)>,
            }
            let fields: Fields = serde_json::from_str(
                &std::fs::read_to_string(path.join("docparse.json"))
                    .map_err(|e| format!("docparse.json: {e}"))?,
            )
            .map_err(|e| format!("docparse.json: {e}"))?;
            let tok: TokJson = serde_json::from_str(
                &std::fs::read_to_string(path.join("tokenizer.json"))
                    .map_err(|e| format!("tokenizer.json: {e}"))?,
            )
            .map_err(|e| format!("tokenizer.json: {e}"))?;
            let unknown = tok.model.unk_id.unwrap_or(1);
            Ok(Self {
                unigram: Unigram::from_pieces(
                    tok.model.vocab.iter().map(|(s, p)| (s.as_str(), *p)),
                    unknown,
                ),
                embeddings: None,
                normalize: fields.normalize,
            })
        }

        pub fn load_bytes(bytes: &[u8]) -> std::result::Result<Self, String> {
            let (tensors, metadata) =
                read_bytes_with_metadata(bytes).map_err(|e| format!("doc.safetensors: {e}"))?;
            let config = metadata
                .get("config")
                .ok_or_else(|| "doc.safetensors metadata missing config".to_owned())?;
            let meta: Meta =
                serde_json::from_str(config).map_err(|e| format!("config JSON: {e}"))?;
            Self::from_tensors(&tensors, &meta)
        }

        fn from_tensors(
            tensors: &HashMap<String, Tensor>,
            meta: &Meta,
        ) -> std::result::Result<Self, String> {
            let unigram = Unigram::from_safetensors(tensors, meta.unknown as u32)?;
            let embeddings = Embeddings4::from_tensors(tensors, meta.vocab_size, meta.text_dim)?;
            Ok(Self {
                unigram,
                embeddings: Some(embeddings),
                normalize: meta.normalize,
            })
        }

        /// Each text's vector (`parts = 1`: mean; `parts = 3`: `[mean, first, last]`),
        /// L2-normalized independently per `dim` slice when `normalize` is set; a line of no tokens nought.
        pub fn vectors(
            &self,
            texts: &[&str],
            dim: usize,
            parts: usize,
        ) -> std::result::Result<Vec<f32>, String> {
            let (tokens, counts) = self.tokens(texts)?;
            self.vectors_of(&tokens, &counts, dim, parts)
        }

        /// Each line's vector from precomputed token IDs (`counts` of them a line, end to end).
        pub fn vectors_of(
            &self,
            tokens: &[u32],
            counts: &[usize],
            dim: usize,
            parts: usize,
        ) -> std::result::Result<Vec<f32>, String> {
            let emb = self
                .embeddings
                .as_ref()
                .ok_or_else(|| "text model was loaded without embeddings".to_owned())?;
            if emb.dim != dim {
                return Err(format!("embedding dim is {}, requested {dim}", emb.dim));
            }
            let parts = parts.max(1);
            let stride = parts * dim;
            let mut out = vec![0f32; counts.len() * stride];
            let norm_slice = |s: &mut [f32]| {
                if self.normalize {
                    let norm = s.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-32;
                    s.iter_mut().for_each(|x| *x /= norm);
                }
            };
            let mut at = 0usize;
            for (line, &count) in counts.iter().enumerate() {
                let row = &mut out[line * stride..(line + 1) * stride];
                for &token in &tokens[at..at + count] {
                    emb.accum_into(token, &mut row[..dim]);
                }
                let mean = count.max(1) as f32;
                row[..dim].iter_mut().for_each(|x| *x /= mean);
                norm_slice(&mut row[..dim]);
                if parts >= 3 && count > 0 {
                    emb.write_into(tokens[at], &mut row[dim..2 * dim]);
                    norm_slice(&mut row[dim..2 * dim]);
                    emb.write_into(tokens[at + count - 1], &mut row[2 * dim..3 * dim]);
                    norm_slice(&mut row[2 * dim..3 * dim]);
                }
                at += count;
            }
            Ok(out)
        }

        /// Tokenize each line into Unigram token IDs (omitting `[PAD]` and `[UNK]`) and per-line token counts.
        pub fn tokens(
            &self,
            texts: &[&str],
        ) -> std::result::Result<(Vec<u32>, Vec<usize>), String> {
            let (mut tokens, mut counts) = (Vec::new(), Vec::with_capacity(texts.len()));
            for &text in texts {
                let before = tokens.len();
                self.unigram.encode(text, &mut tokens);
                counts.push(tokens.len() - before);
            }
            Ok((tokens, counts))
        }

        /// Dequantized `dim`-wide embedding vectors for each token ID in `tokens`.
        pub fn token_embeddings(
            &self,
            tokens: &[u32],
            dim: usize,
        ) -> std::result::Result<Vec<f32>, String> {
            let emb = self
                .embeddings
                .as_ref()
                .ok_or_else(|| "text model was loaded without embeddings".to_owned())?;
            if emb.dim != dim {
                return Err(format!("embedding dim is {}, requested {dim}", emb.dim));
            }
            let mut out = vec![0.0f32; tokens.len() * dim];
            for (k, &tok) in tokens.iter().enumerate() {
                emb.write_into(tok, &mut out[k * dim..(k + 1) * dim]);
            }
            Ok(out)
        }
    }

    const CONTEXT: usize = 4 * 40 + 2 + SHAPE;
    const BYTE: f32 = 8.0 / 127.0;

    /// What Detect reads of each line from the parser's bytes (`docparse.Context`): its own features, those of the two
    /// lines before and after it in reading order within its document (`0..20` and `72..92` of each; -8 past the
    /// document's edges), whether the lines before and after are on its page, and its document's shape, padded to `l_pad`.
    fn context_features(doc: &Reading, n: usize, l_pad: usize) -> Vec<f32> {
        let width = WIDTH + CONTEXT;
        let mut out = vec![0f32; l_pad * width];
        let (own, pages, shape) = (&doc.inputs.own, &doc.inputs.pages, &doc.inputs.shape);
        let shape_scaled: [f32; SHAPE] = std::array::from_fn(|s| f32::from(shape[s]) * BYTE);
        for i in 0..n {
            let row = &mut out[i * width..(i + 1) * width];
            for (dst, &b) in row[..WIDTH]
                .iter_mut()
                .zip(&own[i * WIDTH..(i + 1) * WIDTH])
            {
                *dst = f32::from(b) * BYTE;
            }
            let mut col = WIDTH;
            for offset in [-1isize, 1, -2, 2] {
                let other = i as isize + offset;
                if other >= 0 && (other as usize) < n {
                    let src = &own[other as usize * WIDTH..(other as usize + 1) * WIDTH];
                    for &b in src[0..20].iter().chain(&src[72..92]) {
                        row[col] = f32::from(b) * BYTE;
                        col += 1;
                    }
                } else {
                    row[col..col + 40].fill(-8.0);
                    col += 40;
                }
            }
            row[col] = if i > 0 && pages[i - 1] == pages[i] {
                1.0
            } else {
                0.0
            };
            row[col + 1] = if i + 1 < n && pages[i + 1] == pages[i] {
                1.0
            } else {
                0.0
            };
            row[col + 2..col + 2 + SHAPE].copy_from_slice(&shape_scaled);
        }
        out
    }

    /// DOC's stages loaded from a single `doc.safetensors` bundle, completely pure-Rust and runtime-free.
    pub struct Reader {
        threads: usize,
        times: bool,
        text: TextModel,
        net: Net,
        meta: Meta,
    }

    fn argmax(row: &[f32]) -> usize {
        row.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &x)| {
                if x > best.1 {
                    (i, x)
                } else {
                    best
                }
            })
            .0
    }

    /// A document as DOC reads it: its inputs (`inputs::Inputs`), its line table and line views, its lines' texts, and
    /// the gold's rows where the partial oracle reads them.
    pub struct Reading<'a> {
        pub inputs: &'a super::inputs::Inputs,
        pub table: &'a LineTable,
        pub views: &'a [LineView<'a>],
        pub texts: &'a [&'a str],
        pub gold: Option<&'a [[i64; 8]]>,
    }

    /// A document's lines read in, before Detect (`Reader::begin`).
    struct Begun {
        n: usize,
        text: Vec<f32>,
        tokens: Vec<u32>,
        tok_counts: Vec<usize>,
        anchors: Vec<i64>,
        t0: Vec<f32>,
        /// Each page's lines, in reading order.
        runs: Vec<(usize, usize)>,
    }

    /// Outputs of Detect + line-pair spatial compatibility for one document (`n` real lines).
    struct Detected {
        states: Vec<f32>,
        role: Vec<f32>,
        flags: Vec<f32>,
        succ_q: Vec<f32>,
        succ_k: Vec<f32>,
        pred_q: Vec<f32>,
        pred_k: Vec<f32>,
        table_col: Vec<f32>,
        speaker: Vec<f32>,
        near_succ: Vec<f32>,
        near_pred: Vec<f32>,
        window: usize,
    }

    fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    impl Reader {
        /// Load the pure-Rust DOC bundle from `path` (either `doc.safetensors` directly or its parent directory).
        pub fn load(
            path: &Path,
            _runtime: Option<&Path>,
            times: bool,
            threads: usize,
        ) -> std::result::Result<Self, String> {
            let bundle = resolve_bundle_path(path);
            let bytes = std::fs::read(&bundle).map_err(|e| format!("{}: {e}", bundle.display()))?;
            Self::load_bytes(&bytes, times, threads)
        }

        /// Load the pure-Rust DOC bundle directly from in-memory `doc.safetensors` bytes (ideal for WASM).
        pub fn load_bytes(
            bytes: &[u8],
            times: bool,
            threads: usize,
        ) -> std::result::Result<Self, String> {
            let (tensors, metadata) =
                read_bytes_with_metadata(bytes).map_err(|e| format!("doc.safetensors: {e}"))?;
            let config = metadata
                .get("config")
                .ok_or_else(|| "doc.safetensors metadata missing config".to_owned())?;
            let meta: Meta =
                serde_json::from_str(config).map_err(|e| format!("doc.safetensors config: {e}"))?;
            if meta.width != WIDTH || meta.classes != CLASSES {
                return Err(format!(
                    "doc.safetensors reads {} features and {} classes; the parser has {WIDTH} and {CLASSES}",
                    meta.width, meta.classes
                ));
            }
            let text = TextModel::from_tensors(&tensors, &meta)?;
            let net = Net::from_tensors(&tensors, &meta)?;
            Ok(Self {
                threads: threads.max(1),
                times,
                text,
                net,
                meta,
            })
        }

        /// The text model the reader reads the lines' texts with.
        pub fn text(&self) -> &TextModel {
            &self.text
        }

        /// The document's moves, a line each in reading order.
        pub fn read(
            &self,
            inputs: &super::inputs::Inputs,
            table: &LineTable,
            views: &[LineView],
            texts: &[&str],
            gold: Option<&[[i64; 8]]>,
        ) -> std::result::Result<Vec<Move>, String> {
            self.read_many(&[Reading {
                inputs,
                table,
                views,
                texts,
                gold,
            }])
            .pop()
            .unwrap_or_else(|| Ok(Vec::new()))
        }

        /// Each document's moves through pure-Rust Detect, Order, and Construct stages.
        pub fn read_many(
            &self,
            docs: &[Reading],
        ) -> Vec<std::result::Result<Vec<Move>, String>> {
            let (m, mut laps, mut total_lines) = (&self.meta, [0.0f64; 4], 0usize);
            if ROW != m.row_width {
                return docs
                    .iter()
                    .map(|_| {
                        Err(format!(
                            "the stylesheet's rows are {ROW} wide; doc.safetensors says {}",
                            m.row_width
                        ))
                    })
                    .collect();
            }
            let block = m.line_block.max(1);
            let window = m.line_window.clamp(1, 16);
            let mut results = Vec::with_capacity(docs.len());
            for doc in docs {
                let doc_start = std::time::Instant::now();
                let mut at = doc_start;
                let begun = match self.begin(doc) {
                    Ok(b) => b,
                    Err(e) => {
                        results.push(Err(e));
                        continue;
                    }
                };
                laps[0] += at.elapsed().as_secs_f64();
                at = std::time::Instant::now();
                if begun.n == 0 {
                    results.push(Ok(Vec::new()));
                    continue;
                }
                let n = begun.n;
                total_lines += n;
                let l_pad = n.div_ceil(block) * block;
                let features = context_features(doc, n, l_pad);
                laps[1] += at.elapsed().as_secs_f64();
                at = std::time::Instant::now();

                let text_width = m.text_dim * m.text_parts.max(1);
                let mut text = vec![0f32; l_pad * text_width];
                text[..n * text_width].copy_from_slice(&begun.text);
                let mut boxes = vec![0f32; l_pad * 4];
                boxes[..n * 4].copy_from_slice(&doc.inputs.boxes[..n * 4]);
                let doc_pages: Vec<i64> = (0..l_pad)
                    .map(|i| if i < n { doc.inputs.pages[i] as i64 } else { -1 })
                    .collect();
                let mut anchors = vec![0i64; l_pad];
                anchors[..n].copy_from_slice(&begun.anchors);
                let mut t0 = vec![0f32; l_pad * T0];
                t0[..n * T0].copy_from_slice(&begun.t0);
                let valid: Vec<bool> = (0..l_pad).map(|i| i < n).collect();
                let mut templates = vec![0i64; l_pad];
                templates[..n].copy_from_slice(&doc.inputs.templates[..n]);
                let rows = if doc.inputs.rows.is_empty() {
                    std::borrow::Cow::Owned(vec![0.0f32; ROW])
                } else {
                    std::borrow::Cow::Borrowed(&doc.inputs.rows[..])
                };
                let num_templates = rows.len() / ROW;

                let tok_vecs = if self.net.has_tok_seq() && !begun.tokens.is_empty() {
                    match self.text.token_embeddings(&begun.tokens, m.text_dim) {
                        Ok(v) => v,
                        Err(e) => {
                            results.push(Err(e));
                            continue;
                        }
                    }
                } else {
                    Vec::new()
                };
                let det_out = self.net.run_detect(
                    &features,
                    &text,
                    &tok_vecs,
                    &begun.tok_counts,
                    &boxes,
                    &doc_pages,
                    &anchors,
                    &t0,
                    &valid,
                    &templates,
                    &rows,
                    n,
                    l_pad,
                    num_templates,
                    m,
                    self.threads,
                );
                laps[2] += at.elapsed().as_secs_f64();
                at = std::time::Instant::now();

                let (mut pair_i, mut pair_j) = (Vec::new(), Vec::new());
                for &(start, end) in &begun.runs {
                    for i in start..end {
                        for j in i..=(i + window).min(end - 1) {
                            pair_i.push(i as i64);
                            pair_j.push(j as i64);
                        }
                    }
                }
                let (near_succ, near_pred) =
                    self.net.run_spatial(&doc.inputs.boxes[..n * 4], &pair_i, &pair_j);
                laps[3] += at.elapsed().as_secs_f64();
                let detected = Detected {
                    states: det_out.states,
                    role: det_out.role,
                    flags: det_out.flags,
                    succ_q: det_out.succ_q,
                    succ_k: det_out.succ_k,
                    pred_q: det_out.pred_q,
                    pred_k: det_out.pred_k,
                    table_col: det_out.table_col,
                    speaker: det_out.speaker,
                    near_succ,
                    near_pred,
                    window,
                };
                let embedded = doc_start.elapsed().as_secs_f64();
                results.push(self.rest(doc, &begun, detected, embedded));
            }
            if self.times {
                eprintln!(
                    "group times: {} documents {total_lines} lines; texts {:.3}s context {:.3}s detect {:.3}s spatial {:.3}s",
                    docs.len(), laps[0], laps[1], laps[2], laps[3]
                );
            }
            results
        }

        /// A document's lines read in, as Detect reads them: its texts' vectors, its pages' lines, its anchors and t0.
        fn begin(&self, doc: &Reading) -> std::result::Result<Begun, String> {
            let (inputs, n) = (doc.inputs, doc.views.len());
            let runs: Vec<(usize, usize)> = inputs.pages[..n]
                .chunk_by(|a, b| a == b)
                .scan(0, |end, run| {
                    *end += run.len();
                    Some((*end - run.len(), *end))
                })
                .collect();
            let (tokens, tok_counts, text) = if n == 0 {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                let (tokens, tok_counts) = self.text.tokens(&doc.texts[..n])?;
                let text = self
                    .text
                    .vectors_of(&tokens, &tok_counts, self.meta.text_dim, self.meta.text_parts)?;
                (tokens, tok_counts, text)
            };
            Ok(Begun {
                n,
                text,
                tokens,
                tok_counts,
                anchors: inputs.anchors.iter().map(|&a| i64::from(a)).collect(),
                t0: inputs.t0.iter().map(|&v| f32::from(v)).collect(),
                runs,
            })
        }

        /// A document's reading from Detect's outputs on: its lines' roles, flags and links, its regions, Order over
        /// them and the trees.
        fn rest(
            &self,
            doc: &Reading,
            begun: &Begun,
            det: Detected,
            embedded: f64,
        ) -> std::result::Result<Vec<Move>, String> {
            let (inputs, table, views, texts, gold) =
                (doc.inputs, doc.table, doc.views, doc.texts, doc.gold);
            let (n, runs) = (begun.n, &begun.runs);
            let d = self.meta.d;
            let link_dim = self.meta.link_dim.max(1);
            let pages = &inputs.pages;
            let boxes = &inputs.boxes;
            let (anchors, templates) = (&begun.anchors, &inputs.templates);
            let states = &det.states;
            let mut stages = [embedded, 0.0, 0.0, 0.0, 0.0];
            let mut lap = |stage: usize, since: &mut std::time::Instant| {
                stages[stage] += since.elapsed().as_secs_f64();
                *since = std::time::Instant::now();
            };
            let mut since = std::time::Instant::now();
            let mut lines = Lines {
                roles: vec![0; n],
                marked: vec![false; n],
                starts: vec![false; n],
                links: (0..n).collect(),
            };
            let decode = decode_options();
            let mut type_probs = vec![0f32; if decode.vote || decode.joint { n * 17 } else { 0 }];
            let mut p_opens = vec![0f32; if decode.joint { n } else { 0 }];
            let softmax_into = |src: &[f32], dst: &mut [f32]| {
                let top = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0f32;
                for (d, &s) in dst.iter_mut().zip(src) {
                    let e = (s - top).exp();
                    *d = e;
                    total += e;
                }
                let inv = total.recip();
                for d in dst.iter_mut() {
                    *d *= inv;
                }
            };
            let mut at_pair = 0usize;
            let role_crf = self.net.role_crf();
            for &(start, end) in runs {
                let l = end - start;
                if let Some((trans, start_b)) = role_crf {
                    // Linear-chain CRF Viterbi decoding + Forward-Backward marginals over page lines.
                    let mut v = vec![0.0f32; CLASSES];
                    let mut v_next = vec![0.0f32; CLASSES];
                    let mut bp = vec![0u8; l * CLASSES];
                    for c in 0..CLASSES {
                        v[c] = start_b[c] + det.role[start * CLASSES + c];
                    }
                    for t in 1..l {
                        let emit = &det.role[(start + t) * CLASSES..(start + t + 1) * CLASSES];
                        for cur in 0..CLASSES {
                            let mut best_p = 0usize;
                            let mut best_s = f32::NEG_INFINITY;
                            for prev in 0..CLASSES {
                                let cand = v[prev] + trans[prev * CLASSES + cur];
                                if cand > best_s {
                                    best_s = cand;
                                    best_p = prev;
                                }
                            }
                            v_next[cur] = best_s + emit[cur];
                            bp[t * CLASSES + cur] = best_p as u8;
                        }
                        v.copy_from_slice(&v_next);
                    }
                    let mut cur = argmax(&v);
                    lines.roles[start + l - 1] = cur;
                    for t in (1..l).rev() {
                        cur = usize::from(bp[t * CLASSES + cur]);
                        lines.roles[start + t - 1] = cur;
                    }
                    if decode.vote || decode.joint {
                        let mut alpha = vec![0.0f32; l * CLASSES];
                        let mut beta = vec![0.0f32; l * CLASSES];
                        for c in 0..CLASSES {
                            alpha[c] = start_b[c] + det.role[start * CLASSES + c];
                        }
                        let mut buf = [0.0f32; CLASSES];
                        let lse = |xs: &[f32]| -> f32 {
                            let top = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            top + xs.iter().map(|&x| (x - top).exp()).sum::<f32>().ln()
                        };
                        for t in 1..l {
                            let emit = &det.role[(start + t) * CLASSES..(start + t + 1) * CLASSES];
                            for cur in 0..CLASSES {
                                for prev in 0..CLASSES {
                                    buf[prev] = alpha[(t - 1) * CLASSES + prev] + trans[prev * CLASSES + cur];
                                }
                                alpha[t * CLASSES + cur] = lse(&buf) + emit[cur];
                            }
                        }
                        for t in (0..l.saturating_sub(1)).rev() {
                            let emit1 = &det.role[(start + t + 1) * CLASSES..(start + t + 2) * CLASSES];
                            for prev in 0..CLASSES {
                                for cur in 0..CLASSES {
                                    buf[cur] = trans[prev * CLASSES + cur]
                                        + emit1[cur]
                                        + beta[(t + 1) * CLASSES + cur];
                                }
                                beta[t * CLASSES + prev] = lse(&buf);
                            }
                        }
                        for t in 0..l {
                            for c in 0..CLASSES {
                                buf[c] = alpha[t * CLASSES + c] + beta[t * CLASSES + c];
                            }
                            let probs = softmax_rows(&buf, CLASSES);
                            for r in 0..17 {
                                type_probs[(start + t) * 17 + r] = probs[r * 2] + probs[r * 2 + 1];
                            }
                            if decode.joint {
                                p_opens[start + t] = (1..17).map(|r| probs[r * 2 + 1]).sum();
                            }
                        }
                    }
                    for i in 0..l {
                        (lines.marked[start + i], lines.starts[start + i]) = (
                            det.flags[(start + i) * 2] > 0.0,
                            det.flags[(start + i) * 2 + 1] > decode.start,
                        );
                    }
                } else {
                    for i in 0..l {
                        let scores = &det.role[(start + i) * CLASSES..(start + i + 1) * CLASSES];
                        lines.roles[start + i] = if decode.marginal || decode.vote || decode.joint {
                            // Each region type's probability (opening and going on summed) and the opening's (over the types).
                            let probs = softmax_rows(scores, CLASSES);
                            let types: Vec<f32> =
                                (0..17).map(|r| probs[r * 2] + probs[r * 2 + 1]).collect();
                            let opens: f32 = (1..17).map(|r| probs[r * 2 + 1]).sum();
                            if decode.vote || decode.joint {
                                type_probs[(start + i) * 17..(start + i + 1) * 17]
                                    .copy_from_slice(&types);
                            }
                            if decode.joint {
                                p_opens[start + i] = opens;
                            }
                            if decode.marginal {
                                argmax(&types) * 2 + usize::from(opens > 0.5)
                            } else {
                                argmax(scores)
                            }
                        } else {
                            argmax(scores)
                        };
                        (lines.marked[start + i], lines.starts[start + i]) = (
                            det.flags[(start + i) * 2] > 0.0,
                            det.flags[(start + i) * 2 + 1] > decode.start,
                        );
                    }
                }
                let w_stride = det.window + 1;
                let mut pred_terms = vec![self.meta.line_far[1]; l * w_stride];
                let mut succ_probs = vec![0f32; l * w_stride];
                let mut row_buf = Vec::with_capacity(w_stride);
                for i in 0..l {
                    row_buf.clear();
                    let j_end = (i + det.window).min(l - 1);
                    let qi = &det.succ_q[(start + i) * link_dim..(start + i + 1) * link_dim];
                    for j in i..=j_end {
                        let kj = &det.succ_k[(start + j) * link_dim..(start + j + 1) * link_dim];
                        row_buf.push(dot_slice(qi, kj) + det.near_succ[at_pair]);
                        let j_start = j.saturating_sub(det.window);
                        pred_terms[j * w_stride + (i - j_start)] = det.near_pred[at_pair];
                        at_pair += 1;
                    }
                    let span = j_end - i + 1;
                    softmax_into(
                        &row_buf,
                        &mut succ_probs[i * w_stride..i * w_stride + span],
                    );
                }
                let mut pred_probs = vec![0f32; l * w_stride];
                for j in 0..l {
                    row_buf.clear();
                    let i_start = j.saturating_sub(det.window);
                    let qj = &det.pred_q[(start + j) * link_dim..(start + j + 1) * link_dim];
                    for (k, i) in (i_start..=j).enumerate() {
                        let ki = &det.pred_k[(start + i) * link_dim..(start + i + 1) * link_dim];
                        row_buf.push(dot_slice(qj, ki) + pred_terms[j * w_stride + k]);
                    }
                    let span = j - i_start + 1;
                    softmax_into(
                        &row_buf,
                        &mut pred_probs[j * w_stride..j * w_stride + span],
                    );
                }
                if decode.joint {
                    let mut candidates: Vec<(usize, usize)> = Vec::new();
                    for i in 0..l {
                        let j_end = (i + det.window).min(l - 1);
                        if let Some(best_j) = (i + 1..=j_end).max_by(|&a, &b| {
                            succ_probs[i * w_stride + (a - i)]
                                .total_cmp(&succ_probs[i * w_stride + (b - i)])
                        }) {
                            candidates.push((i, best_j));
                        }
                    }
                    for j in 1..l {
                        let i_start = j.saturating_sub(det.window);
                        if let Some(best_i) = (i_start..j).max_by(|&a, &b| {
                            pred_probs[j * w_stride + (a - i_start)]
                                .total_cmp(&pred_probs[j * w_stride + (b - i_start)])
                        }) {
                            candidates.push((best_i, j));
                        }
                    }
                    candidates.sort_unstable();
                    candidates.dedup();
                    let clamp_p = |x: f32| x.clamp(1e-6, 1.0 - 1e-6);
                    let strict = |r: u8| !(BODY.contains(&r) && r != TABLE);
                    let mut edges: Vec<(usize, usize, f32)> = candidates
                        .into_iter()
                        .filter_map(|(i, j)| {
                            let (a, b) = (start + i, start + j);
                            let (ra, rb) = ((lines.roles[a] / 2) as u8, (lines.roles[b] / 2) as u8);
                            if ra == 0 || rb == 0 || ((strict(ra) || strict(rb)) && ra != rb) {
                                return None;
                            }
                            if (ra == MARGINAL_NOTE || rb == MARGINAL_NOTE) && j > i + 3 {
                                return None;
                            }
                            if rb == TABLE && j > i + 1 && p_opens[b] > 0.30 {
                                return None;
                            }
                            let j_start = j.saturating_sub(det.window);
                            let link_lo = (clamp_p(succ_probs[i * w_stride + (j - i)])
                                / clamp_p(succ_probs[i * w_stride]))
                            .ln()
                                + (clamp_p(pred_probs[j * w_stride + (i - j_start)])
                                    / clamp_p(pred_probs[j * w_stride + (j - j_start)]))
                                .ln();
                            if link_lo < -0.5 {
                                return None;
                            }
                            let same_role = (1..17)
                                .map(|r| type_probs[a * 17 + r] * type_probs[b * 17 + r])
                                .sum::<f32>()
                                .clamp(1e-6, 1.0);
                            let open_lo = ((1.0 - clamp_p(p_opens[b])) / clamp_p(p_opens[b]))
                                .ln()
                                .clamp(-2.5, 2.0);
                            let score = link_lo + 0.5 * open_lo + 0.5 * same_role.ln();
                            (score > 0.0).then_some((i, j, score))
                        })
                        .collect();
                    edges.sort_by(|a, b| {
                        b.2.total_cmp(&a.2)
                            .then_with(|| a.0.cmp(&b.0))
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    let (mut out_used, mut in_used) = (vec![false; l], vec![false; l]);
                    for (i, j, _) in edges {
                        if !out_used[i] && !in_used[j] {
                            out_used[i] = true;
                            in_used[j] = true;
                            lines.links[start + i] = start + j;
                        }
                    }
                } else {
                    // Legacy mode (`no_joint`): link both heads choose, or successor's sure one; none into opening role.
                    for i in 0..l {
                        let j_end = (i + det.window).min(l - 1);
                        let next =
                            i + argmax(&succ_probs[i * w_stride..i * w_stride + (j_end - i + 1)]);
                        let next_start = next.saturating_sub(det.window);
                        let back = next_start
                            + argmax(
                                &pred_probs[next * w_stride..next * w_stride + (next - next_start + 1)],
                            );
                        if next != i
                            && (back == i || succ_probs[i * w_stride + (next - i)] > decode.sure)
                            && lines.roles[start + next] % 2 == 0
                        {
                            lines.links[start + i] = start + next;
                        }
                    }
                }
            }
            lap(1, &mut since);
            margin_links(&mut lines.links, &table.margin_rows, views);
            // A line t0 reads opening a numbered paragraph on a number it prints opens on that marker.
            lines.marked.iter_mut().enumerate().for_each(|(k, marked)| {
                *marked |= views[k]
                    .count()
                    .is_some_and(|number| views[k].readings().iter().any(|r| r.value == number))
            });
            if let Some(gold) = gold {
                partial_oracle(&mut lines, gold, pages);
            }
            let oracle_region = gold.is_some() && oracle_parts().contains("region");
            if !oracle_region {
                clamp_mid_page_notes(&mut lines, &mut type_probs, pages, boxes, views, texts);
            }
            let mut regions = Regions::of(&lines);
            if decode.vote && !oracle_region {
                regions.vote(&type_probs);
            }
            let count = regions.read.len();
            if count == 0 {
                return Ok(moves_of(
                    &lines,
                    &regions,
                    &Units {
                        before: Vec::new(),
                        level: Vec::new(),
                        note: Vec::new(),
                    },
                    views,
                    texts,
                    None,
                ));
            }
            // Order over the regions read.
            let of_line = regions.of_lines(n);
            let in_read = || (0..n).filter(|&k| of_line[k] != usize::MAX);
            let line_states: Vec<f32> = in_read()
                .flat_map(|k| states[k * d..(k + 1) * d].iter().copied())
                .collect();
            let line_region: Vec<i64> = in_read().map(|k| of_line[k] as i64).collect();
            let mut region_boxes = region_boxes(&boxes, in_read().map(|k| (k, of_line[k])), count);
            let mut marks: Vec<HashSet<u32>> = vec![HashSet::new(); count];
            for k in in_read() {
                let i = of_line[k];
                if REFERRING.contains(&regions.role(i)) {
                    marks[i].extend(views[k].references().iter().map(|&(v, ..)| v));
                }
            }
            let mut region_pages: Vec<i64> =
                regions.firsts.iter().map(|&k| pages[k] as i64).collect();
            let number: Vec<Option<u32>> = regions
                .firsts
                .iter()
                .enumerate()
                .map(|(i, &k)| {
                    is_note(regions.role(i))
                        .then(|| note_number(&views[k], texts[k]))
                        .flatten()
                })
                .collect();
            let mut by_page: HashMap<i64, Vec<usize>> = HashMap::new();
            region_pages
                .iter()
                .enumerate()
                .for_each(|(i, &page)| by_page.entry(page).or_default().push(i));
            let mut setting: HashMap<u32, Vec<usize>> = HashMap::new();
            marks.iter().enumerate().for_each(|(j, set)| {
                set.iter()
                    .for_each(|&value| setting.entry(value).or_default().push(j))
            });
            let mut side_by_side_pages: HashSet<i64> = HashSet::new();
            if decode.order {
                for (&page, page_regs) in &by_page {
                    if page_regs.len() < 2
                        || page_regs.iter().any(|&i| regions.role(i) == LINE_LABEL)
                    {
                        continue;
                    }
                    let mut side_by_side = false;
                    for (idx, &a) in page_regs.iter().enumerate() {
                        if !is_side_by_side_candidate(&regions, &region_boxes, a) {
                            continue;
                        }
                        let (ax0, ay0, ax1, ay1) = (
                            region_boxes[a * 4],
                            region_boxes[a * 4 + 1],
                            region_boxes[a * 4 + 2],
                            region_boxes[a * 4 + 3],
                        );
                        let ah = (ay1 - ay0).max(1e-3);
                        for &b in &page_regs[idx + 1..] {
                            if !is_side_by_side_candidate(&regions, &region_boxes, b) {
                                continue;
                            }
                            let (bx0, by0, bx1, by1) = (
                                region_boxes[b * 4],
                                region_boxes[b * 4 + 1],
                                region_boxes[b * 4 + 2],
                                region_boxes[b * 4 + 3],
                            );
                            let bh = (by1 - by0).max(1e-3);
                            let y_ov = (ay1.min(by1) - ay0.max(by0)).max(0.0);
                            if y_ov > 0.20 * ah.min(bh)
                                && (ax1 <= bx0 + 0.02 || bx1 <= ax0 + 0.02)
                            {
                                side_by_side = true;
                                break;
                            }
                        }
                        if side_by_side {
                            break;
                        }
                    }
                    if side_by_side {
                        side_by_side_pages.insert(page);
                    }
                }
            }
            // Three filtered pair lists: `goes_on`, `note_of`, and `order` ([page - 1, page + 1] pairs).
            let (mut goes_i, mut goes_j) = (Vec::new(), Vec::new());
            let mut goes_rows = vec![(0usize, 0usize); count];
            let (mut note_i, mut note_j, mut note_match) = (Vec::new(), Vec::new(), Vec::new());
            let mut note_rows = vec![(0usize, 0usize); count];
            let (mut ord_i, mut ord_j) = (Vec::new(), Vec::new());
            let mut ord_rows = vec![(0usize, 0usize); count];
            for (i, &page) in region_pages.iter().enumerate() {
                let ri = regions.role(i);
                let g0 = goes_i.len();
                goes_i.push(i as i64);
                goes_j.push(i as i64);
                if ri != LINE_LABEL {
                    for near_page in [page, page + 1] {
                        for &j in by_page.get(&near_page).into_iter().flatten() {
                            if j > i {
                                let rj = regions.role(j);
                                if rj != LINE_LABEL && is_note(ri) == is_note(rj) {
                                    goes_i.push(i as i64);
                                    goes_j.push(j as i64);
                                }
                            }
                        }
                    }
                }
                goes_rows[i] = (g0, goes_i.len());
                if side_by_side_pages.contains(&page) {
                    let o0 = ord_i.len();
                    ord_i.push(i as i64);
                    ord_j.push(i as i64);
                    for near_page in [page - 1, page, page + 1] {
                        for &j in by_page.get(&near_page).into_iter().flatten() {
                            if j != i {
                                ord_i.push(i as i64);
                                ord_j.push(j as i64);
                            }
                        }
                    }
                    ord_rows[i] = (o0, ord_i.len());
                }
                if is_note(ri) {
                    if let Some(val) = number[i] {
                        let n0 = note_i.len();
                        note_i.push(i as i64);
                        note_j.push(i as i64);
                        note_match.push(false);
                        for &j in setting.get(&val).into_iter().flatten() {
                            if j != i {
                                note_i.push(i as i64);
                                note_j.push(j as i64);
                                note_match.push(true);
                            }
                        }
                        note_rows[i] = (n0, note_i.len());
                    }
                }
            }
            let has_notes = !note_i.is_empty();
            if note_i.is_empty() {
                note_i.push(0);
                note_j.push(0);
                note_match.push(false);
            }
            let has_ord = !ord_i.is_empty();
            if ord_i.is_empty() {
                ord_i.push(0);
                ord_j.push(0);
            }
            // The regions padded to whole blocks of the graph's local attention (`meta.order_block`), the padding marked.
            let order_block = self.meta.order_block.max(1);
            let padded = count.div_ceil(order_block) * order_block;
            let mut opener = vec![0f32; padded * d];
            let mut closer = vec![0f32; padded * d];
            for (i, &r_idx) in regions.read.iter().enumerate() {
                let members = &regions.lines[r_idx];
                let first = members[0];
                let last = *members.last().expect("read region has a line");
                opener[i * d..(i + 1) * d].copy_from_slice(&states[first * d..(first + 1) * d]);
                closer[i * d..(i + 1) * d].copy_from_slice(&states[last * d..(last + 1) * d]);
            }
            let kinds: Vec<i64> = (0..padded)
                .map(|i| {
                    if i < count {
                        i64::from(regions.role(i))
                    } else {
                        0
                    }
                })
                .collect();
            let region_valid: Vec<bool> = (0..padded).map(|i| i < count).collect();
            region_boxes.resize(padded * 4, 0.0);
            region_pages.resize(padded, -1);
            let near_goes: Vec<usize> = (0..goes_i.len())
                .filter(|&p| goes_i[p].abs_diff(goes_j[p]) <= self.meta.order_window as u64)
                .collect();
            let (near_goes_i, near_goes_j): (Vec<i64>, Vec<i64>) = (
                near_goes.iter().map(|&p| goes_i[p]).collect(),
                near_goes.iter().map(|&p| goes_j[p]).collect(),
            );
            let near_note: Vec<usize> = (0..note_i.len())
                .filter(|&p| {
                    note_match[p] || note_i[p].abs_diff(note_j[p]) <= self.meta.order_window as u64
                })
                .collect();
            let (near_note_i, near_note_j, near_note_match): (Vec<i64>, Vec<i64>, Vec<bool>) = (
                near_note.iter().map(|&p| note_i[p]).collect(),
                near_note.iter().map(|&p| note_j[p]).collect(),
                near_note.iter().map(|&p| note_match[p]).collect(),
            );
            let near_ord: Vec<usize> = (0..ord_i.len())
                .filter(|&p| ord_i[p].abs_diff(ord_j[p]) <= self.meta.order_window as u64)
                .collect();
            let (near_ord_i, near_ord_j): (Vec<i64>, Vec<i64>) = (
                near_ord.iter().map(|&p| ord_i[p]).collect(),
                near_ord.iter().map(|&p| ord_j[p]).collect(),
            );
            let total_pairs = near_goes.len() + near_note.len() + near_ord.len();
            let (region_states, goes_on, note_of, order_scores, region_logits, region_start, region_doc_kind) = {
                let ord_out = self.net.run_order(
                    &line_states,
                    &line_region,
                    &opener,
                    &closer,
                    &kinds,
                    &region_valid,
                    &region_boxes,
                    &region_pages,
                    &near_goes_i,
                    &near_goes_j,
                    &near_note_i,
                    &near_note_j,
                    &near_note_match,
                    &near_ord_i,
                    &near_ord_j,
                    padded,
                    &self.meta,
                    self.threads,
                );
                let head = |name: &str,
                            q: &[f32],
                            k: &[f32],
                            near_r: &[f32],
                            pi: &[i64],
                            pj: &[i64],
                            near: &[usize]|
                 -> Vec<f32> {
                    let mut r =
                        vec![self.meta.order_far.get(name).copied().unwrap_or(0.0); pi.len()];
                    near.iter().zip(near_r).for_each(|(&p, &term)| r[p] = term);
                    let qd = q.len() / padded.max(1);
                    (0..pi.len())
                        .map(|p| {
                            let (i, j) = (pi[p] as usize, pj[p] as usize);
                            dot_slice(&q[i * qd..(i + 1) * qd], &k[j * qd..(j + 1) * qd]) + r[p]
                        })
                        .collect()
                };
                let opt = |v: Vec<f32>| (!v.is_empty()).then_some(v);
                let ord_scores = if has_ord && decode.order && !ord_out.order_q.is_empty() {
                    head(
                        "successor",
                        &ord_out.order_q,
                        &ord_out.order_k,
                        &ord_out.order_r,
                        &ord_i,
                        &ord_j,
                        &near_ord,
                    )
                } else {
                    Vec::new()
                };
                (
                    ord_out.regions,
                    head(
                        "goes_on",
                        &ord_out.goes_on_q,
                        &ord_out.goes_on_k,
                        &ord_out.goes_on_r,
                        &goes_i,
                        &goes_j,
                        &near_goes,
                    ),
                    if has_notes {
                        head(
                            "note_of",
                            &ord_out.note_of_q,
                            &ord_out.note_of_k,
                            &ord_out.note_of_r,
                            &note_i,
                            &note_j,
                            &near_note,
                        )
                    } else {
                        Vec::new()
                    },
                    ord_scores,
                    opt(ord_out.region_logits),
                    opt(ord_out.region_start),
                    opt(ord_out.region_doc_kind),
                )
            };
            let oracle_starts = gold.is_some() && oracle_parts().contains("starts");
            if let Some(ref logits) = region_logits {
                if decode.vote && !oracle_region && decode.order_w > 0.0 && logits.len() >= count * 17
                {
                    let refinable = |r: u8| {
                        (BODY.contains(&r) && r != TABLE)
                            || matches!(r, HEADING | FURNITURE | PAGE_LABEL)
                    };
                    for i in 0..count {
                        let r_idx = regions.read[i];
                        if !refinable(regions.roles[r_idx]) {
                            continue;
                        }
                        let members = &regions.lines[r_idx];
                        let order_probs = softmax_rows(&logits[i * 17..(i + 1) * 17], 17);
                        if order_probs
                            .iter()
                            .take(17)
                            .any(|&p| (p - 1.0 / 17.0).abs() > 1e-3)
                        {
                            let mut sums = [0f32; 17];
                            for &k in members {
                                for r in 1..17 {
                                    sums[r] += type_probs[k * 17 + r];
                                }
                            }
                            let weight = (members.len() as f32).max(1.0) * decode.order_w;
                            for r in 1..17 {
                                sums[r] += weight * order_probs[r];
                            }
                            let best = (1..17)
                                .filter(|&r| refinable(r as u8))
                                .fold(usize::from(regions.roles[r_idx]), |best, r| {
                                    if sums[r] > sums[best] {
                                        r
                                    } else {
                                        best
                                    }
                                }) as u8;
                            regions.roles[r_idx] = best;
                        }
                    }
                }
            }
            if !oracle_starts {
                if let Some(ref reg_start) = region_start {
                    lines.starts.fill(false);
                    for (i, &first) in regions.firsts.iter().enumerate() {
                        let r = regions.role(i);
                        if first > 0
                            && i < reg_start.len()
                            && !matches!(
                                r,
                                PROVISION
                                    | LIST_ITEM
                                    | QUOTE
                                    | NOTE
                                    | NOTE_QUOTE
                                    | TABLE
                                    | LINE_LABEL
                            )
                        {
                            let det_s = det.flags[first * 2 + 1];
                            let ord_s = reg_start[i];
                            let combined = 0.4 * det_s + 0.6 * ord_s;
                            lines.starts[first] =
                                combined > decode.start + 0.15 && det_s > -1.5 && ord_s > -0.7;
                        }
                    }
                }
            }
            if !oracle_region {
                decode_page_labels_viterbi(
                    &mut regions,
                    pages,
                    boxes,
                    &type_probs,
                    &texts,
                    &lines.starts,
                );
            }
            let (firsts, role) = (&regions.firsts, |i: usize| regions.role(i));
            let row_softmax = |logits: &[f32], rows: &[(usize, usize)]| -> Vec<f32> {
                let mut probs = vec![0f32; logits.len()];
                rows.iter().filter(|&&(a, z)| a < z).for_each(|&(a, z)| {
                    probs[a..z].copy_from_slice(&softmax_rows(&logits[a..z], z - a))
                });
                probs
            };
            let goes_on = row_softmax(&goes_on, &goes_rows);
            let note_of = if has_notes {
                row_softmax(&note_of, &note_rows)
            } else {
                Vec::new()
            };
            // A region's likeliest other region by a head, with its probability.
            let best = |probs: &[f32],
                        rows: &[(usize, usize)],
                        pj: &[i64],
                        i: usize,
                        open: &dyn Fn(usize) -> bool|
             -> Option<(usize, f32)> {
                let (a, z) = rows[i];
                (a..z)
                    .filter(|&p| open(pj[p] as usize))
                    .max_by(|&x, &y| probs[x].total_cmp(&probs[y]))
                    .map(|p| (pj[p] as usize, probs[p]))
            };
            // Units: a region goes on in the later region its link holds likeliest, each region taken once, the
            // surest links first.
            let mut links: Vec<(usize, usize, f32)> = (0..count)
                .filter_map(|i| {
                    best(&goes_on, &goes_rows, &goes_j, i, &|_| true)
                        .filter(|&(j, _)| j > i)
                        .map(|(j, p)| (i, j, p))
                })
                .collect();
            links.sort_by(|a, b| b.2.total_cmp(&a.2));
            let (mut before, mut after) = (vec![None; count], vec![false; count]);
            for (i, j, _) in links {
                // A paragraph the margin numbers, or t0 reads opening, or in a different stream, opens: it goes on in no earlier one.
                let opens =
                    views[firsts[j]].margin().is_some() || views[firsts[j]].count().is_some();
                let same_stream = stream_of(role(i)) == stream_of(role(j))
                    && (role(i) == HEADING) == (role(j) == HEADING)
                    && (role(i) == TABLE) == (role(j) == TABLE)
                    && (role(i) == MARGINAL_NOTE) == (role(j) == MARGINAL_NOTE)
                    && !(role(i) == MARGINAL_NOTE && pages[firsts[j]] > pages[firsts[i]])
                    && !(firsts[i] + 1..=firsts[j]).any(|k| lines.starts[k]);
                let has_intervening_opener = (i + 1..j).any(|m| {
                    let rm = role(m);
                    rm == HEADING
                        || (matches!(rm, TEXT | QUOTE)
                            && stream_of(rm) == stream_of(role(i))
                            && views[firsts[m]].translation() == views[firsts[i]].translation()
                            && (lines.roles[firsts[m]] % 2 == 1
                                || views[firsts[m]].margin().is_some()
                                || views[firsts[m]].count().is_some()))
                });
                if before[j].is_none()
                    && !after[i]
                    && !opens
                    && same_stream
                    && !has_intervening_opener
                {
                    (before[j], after[i]) = (Some(i), true);
                }
            }
            goes_on_in_column(
                &mut before,
                &regions,
                &lines.roles,
                &lines.marked,
                &inputs.t0,
                views,
                pages,
                boxes,
                texts,
            );
            lap(2, &mut since);
            // The trees over the regions that open a unit, headings and the body's apart.
            let (sections, enclosing_heading) = sections(&resets(firsts, &lines.starts), |i| {
                before[i].is_none() && role(i) == HEADING
            });
            let line_family = |k: usize| inputs.markers[k];
            let tree = |construct: &super::net::ConstructNet,
                        tables: &super::trees::Tables,
                        nodes: &[usize]|
             -> std::result::Result<Vec<usize>, String> {
                let h = nodes.len();
                if h == 0 {
                    return Ok(Vec::new());
                }
                // Each node's measure: of its region (`i`) and its first line (`k`).
                let node = |value: &dyn Fn(usize, usize) -> i64| -> Vec<i64> {
                    nodes.iter().map(|&i| value(i, firsts[i])).collect()
                };
                let node_f32 = |of: &dyn Fn(usize) -> f32| -> Vec<f32> {
                    nodes.iter().map(|&i| of(firsts[i])).collect()
                };
                let od = self.meta.order_d();
                let x: Vec<f32> = nodes
                    .iter()
                    .flat_map(|&i| region_states[i * od..(i + 1) * od].iter().copied())
                    .collect();
                let node_openers: Vec<f32> = nodes
                    .iter()
                    .flat_map(|&i| opener[i * d..(i + 1) * d].iter().copied())
                    .collect();
                let mut h_states = vec![0f32; h * od];
                nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(at, &i)| Some((at, enclosing_heading[i]?)))
                    .for_each(|(at, hd)| {
                        h_states[at * od..(at + 1) * od]
                            .copy_from_slice(&region_states[hd * od..(hd + 1) * od])
                    });
                let (node_templates, node_anchors) =
                    (node(&|_, k| templates[k]), node(&|_, k| anchors[k]));
                let (node_fam, node_val, node_pref) = (
                    node(&|_, k| line_family(k).0),
                    node(&|_, k| line_family(k).1),
                    node(&|_, k| line_family(k).2),
                );
                let (node_sec, node_x0, node_size) = (
                    node(&|i, _| sections[i]),
                    node_f32(&|k| boxes[k * 4]),
                    node_f32(&|k| inputs.size[k]),
                );
                let (node_looks, node_pages, node_roles) = (
                    node(&|_, k| inputs.looks[k]),
                    node(&|_, k| pages[k] as i64),
                    node(&|i, _| i64::from(role(i))),
                );
                let tree_nodes = super::trees::Nodes {
                    templates: &node_templates,
                    anchors: &node_anchors,
                    family: &node_fam,
                    value: &node_val,
                    prefix: &node_pref,
                    section: &node_sec,
                    x0: &node_x0,
                    size: &node_size,
                    looks: &node_looks,
                    pages: &node_pages,
                    roles: &node_roles,
                };
                let out = self.net.run_construct(
                    construct,
                    &x,
                    &node_openers,
                    &h_states,
                    Some(&tree_nodes),
                    &node_fam,
                    &node_val,
                    &node_pref,
                    &node_x0,
                    &node_size,
                    &node_roles,
                    h,
                    self.threads,
                );
                let vectors = [
                    &out.parent_q[..],
                    &out.parent_k[..],
                    &out.sibling_q[..],
                    &out.sibling_k[..],
                ];
                let gaps: Vec<usize> = out
                    .gap
                    .chunks_exact(GAPS)
                    .map(|row| argmax(row) + 1)
                    .collect();
                let td = vectors[0].len() / h;
                let scores = super::trees::Scores::new(
                    tree_nodes,
                    tables,
                    vectors,
                    td,
                );
                let node_firsts: Vec<usize> = nodes.iter().map(|&i| firsts[i]).collect();
                let tree_resets = resets(&node_firsts, &lines.starts);
                Ok(insert_scored(&scores, &gaps, h, &tree_resets))
            };
            let opening = |i: usize| before[i].is_none();
            let headings: Vec<usize> = (0..count)
                .filter(|&i| opening(i) && role(i) == HEADING)
                .collect();
            let bodies: Vec<usize> = (0..count)
                .filter(|&i| opening(i) && BODY.contains(&role(i)))
                .collect();
            let mut level = vec![0usize; count];
            for (nodes, construct, name) in [
                (&headings, &self.net.headings, "headings"),
                (&bodies, &self.net.bodies, "bodies"),
            ] {
                let tables = self
                    .meta
                    .trees
                    .get(name)
                    .ok_or_else(|| format!("doc.safetensors has no {name} tables"))?;
                nodes
                    .iter()
                    .zip(tree(construct, tables, nodes)?)
                    .for_each(|(&i, l)| level[i] = l);
            }
            // A note's region: the one holding a mark of its number its link names, where not itself, surest notes first
            // so two notes of a number in parallel or multi-part reports do not take the same region's mark.
            let mut note = vec![None; count];
            let mut note_candidates: Vec<(usize, f32)> = (0..count)
                .filter(|&i| before[i].is_none() && is_note(role(i)) && number[i].is_some())
                .map(|i| {
                    let valid =
                        |j: usize| j == i || number[i].is_some_and(|v| marks[j].contains(&v));
                    (
                        i,
                        best(&note_of, &note_rows, &note_j, i, &valid)
                            .map_or(0.0, |(j, p)| if j != i { p } else { 0.0 }),
                    )
                })
                .collect();
            note_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut claimed: HashSet<(usize, u32)> = HashSet::new();
            for (i, _) in note_candidates {
                let Some(val) = number[i] else { continue };
                let valid =
                    |j: usize| j == i || (marks[j].contains(&val) && !claimed.contains(&(j, val)));
                let target = best(&note_of, &note_rows, &note_j, i, &valid)
                    .or_else(|| {
                        best(&note_of, &note_rows, &note_j, i, &|j| {
                            j == i || marks[j].contains(&val)
                        })
                    })
                    .map_or(i, |(j, _)| j);
                if target != i {
                    claimed.insert((target, val));
                    note[i] = Some(target);
                }
            }
            lap(3, &mut since);
            let mut moves = moves_of(
                &lines,
                &regions,
                &Units {
                    before,
                    level,
                    note,
                },
                views,
                texts,
                None,
            );
            if decode.order && !order_scores.is_empty() {
                for &(p_start, p_end) in runs {
                    if p_end - p_start < 2 {
                        continue;
                    }
                    let page = pages[p_start] as i64;
                    if !side_by_side_pages.contains(&page) {
                        continue;
                    }
                    let Some(page_regs) = by_page.get(&page) else {
                        continue;
                    };
                    let mut edges: Vec<(usize, usize, f32)> = Vec::new();
                    for &i in page_regs {
                        let (o0, o1) = ord_rows[i];
                        if o1 <= o0 {
                            continue;
                        }
                        let probs = softmax_rows(&order_scores[o0..o1], o1 - o0);
                        let (best_p, &best_prob) = probs
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .expect("non-empty ord row");
                        let j = ord_j[o0 + best_p] as usize;
                        if j != i && region_pages[j] == page && best_prob > 0.55 {
                            edges.push((i, j, best_prob));
                        }
                    }
                    if edges.is_empty() {
                        continue;
                    }
                    edges.sort_by(|a, b| {
                        b.2.total_cmp(&a.2)
                            .then_with(|| a.0.cmp(&b.0))
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    let mut next_reg: HashMap<usize, usize> = HashMap::new();
                    let mut has_prev: HashSet<usize> = HashSet::new();
                    for (i, j, _) in edges {
                        if next_reg.contains_key(&i) || has_prev.contains(&j) {
                            continue;
                        }
                        let mut cur = j;
                        let mut cycle = false;
                        while let Some(&nxt) = next_reg.get(&cur) {
                            if nxt == i {
                                cycle = true;
                                break;
                            }
                            cur = nxt;
                        }
                        if !cycle {
                            next_reg.insert(i, j);
                            has_prev.insert(j);
                        }
                    }
                    let mut ordered_regs = Vec::with_capacity(page_regs.len());
                    for &head in page_regs {
                        if has_prev.contains(&head) {
                            continue;
                        }
                        let mut cur = head;
                        loop {
                            ordered_regs.push(cur);
                            let Some(&nxt) = next_reg.get(&cur) else {
                                break;
                            };
                            cur = nxt;
                        }
                    }
                    if ordered_regs.len() == page_regs.len() && &ordered_regs != page_regs {
                        let mut after_line: HashMap<isize, Vec<usize>> = HashMap::new();
                        let mut prev_placed: isize = -1;
                        for k in p_start..p_end {
                            if of_line[k] != usize::MAX {
                                prev_placed = k as isize;
                            } else {
                                after_line.entry(prev_placed).or_default().push(k);
                            }
                        }
                        let mut reordered = Vec::with_capacity(p_end - p_start);
                        if let Some(prefix_lines) = after_line.get(&-1) {
                            reordered.extend_from_slice(prefix_lines);
                        }
                        for r in ordered_regs {
                            for &k in &regions.lines[regions.read[r]] {
                                reordered.push(k);
                                if let Some(trailing) = after_line.get(&(k as isize)) {
                                    reordered.extend_from_slice(trailing);
                                }
                            }
                        }
                        if reordered.len() == p_end - p_start {
                            for (pos, line) in reordered.into_iter().enumerate() {
                                moves[line].rank = Some(pos as u32);
                            }
                        }
                    }
                }
            }
            if let Some(ref kind_logits) = region_doc_kind {
                let n_kinds = DOC_KINDS.len();
                if kind_logits.len() >= count * n_kinds {
                    let mut seg_start_line: Option<usize> = Some(0);
                    let mut sums = [0f32; 15];
                    let flush_seg =
                        |start_line: Option<usize>, sums: &[f32; 15], moves: &mut [Move]| {
                            let Some(sk) = start_line else { return };
                            if sk == 0 && moves.first().is_some_and(|m| m.starts) {
                                return;
                            }
                            if let Some(best) =
                                (1..n_kinds).max_by(|&a, &b| sums[a].total_cmp(&sums[b]))
                            {
                                if sums[best] > 0.0 {
                                    moves[sk].document = Some(DOC_KINDS[best].to_owned());
                                }
                            }
                        };
                    for i in 0..count {
                        let fk = regions.firsts[i];
                        if fk > 0 && moves[fk].starts {
                            flush_seg(seg_start_line, &sums, &mut moves);
                            seg_start_line = Some(fk);
                            sums = [0f32; 15];
                        }
                        let probs = softmax_rows(&kind_logits[i * n_kinds..(i + 1) * n_kinds], n_kinds);
                        for (c, &p) in probs.iter().enumerate() {
                            sums[c] += p;
                        }
                    }
                    flush_seg(seg_start_line, &sums, &mut moves);
                }
            }
            if decode.cells {
                let mut tables: Vec<Vec<Vec<usize>>> = Vec::new();
                let mut running = false;
                let mut unit_idx: HashMap<usize, (usize, usize)> = HashMap::new();
                for k in 0..n {
                    match moves[k].region {
                        TABLE => {
                            if !running {
                                tables.push(Vec::new());
                                running = true;
                            }
                            let t_at = tables.len() - 1;
                            if let Some(&(_, u_at)) = moves[k]
                                .resumes
                                .and_then(|first| unit_idx.get(&(first as usize)))
                                .filter(|&&(t_prev, _)| t_prev == t_at)
                            {
                                tables[t_at][u_at].push(k);
                            } else {
                                let u_at = tables[t_at].len();
                                tables[t_at].push(vec![k]);
                                unit_idx.insert(k, (t_at, u_at));
                            }
                        }
                        0 | FURNITURE | PAGE_LABEL | LINE_LABEL | NOTE => {}
                        _ => running = false,
                    }
                }
                for t_units in tables {
                    // Merge adjacent single-line / same-band TABLE units on the same page with overlapping y
                    // so multi-column tables whose cells were emitted as 1-line units still reconstruct rows.
                    let mut visual_rows: Vec<Vec<usize>> = Vec::with_capacity(t_units.len());
                    for u_lines in t_units {
                        let non_empty: Vec<usize> = u_lines
                            .iter()
                            .copied()
                            .filter(|&k| !texts[k].trim().is_empty())
                            .collect();
                        let same_band = if !non_empty.is_empty()
                            && non_empty.iter().all(|&k| pages[k] == pages[non_empty[0]])
                        {
                            visual_rows.last().is_some_and(|prev| {
                                let pg = pages[non_empty[0]];
                                prev.iter()
                                    .filter(|&&pk| !texts[pk].trim().is_empty() && pages[pk] == pg)
                                    .any(|&pk| {
                                        let py0 = boxes[pk * 4 + 1];
                                        let py1 = boxes[pk * 4 + 3];
                                        let ph = (py1 - py0).max(1e-3);
                                        let pyc = 0.5 * (py0 + py1);
                                        non_empty.iter().any(|&k| {
                                            let y0 = boxes[k * 4 + 1];
                                            let y1 = boxes[k * 4 + 3];
                                            let kh = (y1 - y0).max(1e-3);
                                            let yc = 0.5 * (y0 + y1);
                                            (yc - pyc).abs() < 0.45 * kh.max(ph)
                                        })
                                    })
                            })
                        } else {
                            false
                        };
                        if same_band {
                            visual_rows.last_mut().unwrap().extend(u_lines);
                        } else {
                            visual_rows.push(u_lines);
                        }
                    }
                    if !visual_rows.iter().any(|u| u.len() >= 2) {
                        continue;
                    }
                    let mut all_rows: Vec<Vec<(f32, f32, Vec<usize>)>> =
                        Vec::with_capacity(visual_rows.len());
                    for u_lines in &visual_rows {
                        let mut row_cols: Vec<(f32, f32, Vec<usize>)> = Vec::new();
                        for &k in u_lines {
                            if texts[k].trim().is_empty() {
                                continue;
                            }
                            let (x0, y0, x1, y1) = (
                                boxes[k * 4],
                                boxes[k * 4 + 1],
                                boxes[k * 4 + 2],
                                boxes[k * 4 + 3],
                            );
                            let yc = 0.5 * (y0 + y1);
                            let hk = (y1 - y0).max(1e-3);
                            let wk = (x1 - x0).max(1e-3);
                            let mut best_c: Option<(usize, f32)> = None;
                            for (c_idx, (cx0, cx1, members)) in row_cols.iter().enumerate() {
                                let same_y = members.iter().any(|&m| {
                                    if pages[m] != pages[k] {
                                        return false;
                                    }
                                    let (my0, my1) = (boxes[m * 4 + 1], boxes[m * 4 + 3]);
                                    let myc = 0.5 * (my0 + my1);
                                    let hm = (my1 - my0).max(1e-3);
                                    (yc - myc).abs() < 0.45 * hk.max(hm)
                                });
                                if same_y {
                                    continue;
                                }
                                let cw = (cx1 - cx0).max(1e-3);
                                let x_ov = (x1.min(*cx1) - x0.max(*cx0)).max(0.0);
                                let dx0 = (x0 - *cx0).abs();
                                if x_ov >= 0.20 * wk.min(cw) || dx0 < 0.03 {
                                    if best_c.is_none_or(|(_, b_dx)| dx0 < b_dx) {
                                        best_c = Some((c_idx, dx0));
                                    }
                                }
                            }
                            if let Some((c_idx, _)) = best_c {
                                let entry = &mut row_cols[c_idx];
                                entry.0 = entry.0.min(x0);
                                entry.1 = entry.1.max(x1);
                                entry.2.push(k);
                            } else {
                                row_cols.push((x0, x1, vec![k]));
                            }
                        }
                        row_cols.sort_by(|a, b| a.0.total_cmp(&b.0));
                        all_rows.push(row_cols);
                    }
                    let max_cols = all_rows
                        .iter()
                        .map(Vec::len)
                        .max()
                        .unwrap_or(0)
                        .min(TABLE_COLS);
                    if max_cols < 2 {
                        continue;
                    }
                    let mut canon: Vec<(f32, f32)> = all_rows
                        .iter()
                        .find(|r| r.len() >= max_cols)
                        .map(|r| r.iter().take(TABLE_COLS).map(|&(x0, x1, _)| (x0, x1)).collect())
                        .unwrap_or_default();
                    for row in &all_rows {
                        if row.len() < 2 {
                            continue;
                        }
                        for &(cx0, cx1, _) in row {
                            let cw = (cx1 - cx0).max(1e-3);
                            let mut matched = None;
                            for (b_idx, &(bx0, bx1)) in canon.iter().enumerate() {
                                let bw = (bx1 - bx0).max(1e-3);
                                let x_ov = (cx1.min(bx1) - cx0.max(bx0)).max(0.0);
                                let dx0 = (cx0 - bx0).abs();
                                if x_ov >= 0.25 * cw.min(bw) || dx0 < 0.035 {
                                    if matched.is_none_or(|(_, best_dx)| dx0 < best_dx) {
                                        matched = Some((b_idx, dx0));
                                    }
                                }
                            }
                            if let Some((b_idx, _)) = matched {
                                canon[b_idx].0 = 0.5 * (canon[b_idx].0 + cx0);
                                canon[b_idx].1 = canon[b_idx].1.max(cx1);
                            } else if canon.len() < TABLE_COLS {
                                canon.push((cx0, cx1));
                                canon.sort_by(|a, b| a.0.total_cmp(&b.0));
                            }
                        }
                    }
                    let w_table = canon.len().max(2).min(TABLE_COLS);
                    if !oracle_region
                        && !(gold.is_some() && oracle_parts().contains("links"))
                    {
                        let mut remapped: HashMap<u32, u32> = HashMap::new();
                        for u_lines in &visual_rows {
                            let mut row_lines: Vec<usize> = u_lines.clone();
                            row_lines.sort_unstable();
                            row_lines.dedup();
                            if row_lines.len() >= 2 {
                                let row_first = row_lines[0];
                                moves[row_first].opens = true;
                                moves[row_first].resumes = None;
                                for &lk in &row_lines[1..] {
                                    moves[lk].opens = false;
                                    moves[lk].resumes = Some(row_first as u32);
                                    remapped.insert(lk as u32, row_first as u32);
                                }
                            }
                        }
                        if !remapped.is_empty() {
                            for m in &mut moves {
                                if let Some(prev) = m.resumes {
                                    if let Some(&target) = remapped.get(&prev) {
                                        m.resumes = Some(target);
                                    }
                                }
                            }
                        }
                    }
                    let col_probs = softmax_rows(&det.table_col, TABLE_COLS);
                    for row in &all_rows {
                        let m_row = row.len();
                        if m_row < 2 {
                            continue;
                        }
                        let mut prev_col: Option<usize> = None;
                        for (i, (cx0, cx1, members)) in row.iter().enumerate() {
                            let col = if m_row == w_table {
                                i
                            } else {
                                let min_c = prev_col.map_or(0, |p| (p + 1).min(w_table - 1));
                                let max_c = if m_row <= w_table {
                                    w_table.saturating_sub(m_row - i).max(min_c)
                                } else {
                                    w_table - 1
                                };
                                let cw = (cx1 - cx0).max(1e-3);
                                let cost = |c: usize| -> f32 {
                                    let x_ov = (cx1.min(canon[c].1) - cx0.max(canon[c].0)).max(0.0);
                                    let prior = members
                                        .iter()
                                        .filter_map(|&k| col_probs.get(k * TABLE_COLS + c))
                                        .copied()
                                        .sum::<f32>()
                                        / (members.len().max(1) as f32);
                                    (cx0 - canon[c].0).abs() - x_ov / cw - 0.08 * prior
                                };
                                (min_c..=max_c)
                                    .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
                                    .unwrap_or(i.min(w_table - 1))
                            };
                            prev_col = Some(col);
                            for &k in members {
                                let len = texts[k].encode_utf16().count() as u32;
                                moves[k].cells = Some(if len > 0 {
                                    vec![(col.min(TABLE_COLS - 1) as u32, 0, len)]
                                } else {
                                    Vec::new()
                                });
                            }
                        }
                    }
                }
            }
            if decode.speakers {
                for k in 0..n {
                    let spans = if det.speaker.get(k).copied().unwrap_or(0.0) > 0.0 {
                        extract_speaker_spans(texts[k])
                    } else {
                        Vec::new()
                    };
                    moves[k].speakers = Some(spans);
                }
            }
            lap(4, &mut since);
            if self.times {
                eprintln!("doc times: {n} lines {count} regions {total_pairs} pairs; embed {:.3}s detect {:.3}s order {:.3}s trees {:.3}s decode {:.3}s",
                    stages[0], stages[1], stages[2], stages[3], stages[4]);
            }
            Ok(moves)
        }
    }
}

#[cfg(all(test, feature = "encoder"))]
mod tests {
    use super::TextModel;
    use super::super::net::Meta;
    use super::super::tensors::{self, Tensor};
    use std::collections::HashMap;

    fn pack_i4(rows: &[[f32; 4]]) -> (Tensor, Tensor, Tensor) {
        let mut q = Vec::with_capacity(rows.len() * 2);
        let mut mins = Vec::with_capacity(rows.len());
        let mut scales = Vec::with_capacity(rows.len());
        for row in rows {
            let mn = row.iter().copied().fold(f32::INFINITY, f32::min);
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = if mx > mn { (mx - mn) / 15.0 } else { 0.0 };
            mins.push(mn);
            scales.push(sc);
            let quant = |v: f32| -> u8 {
                if sc > 0.0 {
                    ((v - mn) / sc).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                }
            };
            q.push((quant(row[0]) & 0x0F) | ((quant(row[1]) & 0x0F) << 4));
            q.push((quant(row[2]) & 0x0F) | ((quant(row[3]) & 0x0F) << 4));
        }
        (
            Tensor::bytes("text.q", vec![rows.len(), 2], &q),
            Tensor::f32("text.min", vec![rows.len()], &mins),
            Tensor::f32("text.scale", vec![rows.len()], &scales),
        )
    }

    fn build_vocab_tensors(pieces: &[(&str, f32)]) -> [Tensor; 3] {
        let mut bytes = Vec::new();
        let mut lens = Vec::with_capacity(pieces.len());
        let mut scores = Vec::with_capacity(pieces.len());
        for &(p, sc) in pieces {
            bytes.extend_from_slice(p.as_bytes());
            lens.push(p.len() as u8);
            scores.push(sc);
        }
        [
            Tensor::bytes("vocab.bytes", vec![bytes.len()], &bytes),
            Tensor::bytes("vocab.lens", vec![lens.len()], &lens),
            Tensor::f32("vocab.scores", vec![scores.len()], &scores),
        ]
    }

    #[test]
    fn pure_rust_unigram_and_int4_embeddings_three_parts() {
        let pieces = [
            ("[PAD]", 0.0),
            ("[UNK]", 0.0),
            ("\u{2581}", -1.0),
            (",", -2.0),
            ("\u{2581}Hello", -1.5),
            ("\u{2581}world", -1.2),
            ("!", -2.5),
        ];
        let rows: [[f32; 4]; 7] = [
            [0.0; 4],
            [0.0; 4],
            [0.10, -0.20, 0.30, -0.40],
            [0.50, 0.10, -0.30, 0.20],
            [0.80, -0.40, 0.20, 0.10],
            [-0.20, 0.60, 0.40, -0.30],
            [0.15, 0.25, -0.35, 0.45],
        ];
        let mut tensors = Vec::new();
        tensors.extend(build_vocab_tensors(&pieces));
        let (tq, tmin, tscale) = pack_i4(&rows);
        tensors.extend([tq, tmin, tscale]);

        let tree_tbl = serde_json::json!({
            "table": vec![[0.0f32, 0.0f32]; 105],
            "scale": [[0.0f32, 0.0f32], [0.0f32, 0.0f32]],
            "offsets": [0, 19, 31, 79, 88, 104],
        });
        let config = serde_json::json!({
            "width": 92,
            "text_dim": 4,
            "text_parts": 3,
            "d": 16,
            "classes": 34,
            "row_width": 20,
            "line_window": 8,
            "line_far": [0.0, 0.0],
            "line_block": 4,
            "order_block": 4,
            "link_dim": 8,
            "order_window": 16,
            "order_link_dim": 8,
            "order_far": {},
            "normalize": true,
            "vocab_size": pieces.len(),
            "unknown": 1,
            "trees": { "headings": tree_tbl, "bodies": tree_tbl }
        });
        let tmp = std::env::temp_dir().join(format!("doc_text_v10_{}.safetensors", std::process::id()));
        tensors::write(&tmp, &tensors, &[("config", config.to_string())]).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let tm = TextModel::load_bytes(&bytes).unwrap();
        let (toks, counts) = tm.tokens(&["  Hello, world!  ", "   "]).unwrap();
        // "  Hello, world!  " -> "\u{2581}Hello\u{2581},\u{2581}world\u{2581}!" -> [4, 2, 3, 5, 2, 6]; whitespace -> empty
        assert_eq!(toks, vec![4, 2, 3, 5, 2, 6]);
        assert_eq!(counts, vec![6, 0]);

        let vecs = tm.vectors(&["  Hello, world!  ", "   "], 4, 3).unwrap();
        assert_eq!(vecs.len(), 2 * 12);
        // Second line is whitespace -> all zeros
        assert!(vecs[12..24].iter().all(|&v| v == 0.0));
        // Each 4-dim slice of line 0 should be unit normalized (~1.0 L2 norm)
        for slice in vecs[0..12].chunks_exact(4) {
            let norm = slice.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
        }
    }

    #[test]
    fn net_from_tensors_and_forward_stages_are_finite() {
        let mut all = HashMap::new();
        let add_lin = |map: &mut HashMap<String, Tensor>, prefix: &str, out: usize, inp: usize, bias: bool| {
            map.insert(format!("{prefix}.w_q"), Tensor::i8(&format!("{prefix}.w_q"), vec![out, inp], &vec![1i8; out * inp]));
            map.insert(format!("{prefix}.w_s"), Tensor::f32(&format!("{prefix}.w_s"), vec![out], &vec![0.01f32; out]));
            if bias {
                map.insert(format!("{prefix}.b"), Tensor::f32(&format!("{prefix}.b"), vec![out], &vec![0.0f32; out]));
            }
        };
        let add_ln = |map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize| {
            map.insert(format!("{prefix}.w"), Tensor::f32(&format!("{prefix}.w"), vec![dim], &vec![1.0f32; dim]));
            map.insert(format!("{prefix}.b"), Tensor::f32(&format!("{prefix}.b"), vec![dim], &vec![0.0f32; dim]));
        };
        let add_emb = |map: &mut HashMap<String, Tensor>, prefix: &str, rows: usize, dim: usize| {
            map.insert(format!("{prefix}.w"), Tensor::f32(&format!("{prefix}.w"), vec![rows, dim], &vec![0.05f32; rows * dim]));
        };
        let add_layer = |map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize, hd: usize, sb: bool| {
            add_ln(map, &format!("{prefix}.norm1"), dim);
            add_ln(map, &format!("{prefix}.norm2"), dim);
            add_lin(map, &format!("{prefix}.qkv"), 3 * dim, dim, true);
            add_lin(map, &format!("{prefix}.out"), dim, dim, true);
            add_ln(map, &format!("{prefix}.q_norm"), hd);
            add_ln(map, &format!("{prefix}.k_norm"), hd);
            add_lin(map, &format!("{prefix}.feed.0"), 2 * dim, dim, true);
            add_lin(map, &format!("{prefix}.feed.2"), dim, 2 * dim, true);
            if sb {
                add_lin(map, &format!("{prefix}.spatial_bias"), dim / hd, 7, true);
            }
        };

        let (d, td) = (16, 16);
        add_lin(&mut all, "detect.text.0", d, 12, true);
        add_ln(&mut all, "detect.text.2", d);
        add_lin(&mut all, "detect.position.0", d, 6, true);
        add_lin(&mut all, "detect.position.2", d, d, true);
        add_ln(&mut all, "detect.position.4", d);
        add_lin(&mut all, "detect.look.0", d, 264, true);
        add_ln(&mut all, "detect.look.2", d);
        add_emb(&mut all, "detect.anchor", 10, d);
        add_lin(&mut all, "detect.decided.0", d, 27, true);
        add_ln(&mut all, "detect.decided.2", d);
        add_lin(&mut all, "detect.fuse", d, 5 * d, true);
        add_layer(&mut all, "detect.pre", d, 16, true);
        add_layer(&mut all, "detect.post", d, 16, true);
        add_lin(&mut all, "detect.trans_geom.0", d, 12, true);
        add_lin(&mut all, "detect.trans_geom.2", d, d, true);
        add_ln(&mut all, "detect.trans_fuse.0", 3 * d);
        add_lin(&mut all, "detect.trans_fuse.1", d, 3 * d, true);
        add_lin(&mut all, "detect.trans_fuse.3", d, d, true);
        for hname in ["detect.successor", "detect.predecessor"] {
            add_lin(&mut all, &format!("{hname}.q"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.k"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.r.0"), 64, 18, true);
            add_lin(&mut all, &format!("{hname}.r.2"), 1, 64, true);
        }
        add_lin(&mut all, "detect.role", 34, d, true);
        add_lin(&mut all, "detect.flags", 2, d, true);
        add_lin(&mut all, "detect.table_col", 16, d, true);
        add_lin(&mut all, "detect.speaker", 1, d, true);

        add_lin(&mut all, "templates.row.0", d, 20, true);
        add_ln(&mut all, "templates.row.2", d);
        add_lin(&mut all, "templates.pool", d, d, true);
        add_layer(&mut all, "templates.encoder.0", d, 16, false);
        add_lin(&mut all, "templates.back.0", d, d, true);
        add_ln(&mut all, "templates.back.1", d);

        add_lin(&mut all, "order.pool.0", d, d, true);
        add_lin(&mut all, "order.pool.2", 1, d, true);
        add_emb(&mut all, "order.role.0", 17, d);
        add_ln(&mut all, "order.role.2", d);
        add_lin(&mut all, "order.fuse", d, 4 * d, true);
        add_layer(&mut all, "order.encoder.0", d, 16, false);
        for hname in ["order.goes_on", "order.note_of", "order.successor"] {
            add_lin(&mut all, &format!("{hname}.q"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.k"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.r.0"), 64, 25, true);
            add_lin(&mut all, &format!("{hname}.r.2"), 1, 64, true);
        }
        add_lin(&mut all, "order.role_head", 17, d, true);
        add_lin(&mut all, "order.start_head", 1, d, true);
        add_lin(&mut all, "order.doc_kind_head", 15, d, true);

        for tname in ["headings", "bodies"] {
            add_emb(&mut all, &format!("{tname}.node_role"), 17, td);
            add_emb(&mut all, &format!("{tname}.node_fam"), 64, td);
            add_lin(&mut all, &format!("{tname}.node_geom"), td, 4, true);
            add_lin(&mut all, &format!("{tname}.enclosing"), td, d, false);
            add_lin(&mut all, &format!("{tname}.opener_proj"), td, d, false);
            add_layer(&mut all, &format!("{tname}.layers.0"), td, 16, false);
            add_lin(&mut all, &format!("{tname}.parent.q"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.parent.k"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.sibling.q"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.sibling.k"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.gap"), 4, td, true);
        }

        let tree_tbl: super::super::trees::Tables = serde_json::from_value(serde_json::json!({
            "table": vec![[0.0f32, 0.0f32]; 105],
            "scale": [[0.0f32, 0.0f32], [0.0f32, 0.0f32]],
            "offsets": [0, 19, 31, 79, 88, 104],
        }))
        .unwrap();
        let meta = Meta {
            width: 92,
            text_dim: 4,
            text_parts: 3,
            d,
            classes: 34,
            row_width: 20,
            line_window: 8,
            line_far: [0.0, 0.0],
            line_block: 4,
            order_block: 4,
            link_dim: 8,
            order_window: 16,
            order_link_dim: 8,
            order_far: HashMap::new(),
            normalize: true,
            vocab_size: 4,
            unknown: 1,
            tok_seq_dim: 0,
            page_layers: 0,
            order_doc_ctx: false,
            order_global_layers: 0,
            order_geom: false,
            order_d: d,
            has_role_crf: false,
            trees: HashMap::from([("headings".to_owned(), tree_tbl)]),
        };
        let net = super::super::net::Net::from_tensors(&all, &meta).unwrap();
        let det = net.run_detect(
            &vec![0.1f32; 4 * 264],
            &vec![0.1f32; 4 * 12],
            &[],
            &[],
            &[0.1, 0.1, 0.5, 0.12, 0.1, 0.2, 0.5, 0.22, 0.1, 0.3, 0.5, 0.32, 0.0, 0.0, 0.0, 0.0],
            &[0, 0, 0, -1],
            &[0, 1, 2, 0],
            &vec![0.0f32; 4 * 27],
            &[true, true, true, false],
            &[0, 0, 0, 0],
            &vec![0.0f32; 20],
            3,
            4,
            1,
            &meta,
            1,
        );
        assert_eq!(det.role.len(), 3 * 34);
        assert!(det.role.iter().all(|v| v.is_finite()));
        assert!(det.states.iter().all(|v| v.is_finite()));

        let (ns, np) = net.run_spatial(&[0.1, 0.1, 0.5, 0.12, 0.1, 0.2, 0.5, 0.22], &[0, 0], &[0, 1]);
        assert_eq!((ns.len(), np.len()), (2, 2));
        assert!(ns.iter().chain(&np).all(|v| v.is_finite()));

        let ord = net.run_order(
            &det.states,
            &[0, 0, 1],
            &vec![0.1f32; 4 * d],
            &vec![0.1f32; 4 * d],
            &[1, 3, 0, 0],
            &[true, true, false, false],
            &[0.1, 0.1, 0.5, 0.2, 0.1, 0.2, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[0, 0, -1, -1],
            &[0, 0],
            &[0, 1],
            &[0],
            &[0],
            &[false],
            &[0],
            &[0],
            4,
            &meta,
            1,
        );
        assert_eq!(ord.regions.len(), 4 * d);
        assert!(ord.regions.iter().all(|v| v.is_finite()));

        let tree = net.run_construct(
            &net.headings,
            &ord.regions[..2 * d],
            &vec![0.1f32; 2 * d],
            &vec![0.1f32; 2 * d],
            None,
            &[1, 1],
            &[1, 2],
            &[1, 1],
            &[0.1, 0.1],
            &[0.02, 0.02],
            &[3, 3],
            2,
            1,
        );
        assert_eq!(tree.gap.len(), 8);
        assert!(tree.gap.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn decode_page_labels_viterbi_rescues_consecutive_and_suppresses_years() {
        use super::{FURNITURE, PAGE_LABEL, Regions, decode_page_labels_viterbi};
        let mut regions = Regions {
            lines: (0..9).map(|i| vec![i]).collect(),
            roles: vec![
                FURNITURE, FURNITURE, PAGE_LABEL, // p0, p1 missed folios + p0 const year 2010
                PAGE_LABEL, PAGE_LABEL,            // p1 const year 2010, p2 const year 2010 + prose
                PAGE_LABEL, PAGE_LABEL,            // p2 ".", p3 prose
                FURNITURE, PAGE_LABEL,             // p3 "Page 4", p2 good folio
            ],
            read: (0..9).collect(),
            firsts: (0..9).collect(),
        };
        let pages = [0, 1, 0, 1, 2, 2, 3, 3, 2];
        let texts = [
            "1",
            "2",
            "2010",
            "2010",
            "2010",
            ".",
            "great deal, but confined my words to religious",
            "4",
            "3",
        ];
        // Consistent bottom-right folio band (y ~ 0.92, x ~ 0.90) vs top running-head year (y ~ 0.05)
        let boxes = [
            0.88, 0.90, 0.92, 0.93, // 0: "1" on p0
            0.88, 0.90, 0.92, 0.93, // 1: "2" on p1
            0.45, 0.04, 0.55, 0.07, // 2: "2010" on p0
            0.45, 0.04, 0.55, 0.07, // 3: "2010" on p1
            0.45, 0.04, 0.55, 0.07, // 4: "2010" on p2
            0.10, 0.50, 0.12, 0.52, // 5: "." on p2
            0.10, 0.50, 0.80, 0.53, // 6: prose on p3
            0.88, 0.90, 0.92, 0.93, // 7: "4" on p3
            0.88, 0.90, 0.92, 0.93, // 8: "3" on p2
        ];
        let mut type_probs = vec![0.0f32; 9 * 17];
        type_probs[0 * 17 + usize::from(PAGE_LABEL)] = 0.08;
        type_probs[1 * 17 + usize::from(PAGE_LABEL)] = 0.08;
        type_probs[2 * 17 + usize::from(PAGE_LABEL)] = 0.80;
        type_probs[3 * 17 + usize::from(PAGE_LABEL)] = 0.80;
        type_probs[4 * 17 + usize::from(PAGE_LABEL)] = 0.80;
        type_probs[5 * 17 + usize::from(PAGE_LABEL)] = 0.60;
        type_probs[6 * 17 + usize::from(PAGE_LABEL)] = 0.60;
        type_probs[7 * 17 + usize::from(PAGE_LABEL)] = 0.08;
        type_probs[8 * 17 + usize::from(PAGE_LABEL)] = 0.90;
        let starts = [false; 9];
        decode_page_labels_viterbi(&mut regions, &pages, &boxes, &type_probs, &texts, &starts);
        assert_eq!(
            regions.roles,
            vec![
                PAGE_LABEL, PAGE_LABEL, FURNITURE,
                FURNITURE, FURNITURE,
                FURNITURE, FURNITURE,
                PAGE_LABEL, PAGE_LABEL,
            ]
        );
    }

    #[test]
    fn decode_page_labels_viterbi_handles_duplex_margins_and_roman_to_arabic() {
        use super::{FURNITURE, PAGE_LABEL, Regions, decode_page_labels_viterbi};
        let mut regions = Regions {
            lines: (0..4).map(|i| vec![i]).collect(),
            roles: vec![FURNITURE; 4],
            read: (0..4).collect(),
            firsts: (0..4).collect(),
        };
        let pages = [0, 1, 2, 3];
        let texts = ["ii", "iii", "1", "2"];
        // Alternating left/right duplex margins at y=0.06
        let boxes = [
            0.08, 0.05, 0.12, 0.08, // p0 left
            0.88, 0.05, 0.92, 0.08, // p1 right (mirrored)
            0.08, 0.05, 0.12, 0.08, // p2 left
            0.88, 0.05, 0.92, 0.08, // p3 right (mirrored)
        ];
        let mut type_probs = vec![0.0f32; 4 * 17];
        for i in 0..4 {
            type_probs[i * 17 + usize::from(PAGE_LABEL)] = 0.12;
        }
        decode_page_labels_viterbi(&mut regions, &pages, &boxes, &type_probs, &texts, &[false; 4]);
        assert_eq!(regions.roles, vec![PAGE_LABEL; 4]);
    }

    #[test]
    fn decode_page_labels_viterbi_rescues_explicit_edge_keywords() {
        use super::{FURNITURE, PAGE_LABEL, Regions, decode_page_labels_viterbi};
        let mut regions = Regions {
            lines: vec![vec![0], vec![1], vec![2], vec![3], vec![4]],
            roles: vec![FURNITURE; 5],
            read: vec![0, 1, 2, 3, 4],
            firsts: vec![0, 1, 2, 3, 4],
        };
        let pages = [0, 1, 2, 3, 4];
        let boxes = [
            0.45, 0.90, 0.55, 0.93, // bottom edge "-5-"
            0.40, 0.04, 0.60, 0.07, // top edge "Page 4"
            0.35, 0.05, 0.70, 0.08, // top edge "Appendix 1, Page 1"
            0.40, 0.50, 0.60, 0.53, // mid-page "Page 4" -> keep FURNITURE
            0.40, 0.05, 0.60, 0.08, // top edge low prob -> keep FURNITURE
        ];
        let mut type_probs = vec![0.0f32; 5 * 17];
        for i in 0..4 {
            type_probs[i * 17 + usize::from(PAGE_LABEL)] = 0.15;
        }
        type_probs[4 * 17 + usize::from(PAGE_LABEL)] = 0.05;
        let texts = ["-5-", "Page 4", "Appendix 1, Page 1", "Page 4", "Page 9"];
        let starts = [false, true, true, true, true];
        decode_page_labels_viterbi(&mut regions, &pages, &boxes, &type_probs, &texts, &starts);
        assert_eq!(
            regions.roles,
            vec![PAGE_LABEL, PAGE_LABEL, PAGE_LABEL, FURNITURE, FURNITURE]
        );
    }

    #[test]
    fn parse_folio_candidate_handles_punctuated_page_keywords() {
        use super::parse_folio_candidate;
        assert_eq!(parse_folio_candidate("PAGE : 2"), Some((1, 2, true)));
        assert_eq!(parse_folio_candidate("PAGE:3"), Some((1, 3, true)));
        assert_eq!(parse_folio_candidate("Page - 14"), Some((1, 14, true)));
        assert_eq!(parse_folio_candidate("Page 4 of 23"), Some((1, 4, true)));
    }

    #[test]
    fn extract_speaker_spans_handles_quoted_dashed_and_period_speakers() {
        use super::extract_speaker_spans;
        assert_eq!(extract_speaker_spans("“ Q. What did he say ?"), vec![(2, 4)]);
        assert_eq!(extract_speaker_spans("“Q. Did he say anything further ?"), vec![(1, 3)]);
        assert_eq!(extract_speaker_spans("“ Mr. Travis\u{2014}I object"), vec![(2, 13)]);
        assert_eq!(extract_speaker_spans("Mr. B. What do you propose"), vec![(0, 6)]);
        assert_eq!(extract_speaker_spans("Dr. Campbell."), vec![(0, 13)]);
        assert_eq!(extract_speaker_spans("Q"), vec![(0, 1)]);
    }

    #[test]
    fn v2_tok_seq_pages_and_doc_ctx_forward_is_finite() {
        let mut all = HashMap::new();
        let add_lin = |map: &mut HashMap<String, Tensor>, prefix: &str, out: usize, inp: usize, bias: bool| {
            map.insert(format!("{prefix}.w_q"), Tensor::i8(&format!("{prefix}.w_q"), vec![out, inp], &vec![1i8; out * inp]));
            map.insert(format!("{prefix}.w_s"), Tensor::f32(&format!("{prefix}.w_s"), vec![out], &vec![0.01f32; out]));
            if bias {
                map.insert(format!("{prefix}.b"), Tensor::f32(&format!("{prefix}.b"), vec![out], &vec![0.0f32; out]));
            }
        };
        let add_ln = |map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize| {
            map.insert(format!("{prefix}.w"), Tensor::f32(&format!("{prefix}.w"), vec![dim], &vec![1.0f32; dim]));
            map.insert(format!("{prefix}.b"), Tensor::f32(&format!("{prefix}.b"), vec![dim], &vec![0.0f32; dim]));
        };
        let add_emb = |map: &mut HashMap<String, Tensor>, prefix: &str, rows: usize, dim: usize| {
            map.insert(format!("{prefix}.w"), Tensor::f32(&format!("{prefix}.w"), vec![rows, dim], &vec![0.05f32; rows * dim]));
        };
        let add_layer = |map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize, hd: usize, sb: bool| {
            add_ln(map, &format!("{prefix}.norm1"), dim);
            add_ln(map, &format!("{prefix}.norm2"), dim);
            add_lin(map, &format!("{prefix}.qkv"), 3 * dim, dim, true);
            add_lin(map, &format!("{prefix}.out"), dim, dim, true);
            add_ln(map, &format!("{prefix}.q_norm"), hd);
            add_ln(map, &format!("{prefix}.k_norm"), hd);
            add_lin(map, &format!("{prefix}.feed.0"), 2 * dim, dim, true);
            add_lin(map, &format!("{prefix}.feed.2"), dim, 2 * dim, true);
            if sb {
                add_lin(map, &format!("{prefix}.spatial_bias"), dim / hd, 7, true);
            }
        };

        let (d, td, ts_h) = (16, 16, 16);
        add_lin(&mut all, "detect.text.0", d, 12, true);
        add_ln(&mut all, "detect.text.2", d);
        add_lin(&mut all, "detect.tok_seq.proj", ts_h, 4, true);
        all.insert("detect.tok_seq.conv3_w".to_owned(), Tensor::f32("detect.tok_seq.conv3_w", vec![3, ts_h], &vec![0.1f32; 3 * ts_h]));
        all.insert("detect.tok_seq.conv3_b".to_owned(), Tensor::f32("detect.tok_seq.conv3_b", vec![ts_h], &vec![0.0f32; ts_h]));
        all.insert("detect.tok_seq.conv5_w".to_owned(), Tensor::f32("detect.tok_seq.conv5_w", vec![5, ts_h], &vec![0.1f32; 5 * ts_h]));
        all.insert("detect.tok_seq.conv5_b".to_owned(), Tensor::f32("detect.tok_seq.conv5_b", vec![ts_h], &vec![0.0f32; ts_h]));
        add_lin(&mut all, "detect.tok_seq.pw", ts_h, 2 * ts_h, true);
        add_lin(&mut all, "detect.tok_seq.attn", 4, ts_h, true);
        add_ln(&mut all, "detect.tok_seq.out.0", 3 * ts_h);
        add_lin(&mut all, "detect.tok_seq.out.1", d, 3 * ts_h, true);

        add_lin(&mut all, "detect.position.0", d, 6, true);
        add_lin(&mut all, "detect.position.2", d, d, true);
        add_ln(&mut all, "detect.position.4", d);
        add_lin(&mut all, "detect.look.0", d, 264, true);
        add_ln(&mut all, "detect.look.2", d);
        add_emb(&mut all, "detect.anchor", 10, d);
        add_lin(&mut all, "detect.decided.0", d, 27, true);
        add_ln(&mut all, "detect.decided.2", d);
        add_lin(&mut all, "detect.fuse", d, 5 * d, true);
        add_layer(&mut all, "detect.pre.0", d, 16, true);
        add_layer(&mut all, "detect.post.0", d, 16, true);
        add_lin(&mut all, "detect.trans_geom.0", d, 12, true);
        add_lin(&mut all, "detect.trans_geom.2", d, d, true);
        add_ln(&mut all, "detect.trans_fuse.0", 3 * d);
        add_lin(&mut all, "detect.trans_fuse.1", d, 3 * d, true);
        add_lin(&mut all, "detect.trans_fuse.3", d, d, true);
        for hname in ["detect.successor", "detect.predecessor"] {
            add_lin(&mut all, &format!("{hname}.q"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.k"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.r.0"), 64, 18, true);
            add_lin(&mut all, &format!("{hname}.r.2"), 1, 64, true);
        }
        add_lin(&mut all, "detect.role", 34, d, true);
        add_lin(&mut all, "detect.flags", 2, d, true);
        add_lin(&mut all, "detect.table_col", 16, d, true);
        add_lin(&mut all, "detect.speaker", 1, d, true);

        add_lin(&mut all, "templates.row.0", d, 20, true);
        add_ln(&mut all, "templates.row.2", d);
        add_lin(&mut all, "templates.pool", d, d, true);
        add_layer(&mut all, "templates.encoder.0", d, 16, false);
        add_lin(&mut all, "templates.back.0", d, d, true);
        add_ln(&mut all, "templates.back.1", d);

        add_lin(&mut all, "pages.in_proj.0", d, 3 * d, true);
        add_ln(&mut all, "pages.in_proj.2", d);
        add_layer(&mut all, "pages.encoder.0", d, 16, false);
        add_ln(&mut all, "pages.back.0", d);
        add_lin(&mut all, "pages.back.1", 3 * d, d, true);

        add_lin(&mut all, "order.pool.0", d, d, true);
        add_lin(&mut all, "order.pool.2", 1, d, true);
        add_emb(&mut all, "order.role.0", 17, d);
        add_ln(&mut all, "order.role.2", d);
        add_lin(&mut all, "order.fuse", d, 4 * d, true);
        add_lin(&mut all, "order.geom", d, 8, true);
        add_layer(&mut all, "order.encoder.0", d, 16, false);
        add_layer(&mut all, "order.encoder.1", d, 16, false);
        add_ln(&mut all, "order.doc_ctx.0", 2 * d);
        add_lin(&mut all, "order.doc_ctx.1", d, 2 * d, true);
        add_lin(&mut all, "order.doc_ctx.3", d, d, true);
        add_ln(&mut all, "order.global_blocks.in_proj.0", 2 * d);
        add_lin(&mut all, "order.global_blocks.in_proj.1", d, 2 * d, true);
        add_lin(&mut all, "order.global_blocks.in_proj.3", d, d, true);
        add_layer(&mut all, "order.global_blocks.encoder.0", d, 16, false);
        add_ln(&mut all, "order.global_blocks.back.0", d);
        add_lin(&mut all, "order.global_blocks.back.1", d, d, true);
        for hname in ["order.goes_on", "order.note_of", "order.successor"] {
            add_lin(&mut all, &format!("{hname}.q"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.k"), 8, d, true);
            add_lin(&mut all, &format!("{hname}.r.0"), 64, 25, true);
            add_lin(&mut all, &format!("{hname}.r.2"), 1, 64, true);
        }
        add_lin(&mut all, "order.role_head", 17, d, true);
        add_lin(&mut all, "order.start_head", 1, d, true);
        add_lin(&mut all, "order.doc_kind_head", 15, d, true);

        for tname in ["headings", "bodies"] {
            add_emb(&mut all, &format!("{tname}.node_role"), 17, td);
            add_emb(&mut all, &format!("{tname}.node_fam"), 64, td);
            add_lin(&mut all, &format!("{tname}.node_geom"), td, 4, true);
            add_lin(&mut all, &format!("{tname}.enclosing"), td, d, false);
            add_lin(&mut all, &format!("{tname}.opener_proj"), td, d, false);
            add_layer(&mut all, &format!("{tname}.layers.0"), td, 16, false);
            add_lin(&mut all, &format!("{tname}.parent.q"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.parent.k"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.sibling.q"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.sibling.k"), 8, td, true);
            add_lin(&mut all, &format!("{tname}.gap"), 4, td, true);
        }

        let tree_tbl: super::super::trees::Tables = serde_json::from_value(serde_json::json!({
            "table": vec![[0.0f32, 0.0f32]; 105],
            "scale": [[0.0f32, 0.0f32], [0.0f32, 0.0f32]],
            "offsets": [0, 19, 31, 79, 88, 104],
        }))
        .unwrap();
        let meta = Meta {
            width: 92,
            text_dim: 4,
            text_parts: 3,
            d,
            classes: 34,
            row_width: 20,
            line_window: 8,
            line_far: [0.0, 0.0],
            line_block: 4,
            order_block: 4,
            link_dim: 8,
            order_window: 16,
            order_link_dim: 8,
            order_far: HashMap::new(),
            normalize: true,
            vocab_size: 4,
            unknown: 1,
            tok_seq_dim: ts_h,
            page_layers: 1,
            order_doc_ctx: true,
            order_global_layers: 1,
            order_geom: true,
            order_d: d,
            has_role_crf: false,
            trees: HashMap::from([("headings".to_owned(), tree_tbl)]),
        };
        let net = super::super::net::Net::from_tensors(&all, &meta).unwrap();
        assert!(net.has_tok_seq());
        let tok_vecs = vec![0.25f32; 5 * 4];
        let tok_counts = [3usize, 0, 2];
        let det = net.run_detect(
            &vec![0.1f32; 4 * 264],
            &vec![0.1f32; 4 * 12],
            &tok_vecs,
            &tok_counts,
            &[0.1, 0.05, 0.5, 0.09, 0.1, 0.45, 0.5, 0.50, 0.4, 0.90, 0.6, 0.93, 0.0, 0.0, 0.0, 0.0],
            &[0, 0, 1, -1],
            &[0, 1, 2, 0],
            &vec![0.0f32; 4 * 27],
            &[true, true, true, false],
            &[0, 0, 0, 0],
            &vec![0.0f32; 20],
            3,
            4,
            1,
            &meta,
            1,
        );
        assert_eq!(det.role.len(), 3 * 34);
        assert!(det.role.iter().all(|v| v.is_finite()));
        assert!(det.states.iter().all(|v| v.is_finite()));
        let ord = net.run_order(
            &det.states,
            &[0, 0, 1],
            &vec![0.1f32; 4 * d],
            &vec![0.1f32; 4 * d],
            &[1, 3, 0, 0],
            &[true, true, false, false],
            &[0.1, 0.05, 0.5, 0.5, 0.4, 0.9, 0.6, 0.93, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[0, 1, -1, -1],
            &[0, 0],
            &[0, 1],
            &[0],
            &[0],
            &[false],
            &[0],
            &[0],
            4,
            &meta,
            1,
        );
        assert_eq!(ord.regions.len(), 4 * d);
        assert!(ord.regions.iter().all(|v| v.is_finite()));

        // Verify asymmetric order_d = 16 vs line d = 32 and optional role_crf tensors.
        let (ad, aod, atd) = (32usize, 16usize, 16usize);
        let mut asym = HashMap::new();
        add_lin(&mut asym, "detect.text.0", ad, 12, true);
        add_ln(&mut asym, "detect.text.2", ad);
        add_lin(&mut asym, "detect.position.0", ad, 6, true);
        add_lin(&mut asym, "detect.position.2", ad, ad, true);
        add_ln(&mut asym, "detect.position.4", ad);
        add_lin(&mut asym, "detect.look.0", ad, 302, true);
        add_ln(&mut asym, "detect.look.2", ad);
        add_emb(&mut asym, "detect.anchor", 10, ad);
        add_lin(&mut asym, "detect.decided.0", ad, 27, true);
        add_ln(&mut asym, "detect.decided.2", ad);
        add_lin(&mut asym, "detect.fuse", ad, 5 * ad, true);
        add_layer(&mut asym, "detect.pre.0", ad, 16, true);
        add_layer(&mut asym, "detect.post.0", ad, 16, true);
        add_lin(&mut asym, "detect.trans_geom.0", ad, 12, true);
        add_lin(&mut asym, "detect.trans_geom.2", ad, ad, true);
        add_ln(&mut asym, "detect.trans_fuse.0", 3 * ad);
        add_lin(&mut asym, "detect.trans_fuse.1", ad, 3 * ad, true);
        add_lin(&mut asym, "detect.trans_fuse.3", ad, ad, true);
        for hname in ["detect.successor", "detect.predecessor"] {
            add_lin(&mut asym, &format!("{hname}.q"), 8, ad, true);
            add_lin(&mut asym, &format!("{hname}.k"), 8, ad, true);
            add_lin(&mut asym, &format!("{hname}.r.0"), 64, 18, true);
            add_lin(&mut asym, &format!("{hname}.r.2"), 1, 64, true);
        }
        add_lin(&mut asym, "detect.role", 34, ad, true);
        asym.insert("detect.role_crf".to_owned(), Tensor::f32("detect.role_crf", vec![34, 34], &vec![0.05f32; 34 * 34]));
        asym.insert("detect.role_crf_start".to_owned(), Tensor::f32("detect.role_crf_start", vec![34], &vec![0.01f32; 34]));
        add_lin(&mut asym, "detect.flags", 2, ad, true);
        add_lin(&mut asym, "detect.table_col", 16, ad, true);
        add_lin(&mut asym, "detect.speaker", 1, ad, true);
        add_lin(&mut asym, "templates.row.0", ad, 20, true);
        add_ln(&mut asym, "templates.row.2", ad);
        add_lin(&mut asym, "templates.pool", ad, ad, true);
        add_layer(&mut asym, "templates.encoder.0", ad, 16, false);
        add_lin(&mut asym, "templates.back.0", ad, ad, true);
        add_ln(&mut asym, "templates.back.1", ad);

        add_lin(&mut asym, "order.pool.0", ad, ad, true);
        add_lin(&mut asym, "order.pool.2", 1, ad, true);
        add_emb(&mut asym, "order.role.0", 17, aod);
        add_ln(&mut asym, "order.role.2", aod);
        add_lin(&mut asym, "order.fuse", aod, 3 * ad + aod, true);
        add_layer(&mut asym, "order.encoder.0", aod, 16, false);
        for hname in ["order.goes_on", "order.note_of", "order.successor"] {
            add_lin(&mut asym, &format!("{hname}.q"), 8, aod, true);
            add_lin(&mut asym, &format!("{hname}.k"), 8, aod, true);
            add_lin(&mut asym, &format!("{hname}.r.0"), 64, 25, true);
            add_lin(&mut asym, &format!("{hname}.r.2"), 1, 64, true);
        }
        add_lin(&mut asym, "order.role_head", 17, aod, true);
        add_lin(&mut asym, "order.start_head", 1, aod, true);
        add_lin(&mut asym, "order.doc_kind_head", 15, aod, true);

        for tname in ["headings", "bodies"] {
            add_emb(&mut asym, &format!("{tname}.node_role"), 17, atd);
            add_emb(&mut asym, &format!("{tname}.node_fam"), 64, atd);
            add_lin(&mut asym, &format!("{tname}.node_geom"), atd, 4, true);
            add_lin(&mut asym, &format!("{tname}.enclosing"), atd, aod, false);
            add_lin(&mut asym, &format!("{tname}.opener_proj"), atd, ad, false);
            add_layer(&mut asym, &format!("{tname}.layers.0"), atd, 16, false);
            add_lin(&mut asym, &format!("{tname}.parent.q"), 8, atd, true);
            add_lin(&mut asym, &format!("{tname}.parent.k"), 8, atd, true);
            add_lin(&mut asym, &format!("{tname}.sibling.q"), 8, atd, true);
            add_lin(&mut asym, &format!("{tname}.sibling.k"), 8, atd, true);
            add_lin(&mut asym, &format!("{tname}.gap"), 4, atd, true);
        }
        let asym_meta = Meta {
            width: 136,
            text_dim: 4,
            text_parts: 3,
            d: ad,
            classes: 34,
            row_width: 20,
            line_window: 8,
            line_far: [0.0, 0.0],
            line_block: 4,
            order_block: 4,
            link_dim: 8,
            order_window: 16,
            order_link_dim: 8,
            order_far: HashMap::new(),
            normalize: true,
            vocab_size: 4,
            unknown: 1,
            tok_seq_dim: 0,
            page_layers: 0,
            order_doc_ctx: false,
            order_global_layers: 0,
            order_geom: false,
            order_d: aod,
            has_role_crf: true,
            trees: HashMap::new(),
        };
        let asym_net = super::super::net::Net::from_tensors(&asym, &asym_meta).unwrap();
        assert!(asym_net.role_crf().is_some());
        let adet = asym_net.run_detect(
            &vec![0.1f32; 4 * 302],
            &vec![0.1f32; 4 * 12],
            &[],
            &[],
            &[0.1, 0.05, 0.5, 0.09, 0.1, 0.45, 0.5, 0.50, 0.4, 0.90, 0.6, 0.93, 0.0, 0.0, 0.0, 0.0],
            &[0, 0, 1, -1],
            &[0, 1, 2, 0],
            &vec![0.0f32; 4 * 27],
            &[true, true, true, false],
            &[0, 0, 0, 0],
            &vec![0.0f32; 20],
            3,
            4,
            1,
            &asym_meta,
            1,
        );
        assert_eq!(adet.states.len(), 3 * ad);
        let aord = asym_net.run_order(
            &adet.states,
            &[0, 0, 1],
            &vec![0.1f32; 4 * ad],
            &vec![0.1f32; 4 * ad],
            &[1, 3, 0, 0],
            &[true, true, false, false],
            &[0.1, 0.05, 0.5, 0.5, 0.4, 0.9, 0.6, 0.93, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[0, 1, -1, -1],
            &[0, 0],
            &[0, 1],
            &[0],
            &[0],
            &[false],
            &[0],
            &[0],
            4,
            &asym_meta,
            1,
        );
        assert_eq!(aord.regions.len(), 4 * aod);
        assert!(aord.regions.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "encoder")]
    #[test]
    fn clamp_mid_page_notes_preserves_table_digits_and_bridges_trapped_gaps() {
        use super::{HEADING, Lines, TABLE, TEXT, clamp_mid_page_notes};
        let t_open = usize::from(TABLE) * 2 + 1;
        let t_cont = usize::from(TABLE) * 2;
        let h_open = usize::from(HEADING) * 2 + 1;
        let p_open = usize::from(TEXT) * 2 + 1;
        let mut lines = Lines {
            roles: vec![t_open, t_cont, h_open, t_open, t_cont, p_open, p_open],
            marked: vec![false; 7],
            starts: vec![false; 7],
            links: (0..7).collect(),
        };
        let probs = vec![0.0f32; 7 * 17];
        let pages = [0usize, 0, 0, 0, 0, 1, 1];
        let boxes = [
            0.10, 0.20, 0.40, 0.22, // 0: "CHANNEL PLANTING"
            0.42, 0.20, 0.44, 0.22, // 1: "1" narrow digit inside table -> MUST stay TABLE
            0.20, 0.23, 0.60, 0.25, // 2: "LANDSCAPE DRAWINGS" heading gap -> bridges to TABLE
            0.10, 0.26, 0.40, 0.28, // 3: "Greenland" -> TABLE
            0.10, 0.29, 0.12, 0.31, // 4: "2" -> stays TABLE
            0.10, 0.50, 0.80, 0.52, // 5: body TEXT
            0.82, 0.50, 0.84, 0.52, // 6: lone prose TEXT
        ];
        // Make line 6 accidentally TABLE on page 1 away from any TABLE -> gets demoted
        lines.roles[6] = t_open;
        let ev = crate::model::evidence::Evidence::default();
        let fences = crate::model::fences::Fences::default();
        let table = crate::model::machine::lines::LineTable {
            readings: vec![vec![]; 7],
            references: vec![vec![]; 7],
            looks: vec![0; 7],
            margin_rows: HashMap::new(),
            margins: HashMap::new(),
        };
        let views: Vec<crate::model::machine::machine::LineView<'_>> = (0..7)
            .map(|k| crate::model::machine::machine::LineView {
                place: k as u32,
                evidence: &ev,
                fences: &fences,
                table: &table,
            })
            .collect();
        let texts = ["CHANNEL PLANTING", "1", "LANDSCAPE DRAWINGS", "Greenland", "2", "See note", "3"];
        let mut type_probs = probs;
        clamp_mid_page_notes(&mut lines, &mut type_probs, &pages, &boxes, &views, &texts);
        assert_eq!((lines.roles[1] / 2) as u8, TABLE);
        assert_eq!((lines.roles[2] / 2) as u8, TABLE);
        assert_eq!((lines.roles[4] / 2) as u8, TABLE);
        assert_eq!((lines.roles[6] / 2) as u8, TEXT);
    }
}
