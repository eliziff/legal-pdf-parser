//! The document read whole: one reading of every line chosen at once, nothing claimed by a first pass.
//! Five parts read the document, each over all of it and solved exactly, and are made to agree on what
//! they share by dual decomposition:
//! - the lines' roles: every line's region and whether it opens a unit, by Viterbi over the whole
//!   document, the state in each column (the text's, a parallel translation's) the region open in the
//!   body's stream and the one before it (a paragraph may go on past a quotation), and whether a note is
//!   open in the notes' stream, over the states reachable;
//! - the numbers: every line-opening marker reading is a candidate; a candidate continues another of
//!   its family whose value is one less, earlier in the document, each with one successor at most and
//!   one predecessor at most, each family's value pair (v, v + 1) its own exact assignment; the lines
//!   that open a constituent document, each worth its evidence less the links it would cut; each chain
//!   one role for all its members (a paragraph's, a provision's, a list item's, a quotation's, a
//!   heading's, another unit's number), the role worth the most over its members and links;
//! - the notes: every reference mark is answered by at most one note label of its number, on its page
//!   or the two after; a note may answer several marks;
//! - the outline: which lines open headings and at what level, by dynamic programming over the lines
//!   that may, on the open heading's level, a document's start opening none;
//! - the body: which lines open body units and at what depth, by dynamic programming over the lines that
//!   may, on the open depth, as the outline's levels are read.
//!
//! What they share: a line opens a unit of a region on its marker exactly where its number counts in
//! that region's role; a line opens a note exactly where its label is a note's; a line opens a heading
//! exactly where the outline holds one; a line opens a body unit exactly where the body part gives it a
//! depth. The prices on those facts move until the parts agree (or the rounds run out: the roles' regions
//! then stand, the numbers deciding the markers, the notes the notes' numbers, the outline and the body the
//! roles' headings' levels and body units' depths). The reading is the moves the emit turns into the
//! consumer structure.
//!
//! heading's level given the open one's, a body unit's depth given the open one's, a line's opening a
//! constituent document; each over features the
//! whole document's candidates give (how far a number's family runs before and after it, how many of it
//! the document holds, what stands between two numbers or a mark and a label, a heading's template over
//! the document, the printed contents entry it answers and that entry's tier), never over a reading. How much each part's scores weigh against the others' is learned
//!

use super::*;
use serde::{Deserialize, Serialize};

/// The local scores' classes a line is read among: those at this probability or more, and the ones the
/// numbers and notes need, at most this many by the local scores.
const KEEP: f64 = 1e-3;
const MOST: usize = 10;
/// The parts' scores without heads (log-odds).
const LINK: f32 = 3.0;
const PAIR: f32 = 3.0;
const ROUNDS: usize = 40;
/// The body regions a body continuation goes on in (the state's region slots), 0 for none.
const SLOTS: usize = 17;

/// A number's roles, the heads' classes: none, and the openings it may number.
pub(crate) const ROLES: usize = 7;
pub(crate) const NUMBER_WIDTH: usize = 68;
pub(crate) const LINK_WIDTH: usize = 48;
pub(crate) const PAIR_WIDTH: usize = 22;
pub(crate) const OUTLINE_WIDTH: usize = 55;
pub(crate) const START_WIDTH: usize = 32;
pub(crate) const DEPTH_WIDTH: usize = 53;

/// The weights of the parts' scores against each other, in this order: the local scores' log-probability,
/// a paragraph resumed past another unit, a numbered opening on its marker, a counted number's role, a
/// link, a pair, a note opened, a heading's level, a start's log-odds, a start, a heading opened, a body
/// unit's depth.
pub(crate) const WEIGHTS: usize = 12;
const W_LOCAL: usize = 0;
const W_RESUME: usize = 1;
const W_MARKED: usize = 2;
const W_NUMBER: usize = 3;
const W_LINK: usize = 4;
const W_PAIR: usize = 5;
const W_NOTE: usize = 6;
const W_LEVEL: usize = 7;
const W_START: usize = 8;
const W_START_BIAS: usize = 9;
const W_HEADING: usize = 10;
const W_DEPTH: usize = 11;
pub(crate) const PRIOR_WEIGHTS: [f64; WEIGHTS] = [1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, -2.0, 0.0, 1.0];

/// The role a region's opening gives its number.
fn role_of(region: u8) -> usize {
    match region {
        1 => 1,
        16 => 2,
        2 => 3,
        4 => 4,
        3 => 5,
        r if numbered(r) => 6,
        _ => 0,
    }
}

fn numbered(region: u8) -> bool {
    [1u8, 2, 3, 4, 7, 8, 10, 14, 16].contains(&region)
}

pub(crate) struct Heads {
    number: Forest,
    link: Forest,
    pair: Forest,
    outline: Forest,
    start: Forest,
    depth: Forest,
}

impl Heads {
    pub(crate) fn read(folder: &Path) -> Result<Self, String> {
        Ok(Self {
            number: Forest::read(&folder.join("number.txt"), NUMBER_WIDTH, ROLES)?,
            link: Forest::read(&folder.join("link.txt"), LINK_WIDTH, 1)?,
            pair: Forest::read(&folder.join("pair.txt"), PAIR_WIDTH, 1)?,
            outline: Forest::read(&folder.join("outline.txt"), OUTLINE_WIDTH, LEVEL_CLASSES)?,
            start: Forest::read(&folder.join("start.txt"), START_WIDTH, 1)?,
            depth: Forest::read(&folder.join("depth.txt"), DEPTH_WIDTH, LEVEL_CLASSES)?,
        })
    }
}

pub(crate) fn read_weights(path: &Path) -> Result<[f64; WEIGHTS], String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let values: Vec<f64> = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    values.try_into().map_err(|_| format!("{}: not {WEIGHTS} weights", path.display()))
}

/// A line-opening number: its line, its reading's index there, family and value.
#[derive(Clone, Debug)]
struct Number {
    line: usize,
    reading: usize,
    family: String,
    value: u32,
}



/// A whole reading: each line's choice (class, on its marker), each line's counted number (reading,
/// role), the links kept, the lines that open a constituent document, the pairs chosen, the labels that
/// open notes, each line's heading level.
#[derive(Clone, Debug, Default)]
pub(crate) struct Solution {
    path: Vec<(u16, bool)>,
    line_choice: Vec<Option<(u8, u8)>>,
    links: Vec<usize>,
    starts: Vec<bool>,
    pairs: Vec<usize>,
    notes: Vec<bool>,
    levels: Vec<Option<i8>>,
    depths: Vec<Option<u8>>,
    chain_of: Vec<Option<usize>>,
}

/// The body's state through a reading: in each column (the text's, a parallel translation's) the region
/// open in the body's stream and the one before it; a note open in the notes' stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Stream {
    body: [u8; 2],
    before: [u8; 2],
    note: bool,
}

/// The state after a line of `column` makes its region and opening, and whether it resumed the unit its
/// column's stream held before (None: a continuation of nothing open).
fn step_state(region: u8, opens: bool, state: Stream, column: usize) -> Option<(Stream, bool)> {
    let mut next = state;
    match stream_of(region) {
        0 if region != 0 => {
            let (body, before) = (state.body[column], state.before[column]);
            if opens || region == body {
                if region != body {
                    next.before[column] = body;
                    next.body[column] = region;
                }
                Some((next, false))
            } else if region == before {
                next.before[column] = body;
                next.body[column] = region;
                Some((next, true))
            } else {
                None
            }
        }
        1 => {
            if !opens && !state.note {
                return None;
            }
            next.note = true;
            Some((next, false))
        }
        _ => Some((next, false)),
    }
}

/// The lines' roles under the prices: the best reading by Viterbi over the states reachable, each line's
fn roles(problem: &Problem, w: &[f64; WEIGHTS], role_price: &[[f64; ROLES]], note_price: &[f64], heading_price: &[f64], body_price: &[f64], cost: bool, toward: f64) -> Vec<(u16, bool)> {
    let n = problem.choices.len();
    let mut layer: Vec<(Stream, f64)> = vec![(Stream::default(), 0.0)];
    let mut back: Vec<Vec<(u32, u16)>> = Vec::with_capacity(n);
    for (k, options) in problem.choices.iter().enumerate() {
        let column = usize::from(problem.columns.get(k).copied().unwrap_or(false));
        let gains: Vec<f64> = options.iter().map(|&(class, marked, local)| {
            let region = (class / 2) as u8;
            let opens = class % 2 == 1;
            let mut gain = w[W_LOCAL] * f64::from(local);
            if marked {
                gain += w[W_MARKED] + role_price[k][role_of(region)];
            }
            if opens && region == NOTE {
                gain += note_price[k];
            }
            if opens && region == HEADING {
                gain += w[W_HEADING] + heading_price[k];
            }
            if opens && RANKED_BODY.contains(&region) {
                gain += body_price[k];
            }
                gain += 1.0;
            }
                gain += if marked == marked_gold { toward } else { toward / 2.0 };
            }
            gain
        }).collect();
        let mut index: HashMap<Stream, usize> = HashMap::new();
        let mut next: Vec<(Stream, f64)> = Vec::new();
        let mut from: Vec<(u32, u16)> = Vec::new();
        for (j, &(state, score)) in layer.iter().enumerate() {
            for (c, &(class, _, _)) in options.iter().enumerate() {
                let Some((target, resumed)) = step_state((class / 2) as u8, class % 2 == 1, state, column) else { continue };
                let total = score + gains[c] + if resumed { w[W_RESUME] } else { 0.0 };
                match index.get(&target) {
                    Some(&at) if total <= next[at].1 => {}
                    Some(&at) => {
                        next[at].1 = total;
                        from[at] = (j as u32, c as u16);
                    }
                    None => {
                        index.insert(target, next.len());
                        next.push((target, total));
                        from.push((j as u32, c as u16));
                    }
                }
            }
        }
        if next.is_empty() {
            // No choice goes on from any state: the line opens text.
            next = layer.iter().map(|&(s, score)| (s, score)).collect();
            from = (0..layer.len()).map(|j| (j as u32, u16::MAX)).collect();
        }
        back.push(from);
        layer = next;
    }
    let mut at = (0..layer.len()).max_by(|&a, &b| layer[a].1.total_cmp(&layer[b].1)).unwrap_or(0);
    let mut path = vec![(u16::from(TEXT) * 2 + 1, false); n];
    for k in (0..n).rev() {
        let (previous, c) = back[k][at];
        if c != u16::MAX {
            let (class, marked, _) = problem.choices[k][usize::from(c)];
            path[k] = (class, marked);
        }
        at = previous as usize;
    }
    path
}





/// A ladder read whole: over the lines `table` holds scores for (each step's log-odds given the open step,
/// by open step), which take a step and which, by dynamic programming on the open step, a start opening
/// none; a step's worth its line's price and its weighted log-odds (and, for the reachability check, a pull
    let n = price.len();
    let mut score = vec![f64::NEG_INFINITY; LEVEL_CLASSES];
    score[0] = 0.0;
    let mut back: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for k in 0..n {
        if starts[k] {
            let best = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let from = (0..LEVEL_CLASSES).max_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap_or(0);
            score = vec![f64::NEG_INFINITY; LEVEL_CLASSES];
            score[0] = best;
            back.push((k, (0..LEVEL_CLASSES).map(|_| (from, usize::MAX)).collect()));
        }
        let Some(levels) = table.get(k).filter(|levels| !levels.is_empty()) else { continue };
        let mut next = score.clone();
        let mut from: Vec<(usize, usize)> = (0..LEVEL_CLASSES).map(|s| (s, 0)).collect();
        for open in 0..LEVEL_CLASSES {
            if score[open] == f64::NEG_INFINITY {
                continue;
            }
            for level in 1..LEVEL_CLASSES {
                let total = score[open] + price[k] + weight * f64::from(levels[open][level]) + pull(level);
                if total > next[level] {
                    next[level] = total;
                    from[level] = (open, level);
                }
            }
        }
        back.push((k, from));
        score = next;
    }
    let mut out = vec![None; n];
    let mut s = (0..LEVEL_CLASSES).max_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap_or(0);
    for (k, from) in back.iter().rev() {
        let (previous, level) = from[s];
        if level != usize::MAX && level > 0 {
            out[*k] = Some(level);
        }
        s = previous;
    }
    out
}

/// The best one-to-one pairing of `left` with `right` by `worth` (None: no edge): exactly by search over
/// the right's choices where both sets are small, else each edge best first.
fn assignment(left: &[usize], right: &[usize], worth: impl Fn(usize, usize) -> Option<f64>) -> Vec<(usize, usize)> {
    let edges: Vec<Vec<Option<f64>>> = left.iter().map(|&l| right.iter().map(|&r| worth(l, r)).collect()).collect();
    if left.len() <= 8 && right.len() <= 8 {
        fn search(at: usize, edges: &[Vec<Option<f64>>], used: &mut Vec<bool>, current: &mut Vec<Option<usize>>, best: &mut (f64, Vec<Option<usize>>), total: f64) {
            if at == edges.len() {
                if total > best.0 {
                    *best = (total, current.clone());
                }
                return;
            }
            current.push(None);
            search(at + 1, edges, used, current, best, total);
            current.pop();
            for (r, edge) in edges[at].iter().enumerate() {
                if let (Some(w), false) = (edge, used[r]) {
                    used[r] = true;
                    current.push(Some(r));
                    search(at + 1, edges, used, current, best, total + w);
                    current.pop();
                    used[r] = false;
                }
            }
        }
        let mut best = (0.0, vec![None; left.len()]);
        search(0, &edges, &mut vec![false; right.len()], &mut Vec::new(), &mut best, 0.0);
        return best.1.iter().enumerate().filter_map(|(l, r)| r.map(|r| (left[l], right[r]))).collect();
    }
    let mut all: Vec<(f64, usize, usize)> = edges.iter().enumerate()
        .flat_map(|(l, row)| row.iter().enumerate().filter_map(move |(r, w)| w.map(|w| (w, l, r)))).collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut left_used, mut right_used) = (vec![false; left.len()], vec![false; right.len()]);
    let mut out = Vec::new();
    for (_, l, r) in all {
        if !left_used[l] && !right_used[r] {
            left_used[l] = true;
            right_used[r] = true;
            out.push((left[l], right[r]));
        }
    }
    out
}

/// The document's whole reading under weights `w`: the five parts made to agree by dual decomposition;
pub(crate) fn solve(problem: &Problem, w: &[f64; WEIGHTS], cost: bool, toward: f64) -> Solution {
    let n = problem.choices.len();
    let mut role_price = vec![[0f64; ROLES]; n];
    let mut note_price = vec![0.0; n];
    let mut heading_price = vec![0.0; n];
    let mut body_price = vec![0.0; n];
    let negated = |prices: &[[f64; ROLES]]| prices.iter().map(|p| p.map(|x| -x)).collect::<Vec<_>>();
    let flip = |prices: &[f64]| prices.iter().map(|p| -p).collect::<Vec<_>>();
    let may_head: Vec<bool> = (0..n).map(|k| problem.levels.get(k).is_some_and(|l| !l.is_empty())).collect();
    let may_body: Vec<bool> = (0..n).map(|k| problem.depths.get(k).is_some_and(|l| !l.is_empty())).collect();
    let is_label: Vec<bool> = {
        let mut out = vec![false; n];
        for &(line, _, _) in &problem.labels {
            out[line as usize] = true;
        }
        out
    };
    let mut solution = Solution::default();
    for round in 0..ROUNDS {
        let path = roles(problem, w, &role_price, &note_price, &heading_price, &body_price, cost, toward);
        let (line_choice, links, starts, chain_of) = numbers_part(problem, w, &negated(&role_price), toward);
        let (pairs, notes) = notes_part(problem, w, &flip(&note_price), toward);
        let levels = outline_part(problem, w, &starts, &flip(&heading_price), toward);
        let depths = depth_part(problem, w, &starts, &flip(&body_price), toward);
        let step = 1.0 / (1.0 + round as f64);
        let mut agree = true;
        for k in 0..n {
            let (class, marked) = path[k];
            let (region, opens) = ((class / 2) as u8, class % 2 == 1);
            let said = if marked { role_of(region) } else { 0 };
            let counted = line_choice[k].map_or(0, |(_, role)| usize::from(role));
            if said != counted {
                agree = false;
                if counted > 0 {
                    role_price[k][counted] += step;
                }
                if said > 0 {
                    role_price[k][said] -= step;
                }
            }
            if is_label[k] && (opens && region == NOTE) != notes[k] {
                agree = false;
                note_price[k] += step * if notes[k] { 1.0 } else { -1.0 };
            }
            if may_head[k] && (opens && region == HEADING) != levels[k].is_some() {
                agree = false;
                heading_price[k] += step * if levels[k].is_some() { 1.0 } else { -1.0 };
            }
            if may_body[k] && (opens && RANKED_BODY.contains(&region)) != depths[k].is_some() {
                agree = false;
                body_price[k] += step * if depths[k].is_some() { 1.0 } else { -1.0 };
            }
        }
        solution = Solution { path, line_choice, links, starts, pairs, notes, levels, depths, chain_of };
        if agree {
            break;
        }
    }
    // Where the parts still differ, the roles' regions stand: the outline levels the roles' headings, the
    // depths their body units.
    let forced = |wanted: &dyn Fn(u8, bool) -> bool| -> Vec<f64> {
        (0..n).map(|k| { let (c, _) = solution.path[k]; if wanted((c / 2) as u8, c % 2 == 1) { 1e6 } else { -1e6 } }).collect()
    };
    let heads = forced(&|region, opens| opens && region == HEADING);
    let bodies = forced(&|region, opens| opens && RANKED_BODY.contains(&region));
    solution.levels = outline_part(problem, w, &solution.starts, &heads, toward);
    solution.depths = depth_part(problem, w, &solution.starts, &bodies, toward);
    solution
}

/// A reading's totals, one per weight: what each part's scores sum to over the reading.
pub(crate) fn totals(problem: &Problem, solution: &Solution) -> [f64; WEIGHTS] {
    let mut t = [0f64; WEIGHTS];
    let mut stream = Stream::default();
    for (k, &(class, marked)) in solution.path.iter().enumerate() {
        let local = problem.choices[k].iter().find(|&&(c, m, _)| c == class && m == marked).map_or(-20.0, |&(_, _, l)| f64::from(l));
        t[W_LOCAL] += local;
        t[W_MARKED] += f64::from(u8::from(marked));
        let (region, opens) = ((class / 2) as u8, class % 2 == 1);
        let column = usize::from(problem.columns.get(k).copied().unwrap_or(false));
        if let Some((next, resumed)) = step_state(region, opens, stream, column) {
            stream = next;
            t[W_RESUME] += f64::from(u8::from(resumed));
        }
        if opens && region == HEADING {
            t[W_HEADING] += 1.0;
        }
    }
    let number_at: HashMap<(u32, u8), usize> = problem.numbers.iter().enumerate().map(|(i, &(line, reading, _, _))| ((line, reading), i)).collect();
    for (k, choice) in solution.line_choice.iter().enumerate() {
        if let Some((reading, role)) = choice {
            if let Some(&i) = number_at.get(&(k as u32, *reading)) {
                t[W_NUMBER] += f64::from(problem.unary[i][usize::from(*role)]);
            }
        }
    }
    t[W_LINK] = solution.links.iter().map(|&j| f64::from(problem.links[j].2)).sum();
    t[W_PAIR] = solution.pairs.iter().map(|&j| f64::from(problem.pairs[j].3)).sum();
    t[W_NOTE] = problem.labels.iter().filter(|&&(line, _, _)| solution.notes.get(line as usize).copied().unwrap_or(false)).count() as f64;
    let mut open = 0usize;
    for k in 0..solution.levels.len() {
        if solution.starts.get(k).copied().unwrap_or(false) {
            open = 0;
        }
        if let (Some(level), Some(levels)) = (solution.levels[k], problem.levels.get(k).filter(|l| !l.is_empty())) {
            t[W_LEVEL] += f64::from(levels[open][level as usize]);
            open = level as usize;
        }
    }
    for (k, &started) in solution.starts.iter().enumerate() {
        if started {
            t[W_START] += f64::from(problem.starts[k].unwrap_or(0.0));
            t[W_START_BIAS] += 1.0;
        }
    }
    let mut open = 0usize;
    for k in 0..solution.depths.len() {
        if solution.starts.get(k).copied().unwrap_or(false) {
            open = 0;
        }
        if let (Some(depth), Some(depths)) = (solution.depths[k], problem.depths.get(k).filter(|d| !d.is_empty())) {
            t[W_DEPTH] += f64::from(depths[open][usize::from(depth)]);
            open = usize::from(depth);
        }
    }
    t
}


/// A line feature's value on line `k`.
fn feature(table: &LineTable, k: usize, name: &str) -> f32 {
    LINE_FEATURES.iter().position(|n| *n == name).map_or(0.0, |at| table.row(k)[at])
}

/// What the whole document's numbers say of each: its nearest earlier number of its family a value less
/// and nearest later a value more, how far the family runs back and on through them, how many numbers
/// each family holds, and the families by size.
struct Context {
    pred: Vec<Option<usize>>,
    succ: Vec<Option<usize>>,
    back: Vec<u32>,
    forward: Vec<u32>,
    family_size: HashMap<String, usize>,
    rank: HashMap<String, usize>,
}

fn context(numbers: &[Number]) -> Context {
    let mut by: HashMap<(&str, u32), Vec<usize>> = HashMap::new();
    for (i, number) in numbers.iter().enumerate() {
        by.entry((number.family.as_str(), number.value)).or_default().push(i);
    }
    let n = numbers.len();
    let (mut pred, mut succ) = (vec![None; n], vec![None; n]);
    for (i, number) in numbers.iter().enumerate() {
        if number.value > 1 {
            pred[i] = by.get(&(number.family.as_str(), number.value - 1)).and_then(|found| found.iter().rev().copied().find(|&p| numbers[p].line < number.line));
        }
        succ[i] = by.get(&(number.family.as_str(), number.value + 1)).and_then(|found| found.iter().copied().find(|&s| numbers[s].line > number.line));
    }
    let mut back = vec![1u32; n];
    for i in 0..n {
        if let Some(p) = pred[i] {
            back[i] = back[p] + 1;
        }
    }
    let mut forward = vec![1u32; n];
    for i in (0..n).rev() {
        if let Some(s) = succ[i] {
            forward[i] = forward[s] + 1;
        }
    }
    let mut family_size: HashMap<String, usize> = HashMap::new();
    for number in numbers {
        *family_size.entry(number.family.clone()).or_default() += 1;
    }
    let mut sizes: Vec<(&String, &usize)> = family_size.iter().collect();
    sizes.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let rank = sizes.iter().enumerate().map(|(r, (f, _))| ((*f).clone(), r)).collect();
    Context { pred, succ, back, forward, family_size, rank }
}

/// A number's features: its reading, what the document's numbers say of it, where its line stands, how
/// the local scores read its line, and its line's place and marker features.
fn number_features(i: usize, numbers: &[Number], context: &Context, table: &LineTable, views: &[LineView], locals: &[Local]) -> [f32; NUMBER_WIDTH] {
    let number = &numbers[i];
    let k = number.line;
    let ln = |x: f32| (1.0 + x.max(0.0)).ln();
    let flag = |b: bool| f32::from(u8::from(b));
    let gap = |other: Option<usize>| other.map_or(-1.0, |o| ln((numbers[o].line as f32 - k as f32).abs()));
    let mut f = [0f32; NUMBER_WIDTH];
    f[0] = ln(number.value as f32);
    f[1] = flag(number.value == 1);
    f[2] = count_class(&number.family);
    f[3] = flag(number.family.contains("[]"));
    f[4] = flag(number.family.contains("()"));
    f[5] = flag(number.family.ends_with(')') || number.family.contains("):"));
    f[6] = flag(number.family.contains('.'));
    f[7] = flag(number.family.matches(':').count() > 1);
    f[8] = number.reading as f32;
    f[9] = views[k].readings.len() as f32;
    f[10] = flag(context.pred[i].is_some());
    f[11] = gap(context.pred[i]);
    f[12] = flag(context.succ[i].is_some());
    f[13] = gap(context.succ[i]);
    f[14] = ln(context.back[i] as f32);
    f[15] = ln(context.forward[i] as f32);
    let size = context.family_size.get(&number.family).copied().unwrap_or(1);
    f[16] = ln(size as f32);
    f[17] = size as f32 / numbers.len().max(1) as f32;
    f[18] = context.rank.get(&number.family).copied().unwrap_or(9).min(5) as f32;
    f[19] = k as f32 / views.len().max(1) as f32;
    f[20] = views[k].page_place.min(60) as f32;
    let p = &locals[k].probabilities;
    for (at, class) in [3usize, 33, 5, 9, 7, 11].into_iter().enumerate() {
        f[21 + at] = p[class] as f32;
    }
    f[27] = (p[0] + p[1]) as f32;
    let row = table.row(k);
    f[28..48].copy_from_slice(&row[..20]);
    f[48..68].copy_from_slice(&row[72..92]);
    f
}

/// A link's features: both numbers' own, and what stands between them.
fn link_features(p: usize, s: usize, numbers: &[Number], context: &Context, own: &[[f32; NUMBER_WIDTH]], table: &LineTable, views: &[LineView]) -> [f32; LINK_WIDTH] {
    let (a, b) = (&numbers[p], &numbers[s]);
    let mut f = [0f32; LINK_WIDTH];
    f[..20].copy_from_slice(&own[p][..20]);
    f[20..40].copy_from_slice(&own[s][..20]);
    f[40] = (1.0 + (b.line - a.line) as f32).ln();
    f[41] = views[b.line].page as f32 - views[a.line].page as f32;
    let between = numbers.iter().filter(|x| x.line > a.line && x.line < b.line && x.family == a.family);
    f[42] = (1.0 + between.clone().count() as f32).ln();
    f[43] = (1.0 + between.filter(|x| x.value == b.value).count() as f32).ln();
    f[44] = feature(table, b.line, "indent") - feature(table, a.line, "indent");
    f[45] = feature(table, b.line, "size") - feature(table, a.line, "size");
    f[46] = f32::from(u8::from(context.succ[p] == Some(s)));
    f[47] = f32::from(u8::from(context.pred[s] == Some(p)));
    f
}

/// A mark's candidate labels: its number's labels after it on its page or the two after, nearest three.
fn pair_candidates(views: &[LineView]) -> Vec<(usize, usize, usize)> {
    let labels: Vec<usize> = (0..views.len()).filter(|&k| views[k].label.is_some_and(|v| v > 0)).collect();
    let mut out = Vec::new();
    for (k, view) in views.iter().enumerate() {
        for (m, &(value, ..)) in view.references.iter().enumerate() {
            out.extend(labels.iter().copied().filter(|&l| l > k && views[l].label == Some(value) && views[l].page <= view.page + 2).take(3).map(|l| (k, m, l)));
        }
    }
    out
}

/// A pair's features: the mark's line and how its marks are set, the label's line and how its label is
/// set, and what stands between them.
fn pair_features(k: usize, m: usize, l: usize, table: &LineTable, views: &[LineView], locals: &[Local]) -> [f32; PAIR_WIDTH] {
    let value = views[k].references[m].0;
    let mut f = [0f32; PAIR_WIDTH];
    f[0] = (1.0 + value as f32).ln();
    f[1] = m as f32;
    for (at, name) in ["reference_superscript", "reference_detached", "reference_raised", "reference_glued"].into_iter().enumerate() {
        f[2 + at] = feature(table, k, name);
    }
    for (at, name) in ["label_raised", "label_size", "size", "page_position", "below_separator", "length"].into_iter().enumerate() {
        f[6 + at] = feature(table, l, name);
    }
    f[12] = locals[l].probabilities[usize::from(NOTE) * 2 + 1] as f32;
    f[13] = locals[k].probabilities[usize::from(NOTE) * 2 + 1] as f32;
    f[14] = views[l].page as f32 - views[k].page as f32;
    f[15] = (1.0 + (l - k) as f32).ln();
    f[16] = ((k + 1)..l).filter(|&j| views[j].label == Some(value)).count() as f32;
    f[17] = ((k + 1)..l).filter(|&j| views[j].references.iter().any(|r| r.0 == value)).count() as f32;
    f[18] = f32::from(u8::from(f[16] == 0.0));
    f[19] = (1.0 + views.iter().filter(|v| v.label.is_some()).count() as f32).ln();
    f[20] = views[l].page_place.min(60) as f32;
    f[21] = feature(table, l, "first_on_page");
    f
}

/// A heading's features given the open heading's level: the level, its line's place and marker features,
/// its template's measures over the whole document, and what the document's outline names it.
fn outline_features(k: usize, open: usize, entry: Option<u8>, table: &LineTable, views: &[LineView]) -> [f32; OUTLINE_WIDTH] {
    let mut f = [0f32; OUTLINE_WIDTH];
    f[0] = open as f32;
    let row = table.row(k);
    f[1..21].copy_from_slice(&row[..20]);
    f[21..41].copy_from_slice(&row[72..92]);
    let t = &views[k].template;
    f[41..50].copy_from_slice(&[t.lines, t.pages, t.heading, t.monotone, t.anchored, t.anchor_level, t.level, t.edge, t.beside]);
    f[50] = f32::from(views[k].anchor);
    f[51] = f32::from(u8::from(views[k].listed));
    // The printed contents entry it answers: whether one, the entry's tier, the step that tier makes.
    f[52] = f32::from(u8::from(entry.is_some()));
    f[53] = entry.map_or(0.0, f32::from);
    f[54] = entry.map_or(-9.0, |tier| f32::from(tier) - open.max(1) as f32);
    f
}

/// Each line's printed contents entry, where its text answers one: the document's rows read as a contents
/// list's (a title and the locator it prints), each entry's tier its indent's rank among the entries'
/// indents; a line answers the first entry on an earlier page whose title is its text, or which its text
/// opens or closes holding half of it or more (a heading wrapped, a numbering label only one prints).
fn contents_entries(views: &[LineView]) -> Vec<Option<u8>> {
    let mut lefts: Vec<f32> = Vec::new();
    for view in views.iter().filter(|v| v.contents_title.is_some()) {
        if !lefts.iter().any(|&l| (l - view.left).abs() < 0.012) {
            lefts.push(view.left);
        }
    }
    lefts.sort_by(f32::total_cmp);
    let tier = |left: f32| lefts.iter().position(|&l| (l - left).abs() < 0.012).map_or(1, |at| (at + 1).min(9)) as u8;
    let entries: Vec<(&str, u8, u32)> = views.iter().filter_map(|v| v.contents_title.as_deref().map(|title| (title, tier(v.left), v.page))).collect();
    let half = |of: &str| of.chars().count().div_ceil(2);
    views.iter().map(|view| {
        let key = view.title_key.as_str();
        let length = key.chars().count();
        if view.contents_title.is_some() || length < 3 {
            return None;
        }
        entries.iter().find(|(entry, _, page)| *page < view.page && (*entry == key
            || (length >= 8 && length >= half(entry) && (entry.starts_with(key) || entry.ends_with(key)))
            || (entry.chars().count() >= 8 && entry.chars().count() >= half(key) && key.ends_with(*entry))))
            .map(|&(_, tier, _)| tier)
    }).collect()
}

/// A body opening's features given the open depth: the depth, its line's place and marker features, what
/// the whole document's numbers say of its first number (`number_features`), how the local scores read it.
fn depth_features(k: usize, open: usize, number: Option<&[f32; NUMBER_WIDTH]>, table: &LineTable, locals: &[Local]) -> [f32; DEPTH_WIDTH] {
    let mut f = [0f32; DEPTH_WIDTH];
    f[0] = open as f32;
    let row = table.row(k);
    f[1..21].copy_from_slice(&row[..20]);
    f[21..41].copy_from_slice(&row[72..92]);
    if let Some(x) = number {
        f[41] = 1.0;
        f[42] = x[1];
        f[43] = x[2];
        f[44] = x[10];
        f[45] = x[14];
        f[46] = x[15];
        f[47] = x[16];
        f[48] = x[18];
    } else {
        f[43] = 9.0;
        f[48] = 9.0;
    }
    let p = &locals[k].probabilities;
    for (at, class) in [3usize, 33, 5, 9].into_iter().enumerate() {
        f[49 + at] = p[class] as f32;
    }
    f
}





/// Whether a line may open a constituent document: the constituents reader names it, a title's or
/// heading's line near its page's top, or the document's main numbering starting over there.
fn may_start(k: usize, views: &[LineView], locals: &[Local], numbers: &[Number], main: Option<&String>) -> (bool, bool, f32) {
    let p = &locals[k].probabilities;
    let titled = p[usize::from(TITLE) * 2 + 1] + p[usize::from(HEADING) * 2 + 1] >= 0.5 && views[k].page_place < 5;
    let restart = numbers.iter().any(|x| x.line >= k && x.line <= k + 8 && x.value == 1 && Some(&x.family) == main);
    let before = numbers.iter().filter(|x| x.line < k && Some(&x.family) == main).count() as f32;
    (views[k].start_kind != 0 || titled || (restart && before >= 2.0), restart, before)
}

/// A line's features as a start: what names it one, how the local scores read it, where it stands.
fn start_features(k: usize, restart: bool, before: f32, table: &LineTable, views: &[LineView], locals: &[Local]) -> [f32; START_WIDTH] {
    let p = &locals[k].probabilities;
    let mut f = [0f32; START_WIDTH];
    f[0] = f32::from(views[k].start_kind);
    f[1] = views[k].page_place.min(60) as f32;
    f[2] = p[usize::from(TITLE) * 2 + 1] as f32;
    f[3] = p[usize::from(HEADING) * 2 + 1] as f32;
    f[4] = p[usize::from(TEXT) * 2 + 1] as f32;
    f[5] = f32::from(u8::from(restart));
    f[6] = (1.0 + before).ln();
    f[7] = feature(table, k, "first_on_page");
    f[8..28].copy_from_slice(&table.row(k)[..20]);
    f[28] = f32::from(views[k].anchor);
    f[29] = f32::from(u8::from(views[k].listed));
    f[30] = views[k].template.heading;
    f[31] = k as f32 / views.len().max(1) as f32;
    f
}

    let n = views.len();
    // Every line-opening number, and what the whole document's numbers say of each.
    let numbers: Vec<Number> = (0..n).flat_map(|k| views[k].readings.iter().enumerate().take(3)
        .map(move |(j, r)| Number { line: k, reading: j, family: r.family.clone(), value: r.value })).collect();
    let numbered_lines: HashSet<usize> = numbers.iter().map(|x| x.line).collect();
    let context = context(&numbers);
    let own: Vec<[f32; NUMBER_WIDTH]> = (0..numbers.len()).map(|i| number_features(i, &numbers, &context, table, views, locals)).collect();
    let mut links: Vec<(usize, usize)> = Vec::new();
    {
        let mut by: HashMap<(&str, u32), Vec<usize>> = HashMap::new();
        for (i, number) in numbers.iter().enumerate() {
            by.entry((number.family.as_str(), number.value)).or_default().push(i);
        }
        for (s, number) in numbers.iter().enumerate() {
            if number.value > 1 {
                for &p in by.get(&(number.family.as_str(), number.value - 1)).into_iter().flatten() {
                    if numbers[p].line < number.line {
                        links.push((p, s));
                    }
                }
            }
        }
    }
    let link_rows: Vec<[f32; LINK_WIDTH]> = links.iter().map(|&(p, s)| link_features(p, s, &numbers, &context, &own, table, views)).collect();
    let pairs = pair_candidates(views);
    let pair_rows: Vec<[f32; PAIR_WIDTH]> = pairs.iter().map(|&(k, m, l)| pair_features(k, m, l, table, views, locals)).collect();
    let main = context.rank.iter().find(|(_, r)| **r == 0).map(|(f, _)| f.clone());
    let start_rows: Vec<Option<([f32; START_WIDTH], bool)>> = (0..n).map(|k| {
        let (may, restart, before) = may_start(k, views, locals, &numbers, main.as_ref());
        (k > 0 && may).then(|| (start_features(k, restart, before, table, views, locals), restart))
    }).collect();
    // Each line's choices.
    };
    let choices: Vec<Vec<(u16, bool, f32)>> = (0..n).map(|k| {
        let local = &locals[k];
        let mut classes: Vec<usize> = local.ranked.iter().copied().filter(|&c| local.probabilities[c] >= KEEP).take(MOST).collect();
        let mut need = vec![usize::from(TEXT) * 2, usize::from(TEXT) * 2 + 1];
        if numbered_lines.contains(&k) {
            need.extend([2 * 2 + 1, 16 * 2 + 1, usize::from(QUOTE) * 2 + 1]);
        }
        if views[k].label.is_some() {
            need.push(usize::from(NOTE) * 2 + 1);
        }
        }
        for c in need {
            if !classes.contains(&c) {
                classes.push(c);
            }
        }
        let mut out = Vec::new();
        for c in classes {
            let score = local.probabilities[c].max(1e-9).ln() as f32;
            out.push((c as u16, false, score));
            if c % 2 == 1 && numbered((c / 2) as u8) && numbered_lines.contains(&k) {
                out.push((c as u16, true, score));
            }
        }
        out
    }).collect();
    // The heads' scores, and the problem.
    let mut families: HashMap<&str, u32> = HashMap::new();
    for number in &numbers {
        let next = families.len() as u32;
        families.entry(number.family.as_str()).or_insert(next);
    }
    let unary: Vec<[f32; ROLES]> = own.iter().map(|row| {
        let mut u = [0f32; ROLES];
        if let Some(h) = heads {
            let p = h.number.probabilities(row);
            for role in 0..ROLES {
                u[role] = (p[role].max(1e-9).ln() - p[0].max(1e-9).ln()) as f32;
            }
        }
        u
    }).collect();
    let even = (1.0 / (LEVEL_CLASSES - 1) as f64).ln();
    let entries = contents_entries(views);
    let levels: Vec<Vec<[f32; LEVEL_CLASSES]>> = (0..n).map(|k| {
        if !choices[k].iter().any(|&(c, _, _)| c == u16::from(HEADING) * 2 + 1) {
            return Vec::new();
        }
        (0..LEVEL_CLASSES).map(|open| {
            let mut out = [0f32; LEVEL_CLASSES];
            let scores: Option<Vec<f64>> = match (heads, &locals[k].levels) {
                (Some(h), _) => Some(h.outline.probabilities(&outline_features(k, open, entries[k], table, views))),
                (None, Some(levels)) => Some(levels.iter().map(|&p| f64::from(p)).collect()),
                (None, None) => None,
            };
            for level in 1..LEVEL_CLASSES {
                out[level] = match (&scores, entries[k]) {
                    (Some(p), _) => (p[level].max(1e-9).ln() - even) as f32,
                    (None, Some(tier)) => if usize::from(tier) == level { 2.0 } else { -2.0 },
                    (None, None) => -1.5 * level.saturating_sub(open.max(1) + 1) as f32,
                };
            }
            out
        }).collect()
    }).collect();
    // Each line's depths given the open depth where it may open a body unit.
    let first_number: HashMap<usize, usize> = numbers.iter().enumerate().rev().map(|(i, x)| (x.line, i)).collect();
    let depths: Vec<Vec<[f32; LEVEL_CLASSES]>> = (0..n).map(|k| {
        if !choices[k].iter().any(|&(c, _, _)| c % 2 == 1 && RANKED_BODY.contains(&((c / 2) as u8))) {
            return Vec::new();
        }
        let number = first_number.get(&k).map(|&i| &own[i]);
        (0..LEVEL_CLASSES).map(|open| {
            let mut out = [0f32; LEVEL_CLASSES];
            let scores = heads.map(|h| h.depth.probabilities(&depth_features(k, open, number, table, locals)));
            for depth in 1..LEVEL_CLASSES {
                out[depth] = match &scores {
                    Some(p) => (p[depth].max(1e-9).ln() - even) as f32,
                    None => -1.5 * depth.saturating_sub(open.max(1) + 1) as f32 - 0.5 * open.saturating_sub(depth) as f32,
                };
            }
            out
        }).collect()
    }).collect();
    let mut problem = Problem {
        choices,
        numbers: numbers.iter().map(|x| (x.line as u32, x.reading as u8, families[x.family.as_str()], x.value)).collect(),
        unary,
        links: links.iter().zip(&link_rows).map(|(&(p, s), row)| (p as u32, s as u32, heads.map_or(LINK, |h| h.link.scores(row)[0] as f32))).collect(),
        labels: (0..n).filter_map(|k| views[k].label.filter(|&v| v > 0).map(|v| (k as u32, v, views[k].page))).collect(),
        marks: views.iter().enumerate().flat_map(|(k, v)| v.references.iter().enumerate().map(move |(m, r)| (k as u32, m as u16, r.0, v.page))).collect(),
        pairs: pairs.iter().zip(&pair_rows).map(|(&(k, m, l), row)| (k as u32, m as u16, l as u32, heads.map_or(PAIR, |h| h.pair.scores(row)[0] as f32))).collect(),
        levels,
        depths,
        columns: views.iter().map(|v| v.translation).collect(),
        starts: start_rows.iter().map(|found| found.as_ref().map(|(row, restart)| match heads {
            Some(h) => h.start.scores(row)[0] as f32,
            None => if row[0] > 0.0 { 2.5 } else { 0.0 } + if row[2] + row[3] >= 0.5 { 0.5 } else { 0.0 } + if *restart { 2.0 } else { 0.0 },
        })).collect(),
    };
        for &(k, _, level) in &outline {
        }
        for &(k, _, depth) in &body {
        }
        let first_reading: HashMap<usize, usize> = numbers.iter().rev().map(|x| (x.line, x.reading)).collect();
            Some(c) => {
                (c as u16, marked)
            }
            None => (problem.choices[k][0].0, problem.choices[k][0].1),
        }).collect();
        let line_choice: Vec<Option<(u8, u8)>> = (0..n).map(|k| path[k].1.then(|| (first_reading.get(&k).copied().unwrap_or(0) as u8, role_of((path[k].0 / 2) as u8) as u8))).collect();
        let solution = Solution {
            line_choice,
            links: link_gold.iter().enumerate().filter(|(_, &g)| g == 1).map(|(j, _)| j).collect(),
            pairs: pair_gold.iter().enumerate().filter(|(_, &g)| g == 1).map(|(j, _)| j).collect(),
            notes: (0..n).map(|k| path[k].0 == u16::from(NOTE) * 2 + 1).collect(),
            chain_of: Vec::new(),
            path,
        };
            || (g[1] == 1 && g[0] >= 0 && RANKED_BODY.contains(&(g[0] as u8)) && g[7] < 0));
            roles: solution.line_choice.iter().map(|c| c.map_or(0, |(_, r)| r)).collect(),
            levels: solution.levels.iter().map(|l| l.map_or(0, |l| l as u8)).collect(),
            depths: solution.depths.iter().map(|d| d.unwrap_or(0)).collect(),
            starts: solution.starts.clone(),
            notes: solution.notes.clone(),
        });
        let rows = serde_json::json!({
            "sha256": sha256, "numbers": own.iter().map(|r| r.to_vec()).collect::<Vec<_>>(), "number_gold": roles,
            "links": link_rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(), "link_gold": link_gold,
            "pairs": pair_rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(), "pair_gold": pair_gold,
            "outline": outline.iter().map(|&(k, open, _)| outline_features(k, open, entries[k], table, views).to_vec()).collect::<Vec<_>>(),
            "outline_gold": outline.iter().map(|&(_, _, level)| level).collect::<Vec<_>>(),
            "starts": start_rows.iter().flatten().map(|(row, _)| row.to_vec()).collect::<Vec<_>>(),
            "depths": body.iter().map(|&(k, open, _)| depth_features(k, open, first_number.get(&k).map(|&i| &own[i]), table, locals).to_vec()).collect::<Vec<_>>(),
            "depth_gold": body.iter().map(|&(_, _, depth)| depth).collect::<Vec<_>>(),
        });
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(folder)?;
            std::fs::write(folder.join(format!("{sha256}.whole.json")), rows.to_string())?;
            std::fs::write(folder.join(format!("{sha256}.problem.json")), serde_json::to_vec(&problem)?)
        };
        if let Err(error) = write() {
        }
    }
    let solution = solve(&problem, weights, false, 0.0);
    moves_of(&problem, &solution, views)
}

/// The reading's moves: the roles' regions; the markers the numbers count; the notes' numbers; the
/// outline's levels and depths; the starts; resumptions as the state replays them.
fn moves_of(problem: &Problem, solution: &Solution, views: &[LineView]) -> Vec<Move> {
    let n = views.len();
    // Each note label's marks, as the notes part paired them: the mark's line's place and first character.
    let mut answers: HashMap<usize, Vec<(u32, u32)>> = HashMap::new();
    for &j in &solution.pairs {
        let (line, index, label, _) = problem.pairs[j];
        if let Some(&(_, start, _)) = views[line as usize].references.get(usize::from(index)) {
            answers.entry(label as usize).or_default().push((line, start));
        }
    }
    let mut state = State::default();
    let mut moves = Vec::with_capacity(n);
    let mut depth_before = 1u8;
    for k in 0..n {
        let line = &views[k];
        let (class, marked) = solution.path[k];
        let (region, opens) = ((class / 2) as u8, class % 2 == 1);
        let mut chosen = Move { region, opens, reading: None, note: None, level: 0, depth: 0, resume: false, starts: solution.starts[k] && opens, answers: [None; 4] };
        if solution.starts[k] {
            depth_before = 1;
        }
        if opens && numbered(region) && marked {
            chosen.reading = solution.line_choice[k].map(|(j, _)| j);
        }
        if opens && region == NOTE {
            chosen.note = line.label.filter(|_| solution.notes[k]);
            if chosen.note.is_some() {
                for (slot, &mark) in chosen.answers.iter_mut().zip(answers.get(&k).into_iter().flatten()) {
                    *slot = Some(mark);
                }
            }
        }
        if opens && region == HEADING {
            chosen.level = solution.levels[k].unwrap_or(1).max(1);
        }
        if opens && RANKED_BODY.contains(&region) {
            chosen.depth = solution.depths[k].unwrap_or(depth_before).max(1);
            depth_before = chosen.depth;
        }
        let key = (state.ctx(line, false), stream_of(region));
        if !opens && region != 0 && state.open_regions.get(&key) != Some(&region) && state.interrupted.get(&key) == Some(&region) {
            chosen.resume = true;
        }
        state.apply(line, &chosen);
        moves.push(chosen);
    }
    moves
}
