//! Post-resolution table reconstruction and degenerate-table fallback to prose.

use crate::model::fences::Fences;
use crate::model::regions::REGIONS;
use crate::model::ORIGIN;
use crate::text::text_index::PdfTextIndex;
use crate::write::{insert_body_node_in_order, Unit};
use crate::model::machine::machine::Move;
use legal_structure_model::{
    ContinuationKind, Derivation, NodeKind, PrimaryRole, ScalarRange, ScalarText,
    SourceContinuation, StructureNode,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Emits reader-mode tables (multi-page grids, rows, cells, and table continuations), or falls
/// back degenerate single-column/single-row tables to ordered `Prose` nodes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_reader_tables(
    index: &PdfTextIndex,
    fences: &Fences,
    order: &[usize],
    ids: &[String],
    texts: &[String],
    moves: &[Move],
    units: &[Unit],
    unit_ids: &[String],
    oracle: bool,
    nodes: &mut Vec<StructureNode>,
    continuations: &mut Vec<SourceContinuation>,
) {
    let line_range = |k: usize| index.line(&ids[k]).map(|l| l.range);
    let node_id = |u: usize| unit_ids[u].clone();
    // A reader's tables, from its moves: its table units consecutive as they are written, with only furniture, page
    // and line labels and notes between, are one table, one grid a page, linked page to page; each unit a row, its
    // cells by column those its lines' moves name, else the table reader's on its lines (a line of one cell under a
    // row of several goes on in the row's last column), else its lines' one.
    let mut reader_cells: HashMap<&str, Vec<(usize, Option<(usize, usize)>)>> = HashMap::new();
    for cell in fences
        .tables
        .iter()
        .flat_map(|found| &found.rows)
        .flat_map(|row| &row.cells)
    {
        for part in &cell.parts {
            reader_cells
                .entry(part.line_id.as_str())
                .or_default()
                .push((cell.column, part.chars));
        }
    }
    let mut position = vec![usize::MAX; ids.len()];
    order
        .iter()
        .enumerate()
        .for_each(|(at, &k)| position[k] = at);
    let mut read: Vec<usize> = (0..units.len())
        .filter(|&u| !units[u].lines.is_empty())
        .collect();
    read.sort_by_key(|&u| position[units[u].lines[0]]);
    let (mut tables, mut running): (Vec<Vec<usize>>, bool) = (Vec::new(), false);
    for u in read {
        match REGIONS[usize::from(units[u].region)] {
            "table" => {
                if !running {
                    tables.push(Vec::new());
                    running = true;
                }
                tables.last_mut().expect("a table running").push(u);
            }
            "furniture" | "page_label" | "line_label" | "note" => {}
            _ => running = false,
        }
    }
    for (t, rows) in tables.iter().enumerate() {
        // Each row's cells by column, and the first of its lines holding a cell's text: the cells its lines' moves name
        // (one named with no text is a cell still, of its row's width), else the table reader's on its lines, else its
        // lines' one.
        let cells_of =
            |u: usize| -> (BTreeMap<usize, Vec<ScalarRange>>, Option<usize>, BTreeMap<usize, usize>) {
            let unit = &units[u];
            let columns = reader_cells
                .get(ids[unit.lines[0]].as_str())
                .map_or(0, |cells| cells.iter().map(|(c, _)| c + 1).max().unwrap_or(0));
            let mut cells: BTreeMap<usize, Vec<ScalarRange>> = BTreeMap::new();
            let mut cell_words: BTreeMap<usize, usize> = BTreeMap::new();
            let mut first: Option<usize> = None;
            fn utf16_sub(s: &str, start_u16: usize, end_u16: usize) -> &str {
                let mut b_start = s.len();
                let mut b_end = s.len();
                let mut u16_pos = 0usize;
                for (b, ch) in s.char_indices() {
                    if u16_pos >= start_u16 && b_start == s.len() {
                        b_start = b;
                    }
                    if u16_pos >= end_u16 {
                        b_end = b;
                        break;
                    }
                    u16_pos += ch.len_utf16();
                }
                if b_start <= b_end {
                    &s[b_start..b_end]
                } else {
                    ""
                }
            }
            for &k in &unit.lines {
                let id = ids[k].as_str();
                let line_txt = texts[k].as_str();
                let mut put = |column: usize, range: Option<ScalarRange>, words: usize| {
                    let held = cells.entry(column).or_default();
                    if let Some(range) = range.filter(|range| range.start < range.end) {
                        held.push(range);
                        *cell_words.entry(column).or_insert(0) += words;
                        first.get_or_insert(k);
                    }
                };
                match (&moves[k].cells, reader_cells.get(id)) {
                    (Some(named), _) => {
                        for &(column, start, end) in named {
                            let w = utf16_sub(line_txt, start as usize, end as usize)
                                .split_whitespace()
                                .count();
                            put(
                                column as usize,
                                index.global_range(id, start as usize, end as usize),
                                w,
                            );
                        }
                    }
                    (None, Some(found)) => {
                        let wrapped = columns >= 2
                            && found.iter().map(|(c, _)| *c).collect::<HashSet<_>>().len() == 1;
                        for &(column, chars) in found {
                            let (range, w) = match chars {
                                Some((start, end)) => (
                                    index.global_range(id, start, end),
                                    utf16_sub(line_txt, start, end).split_whitespace().count(),
                                ),
                                None => (line_range(k), line_txt.split_whitespace().count()),
                            };
                            put(if wrapped { columns - 1 } else { column }, range, w);
                        }
                    }
                    (None, None) => put(
                        columns.saturating_sub(1),
                        line_range(k),
                        line_txt.split_whitespace().count(),
                    ),
                }
            }
            (cells, first, cell_words)
        };
        let read: Vec<(
            usize,
            BTreeMap<usize, Vec<ScalarRange>>,
            Option<usize>,
            BTreeMap<usize, usize>,
        )> = rows
            .iter()
            .map(|&u| {
                let (cells, first, cell_words) = cells_of(u);
                (u, cells, first, cell_words)
            })
            .collect();
        // The table's width: its widest row's, among the rows holding a cell's text (every grid of it is that wide).
        let width = read
            .iter()
            .filter(|(_, _, first, _)| first.is_some())
            .filter_map(|(_, cells, _, _)| cells.keys().next_back().map(|column| column + 1))
            .max()
            .unwrap_or(0);
        // Each page's rows: a row is on the page its first cell's text stands on; a row of no cell's text is in no
        // grid, a row still.
        let mut by_page: Vec<(usize, Vec<usize>)> = Vec::new();
        for (at, (u, _, first, _)) in read.iter().enumerate() {
            let page = first.and_then(|k| index.line(&ids[k]).map(|line| line.page_index));
            let Some(page) = page else {
                let unit = &units[*u];
                let row_ranges: Vec<ScalarRange> =
                    unit.lines.iter().filter_map(|&k| line_range(k)).collect();
                if let Some(hull) = row_ranges
                    .iter()
                    .map(|range| range.start)
                    .min()
                    .zip(row_ranges.iter().map(|range| range.end).max())
                {
                    let mut row = StructureNode::new(
                        node_id(*u),
                        NodeKind::Row,
                        ScalarRange {
                            start: hull.0,
                            end: hull.1,
                        },
                        ORIGIN,
                        Derivation::Heuristic,
                        None,
                    );
                    row.role = Some(PrimaryRole::Text);
                    row.ranges = row_ranges;
                    row.line_ids = unit.lines.iter().map(|&k| ids[k].clone()).collect();
                    if moves[unit.opener].depth > 0 {
                        row.markup_attributes
                            .insert("depth".to_owned(), moves[unit.opener].depth.to_string());
                    }
                    nodes.push(row);
                }
                continue;
            };
            match by_page.iter_mut().find(|(held, _)| *held == page) {
                Some((_, rows)) => rows.push(at),
                None => by_page.push((page, vec![at])),
            }
        }
        // Where each page's grid opens: its first cell's first text, which the next page's goes on from.
        let mut chain: Vec<usize> = Vec::new();
        for (g, (_, rows)) in by_page.iter().enumerate() {
            let table_id = format!("table-{:04}-{:03}", t + 1, g + 1);
            let mut table_ranges: Vec<ScalarRange> = Vec::new();
            let mut grid: Vec<StructureNode> = Vec::new();
            let mut real_cell_words: Vec<usize> = Vec::new();
            let mut opens: Option<usize> = None;
            let mut widest = 0;
            for (r, &at) in rows.iter().enumerate() {
                let (u, cells, _, cell_words) = &read[at];
                let unit = &units[*u];
                let row_ranges: Vec<ScalarRange> =
                    unit.lines.iter().filter_map(|&k| line_range(k)).collect();
                let Some(hull) = row_ranges
                    .iter()
                    .map(|range| range.start)
                    .min()
                    .zip(row_ranges.iter().map(|range| range.end).max())
                else {
                    continue;
                };
                let row_id = node_id(*u);
                let mut row = StructureNode::new(
                    row_id.clone(),
                    NodeKind::Row,
                    ScalarRange {
                        start: hull.0,
                        end: hull.1,
                    },
                    ORIGIN,
                    Derivation::Heuristic,
                    Some(table_id.clone()),
                );
                row.role = Some(PrimaryRole::Text);
                row.ranges = row_ranges.clone();
                row.row = Some(r + 1);
                row.line_ids = unit.lines.iter().map(|&k| ids[k].clone()).collect();
                row.page_indexes = index.page_indexes_for_line_ids(&row.line_ids);
                if moves[unit.opener].depth > 0 {
                    row.markup_attributes
                        .insert("depth".to_owned(), moves[unit.opener].depth.to_string());
                }
                // Its cells of text; and, on the grid's last row, a cell of none in the table's last column where no
                // row of the grid reaches it, so the grid is as wide as its table.
                let last = r + 1 == rows.len();
                for column in 0..width {
                    let mut ranges = cells.get(&column).cloned().unwrap_or_default();
                    ranges.sort_by_key(|range| range.start);
                    let blank = ScalarRange {
                        start: hull.1,
                        end: hull.1,
                    };
                    let (range, pads) = match (ranges.first(), ranges.iter().map(|range| range.end).max()) {
                        (Some(first), Some(end)) => (
                            ScalarRange {
                                start: first.start,
                                end,
                            },
                            false,
                        ),
                        _ if last && column + 1 == width && widest < width => (blank, true),
                        _ => continue,
                    };
                    let mut cell = StructureNode::new(
                        format!("{row_id}/col:{}", column + 1),
                        NodeKind::Cell,
                        range,
                        ORIGIN,
                        Derivation::Heuristic,
                        Some(row_id.clone()),
                    );
                    cell.ranges = ranges;
                    cell.row = Some(r + 1);
                    cell.column = Some(column + 1);
                    cell.page_indexes.clone_from(&row.page_indexes);
                    if !pads {
                        opens.get_or_insert(range.start);
                        real_cell_words.push(cell_words.get(&column).copied().unwrap_or(0));
                    }
                    widest = widest.max(column + 1);
                    grid.push(cell);
                }
                table_ranges.extend(row_ranges);
                grid.push(row);
            }
            let (Some(start), Some(end)) = (
                table_ranges.iter().map(|range| range.start).min(),
                table_ranges.iter().map(|range| range.end).max(),
            ) else {
                continue;
            };
            let cell_count = real_cell_words.len();
            let has_inverted_rows = table_ranges
                .windows(2)
                .any(|w| w[1].start + 50 < w[0].start);
            let short_word_cells = real_cell_words.iter().filter(|&&w| w <= 2).count();
            let is_degenerate_table = if oracle {
                false
            } else if cell_count == 1
                || (by_page.len() <= 1 && (width <= 1 || rows.len() <= 1))
            {
                true
            } else if rows.len() <= 1 && cell_count >= 3 {
                let total_words: usize = real_cell_words.iter().sum();
                real_cell_words.sort_unstable();
                let median_cell_words = real_cell_words[cell_count / 2];
                (median_cell_words <= 2 && total_words <= 35)
                    || (short_word_cells * 2 >= cell_count && total_words <= 35)
            } else if by_page.len() <= 1 {
                has_inverted_rows && rows.len() <= 4 && short_word_cells * 2 >= cell_count.max(1)
            } else {
                false
            };
            let line_ids: Vec<String> = rows
                .iter()
                .flat_map(|&at| units[read[at].0].lines.iter().map(|&k| ids[k].clone()))
                .collect();
            let page_indexes = index.page_indexes_for_line_ids(&line_ids);
            if is_degenerate_table {
                let raw_text_st = ScalarText::new(index.text());
                for &at in rows {
                    let u = read[at].0;
                    let unit = &units[u];
                    let mut line_pairs: Vec<(usize, ScalarRange)> = unit
                        .lines
                        .iter()
                        .filter_map(|&k| line_range(k).map(|r| (k, r)))
                        .collect();
                    line_pairs.sort_by_key(|&(_, r)| r.start);
                    let mut groups: Vec<Vec<(usize, ScalarRange)>> = Vec::new();
                    for (k, r) in line_pairs {
                        let new_group = groups.last().is_some_and(|grp| {
                            let &(pk, prev_r) = grp.last().expect("non-empty group");
                            if r.start <= prev_r.end + 4 {
                                return false;
                            }
                            let gap_non_ws = raw_text_st
                                .slice_utf16(prev_r.end..r.start)
                                .is_some_and(|g| g.chars().any(|c| !c.is_whitespace()));
                            let prev_terminal = texts[pk].trim_end().ends_with(['.', '!', '?']);
                            gap_non_ws || prev_terminal
                        });
                        if groups.is_empty() || new_group {
                            groups.push(vec![(k, r)]);
                        } else if let Some(grp) = groups.last_mut() {
                            grp.push((k, r));
                        }
                    }
                    for (group_idx, grp) in groups.into_iter().enumerate() {
                        let Some(g_start) = grp.iter().map(|(_, r)| r.start).min() else {
                            continue;
                        };
                        let Some(g_end) = grp.iter().map(|(_, r)| r.end).max() else {
                            continue;
                        };
                        let overlaps_note = nodes.iter().any(|n| {
                            matches!(n.kind, NodeKind::Footnote | NodeKind::Endnote)
                                && g_start < n.range.end
                                && n.range.start < g_end
                                && ((g_start >= n.range.start && g_end <= n.range.end)
                                    || (g_end.min(n.range.end) - g_start.max(n.range.start)) * 2
                                        >= (g_end - g_start).max(1))
                        });
                        if overlaps_note {
                            continue;
                        }
                        let group_line_ids: Vec<String> =
                            grp.iter().map(|&(k, _)| ids[k].clone()).collect();
                        let group_ranges: Vec<ScalarRange> =
                            grp.into_iter().map(|(_, r)| r).collect();
                        let gid = if group_idx == 0 {
                            node_id(u)
                        } else {
                            format!("{}-p{}", node_id(u), group_idx + 1)
                        };
                        let mut prose = StructureNode::new(
                            gid,
                            NodeKind::Prose,
                            ScalarRange {
                                start: g_start,
                                end: g_end,
                            },
                            ORIGIN,
                            Derivation::Heuristic,
                            None,
                        );
                        prose.page_indexes = index.page_indexes_for_line_ids(&group_line_ids);
                        prose.ranges = group_ranges;
                        prose.line_ids = group_line_ids;
                        insert_body_node_in_order(nodes, prose);
                    }
                }
                continue;
            }
            let mut table = StructureNode::new(
                table_id,
                NodeKind::Table,
                ScalarRange { start, end },
                ORIGIN,
                Derivation::Heuristic,
                None,
            );
            table.ranges = table_ranges;
            table.table_number = Some(t + 1);
            table.line_ids = line_ids;
            table.page_indexes = page_indexes;
            chain.extend(opens);
            nodes.push(table);
            nodes.extend(grid);
        }
        for pair in chain.windows(2) {
            continuations.push(SourceContinuation {
                kind: ContinuationKind::Table,
                from: pair[0],
                to: pair[1],
                separator: None,
            });
        }
    }
}
