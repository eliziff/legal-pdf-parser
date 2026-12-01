//! Note-band boundary detectors: swallowed, standalone, horizontal next-note splits, label recovery, and boilerplate filter.

use legal_structure_model::utf16_len;
use std::collections::HashSet;

pub(crate) fn detect_swallowed_next_note(
    line: &str,
    prev_ended_cleanly: bool,
    curr_num: u32,
    opened_nums: &HashSet<u32>,
) -> Option<(u32, usize, usize)> {
    let trimmed_start = line.trim_start();
    let lead_bytes = line.len() - trimmed_start.len();
    let lt = trimmed_start.trim_end();
    let d_len = lt.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=3).contains(&d_len) {
        return None;
    }
    let d_val = lt[..d_len].parse::<u32>().ok()?;
    let mut eff_num = curr_num;
    while eff_num < d_val && opened_nums.contains(&(eff_num + 1)) {
        eff_num += 1;
    }
    if d_val == 0
        || d_val >= 1900
        || d_val <= curr_num
        || d_val > eff_num + 3
        || opened_nums.contains(&d_val)
    {
        return None;
    }
    let after = &lt[d_len..];
    let utf16_start = utf16_len(&line[..lead_bytes]);
    let utf16_end = utf16_start + d_len;
    let sep_rest = if let Some(after_punct) =
        after.strip_prefix('.').or_else(|| after.strip_prefix(')'))
    {
        let trimmed_after = after_punct.trim_start();
        (trimmed_after.len() < after_punct.len()).then_some(trimmed_after)
    } else {
        let trimmed_after = after.trim_start();
        (trimmed_after.len() < after.len()).then_some(trimmed_after)
    };
    if let Some(r) = sep_rest {
        let after_marker = after.strip_prefix('.').or_else(|| after.strip_prefix(')')).unwrap_or(after);
        let wide_sep = after_marker.starts_with('\t') || after_marker.starts_with("  ");
        let starts_year_cite = r.len() >= 5
            && (r.starts_with("19") || r.starts_with("20"))
            && r[..4].bytes().all(|b| b.is_ascii_digit())
            && r[4..].starts_with(' ');
        let starts_tab_corp = after_marker.starts_with('\t')
            && r.split_whitespace()
                .next()
                .is_some_and(|tok| tok.len() >= 3 && (tok.contains('-') || tok.chars().any(char::is_alphabetic)));
        let valid_body_start = r.chars().next().is_some_and(|c| {
            c.is_uppercase() || matches!(c, '[' | '"' | '\u{201C}' | '(' | '\u{00AB}')
        }) || starts_year_cite
            || starts_tab_corp;
        if (prev_ended_cleanly || (d_val == eff_num + 1 && wide_sep)) && valid_body_start {
            return Some((d_val, utf16_start, utf16_end));
        }
        return None;
    }
    let glued = after.strip_prefix('.').unwrap_or(after);
    let mut chars = glued.chars();
    let c0 = chars.next()?;
    let c1 = chars.next()?;
    let bracket_start = c0 == '[' && !glued[1..].bytes().take(4).all(|b| b.is_ascii_digit());
    let paren_start = c0 == '('
        && (c1.is_uppercase()
            || matches!(c1, '"' | '\'' | '\u{201C}' | '\u{2018}')
            || (c1.is_ascii_digit() && glued[1..].split(')').next().is_some_and(|inner| inner.contains(' '))));
    if (bracket_start
        || paren_start
        || (c0.is_uppercase() && (c1.is_lowercase() || matches!(c1, '\'' | '\u{2019}' | '-') || c1.is_ascii_digit())))
        && (prev_ended_cleanly || d_val == eff_num + 1)
    {
        return Some((d_val, utf16_start, utf16_end));
    }
    None
}

pub(crate) fn detect_standalone_next_note_line(
    line: &str,
    curr_num: u32,
    opened_nums: &HashSet<u32>,
    next_non_empty: Option<&str>,
) -> Option<(u32, usize, usize)> {
    let trimmed_start = line.trim_start();
    let lt = trimmed_start.trim_end();
    let next_line = next_non_empty?.trim_start();
    let starts_note_body = next_line
        .chars()
        .next()
        .is_some_and(|c| c.is_uppercase() || matches!(c, '[' | '"' | '\u{201C}' | '\u{00AB}' | '\u{2018}' | '(' | '<'));
    let next_seq_opener = |min_num: u32| -> bool {
        let d_len = next_line.bytes().take_while(|b| b.is_ascii_digit()).count();
        if !(1..=3).contains(&d_len) {
            return false;
        }
        let Ok(n2) = next_line[..d_len].parse::<u32>() else {
            return false;
        };
        if n2 <= min_num || n2 > min_num + 3 || n2 >= 1900 {
            return false;
        }
        let after = next_line[d_len..].strip_prefix('.').or_else(|| next_line[d_len..].strip_prefix(')')).unwrap_or(&next_line[d_len..]);
        after.is_empty()
            || (after.chars().next().is_some_and(char::is_whitespace)
                && after.trim_start().chars().next().is_none_or(|c| {
                    c.is_uppercase() || c.is_ascii_digit() || matches!(c, '[' | '"' | '\u{201C}' | '\u{00AB}' | '\u{2018}' | '(' | '<')
                }))
    };
    for delta in 1u32..=5u32 {
        let next_num = curr_num + delta;
        if next_num < 1900
            && !opened_nums.contains(&next_num)
            && lt == next_num.to_string()
            && (starts_note_body || (delta == 1 && next_seq_opener(next_num)))
        {
            let lead_bytes = line.len() - trimmed_start.len();
            let ls = utf16_len(&line[..lead_bytes]);
            return Some((next_num, ls, ls + lt.len()));
        }
    }
    None
}

pub(crate) fn detect_horizontal_next_note(
    line: &str,
    search_from_byte: usize,
    curr_num: u32,
    opened_nums: &HashSet<u32>,
    next_non_empty: Option<&str>,
) -> Option<(u32, usize, usize, usize, usize)> {
    if search_from_byte >= line.len() {
        return None;
    }
    let slice = &line[search_from_byte..];
    for delta in [1u32, 2u32] {
        let next_num = curr_num + delta;
        if next_num >= 1900 || opened_nums.contains(&next_num) {
            continue;
        }
        let num_s = next_num.to_string();
        let num_len = num_s.len();
        let mut pats: Vec<(String, u8)> = vec![
            (format!(". {next_num}.\t"), 1),
            (format!(". {next_num}\t"), 1),
            (format!("] {next_num}.\t"), 1),
            (format!("] {next_num}\t"), 1),
            (format!(") {next_num}.\t"), 1),
            (format!(") {next_num}\t"), 1),
            (format!("\u{201D} {next_num}.\t"), 1),
            (format!("\u{201D} {next_num}\t"), 1),
            (format!("\" {next_num}.\t"), 1),
            (format!("\" {next_num}\t"), 1),
            (format!("\u{00BB} {next_num}.\t"), 1),
            (format!(". {next_num}. "), 0),
        ];
        if delta == 1 {
            pats.push((format!(".  {next_num} "), 2));
            pats.push((format!("]  {next_num} "), 2));
            pats.push((format!(")  {next_num} "), 2));
            pats.push((format!("\u{201D}  {next_num} "), 2));
            pats.push((format!(". {next_num} "), 3));
            pats.push((format!("] {next_num} "), 3));
            pats.push((format!(") {next_num} "), 3));
            pats.push((format!(").{next_num} "), 5));
            pats.push((format!("].{next_num} "), 5));
            pats.push((format!(".{next_num} "), 5));
        }
        // Kind codes: 0=dot-space, 1=tab, 2=double-space, 3=single-space-strong-cue, 5=glued-punct-num
        let mut best: Option<(usize, usize, u8)> = None;
        for (pat, kind) in &pats {
            if let Some(rel) = slice.find(pat.as_str()) {
                let abs = search_from_byte + rel;
                if best.is_none_or(|(b, ..)| abs < b) {
                    best = Some((abs, pat.len(), *kind));
                }
            }
        }
        if best.is_none() && delta == 1 {
            if let Some(nline) = next_non_empty.map(str::trim_start) {
                let next_starts_year = nline.len() >= 5
                    && (nline.starts_with("19") || nline.starts_with("20"))
                    && nline[..4].bytes().all(|b| b.is_ascii_digit())
                    && nline[4..].starts_with(' ');
                let next_starts_body = next_starts_year
                    || nline.chars().next().is_some_and(|c| {
                        c.is_uppercase() || matches!(c, '[' | '"' | '\u{201C}' | '(' | '\u{00AB}')
                    });
                if next_starts_body {
                    let t_end = line.trim_end();
                    let t_len = t_end.len();
                    for prefix in [
                        format!(".  {num_s}"),
                        format!("]  {num_s}"),
                        format!(")  {num_s}"),
                        format!("\u{201D}  {num_s}"),
                        format!(". {num_s}"),
                        format!("] {num_s}"),
                        format!(") {num_s}"),
                    ] {
                        if t_end.ends_with(prefix.as_str()) && t_len >= search_from_byte + prefix.len() {
                            let pat_byte = t_len - prefix.len();
                            best = Some((pat_byte, prefix.len(), 4));
                            break;
                        }
                    }
                }
            }
        }
        let Some((pat_byte, pat_len, kind)) = best else {
            continue;
        };
        let rest = line[pat_byte + pat_len..].trim_start();
        if kind != 4 {
            let starts_year = rest.len() >= 5
                && (rest.starts_with("19") || rest.starts_with("20"))
                && rest[..4].bytes().all(|b| b.is_ascii_digit())
                && rest[4..].starts_with(' ');
            let prev_tok_not_abbrev = || {
                let before_tok = line[..pat_byte]
                    .trim_end_matches([' ', ')', ']', '"', '\u{201D}', '\u{00BB}'])
                    .rsplit(|c: char| !c.is_alphanumeric())
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                !before_tok.is_empty()
                    && before_tok.len() >= 2
                    && !matches!(
                        before_tok.as_str(),
                        "c" | "s" | "para" | "paras" | "vol" | "no" | "nos" | "pp" | "p"
                            | "art" | "ch" | "pt" | "sec" | "ss" | "v" | "vs" | "et"
                            | "al" | "ed" | "eds" | "fig" | "tab" | "rev" | "id" | "cf"
                    )
            };
            let valid_start = match kind {
                3 => {
                    let rl = rest.to_ascii_lowercase();
                    ["supra", "see ", "ibid", "id.", "cf.", "infra", "online:", "[19", "[20", "(19", "(20"]
                        .iter()
                        .any(|p| rl.starts_with(p))
                        || rest.starts_with(['"', '\u{201C}', '\u{00AB}'])
                        || (delta == 1
                            && !opened_nums.contains(&next_num)
                            && rest.chars().next().is_some_and(|c| c.is_uppercase() || c == '(' || c == '[')
                            && prev_tok_not_abbrev())
                }
                5 => {
                    rest.chars()
                        .next()
                        .is_some_and(|c| c.is_uppercase() || matches!(c, '[' | '"' | '\u{201C}' | '(' | '\u{00AB}'))
                        && (line[pat_byte..].starts_with(')')
                            || line[pat_byte..].starts_with(']')
                            || prev_tok_not_abbrev())
                }
                2 => {
                    starts_year
                        || rest.chars().next().is_some_and(|c| {
                            c.is_uppercase() || matches!(c, '[' | '"' | '\u{201C}' | '(' | '\u{00AB}')
                        })
                }
                _ => {
                    starts_year
                        || rest.chars().next().is_some_and(|c| {
                            c.is_uppercase()
                                || (kind == 1
                                    && matches!(c, '[' | '"' | '\u{201C}' | '(' | '\u{00AB}'))
                        })
                }
            };
            if !valid_start {
                continue;
            }
        }
        let lbl_byte = pat_byte + line[pat_byte..pat_byte + pat_len].find(&num_s)?;
        let split_u16 = utf16_len(&line[..pat_byte + 1]);
        let lbl_start_u16 = utf16_len(&line[..lbl_byte]);
        let lbl_end_u16 = lbl_start_u16 + num_len;
        return Some((next_num, split_u16, lbl_start_u16, lbl_end_u16, lbl_byte + num_len));
    }
    None
}


pub(crate) fn recover_symbolic_or_bracket_label(text: &str) -> Option<String> {
    let trimmed = text.trim();
    // Reject centered section/omission dividers such as "*  *  *  *".
    let ws_tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if ws_tokens.len() >= 2
        && ws_tokens.iter().all(|tok| {
            !tok.is_empty()
                && tok.chars().all(|c| {
                    matches!(
                        c,
                        '*' | '\u{2217}' | '\u{F02A}' | '\u{2022}' | '\u{00B7}' | '-' | '\u{2013}' | '\u{2014}'
                    )
                })
        })
    {
        return None;
    }
    let first = trimmed.chars().next()?;
    if matches!(first, '*' | '\u{2217}' | '\u{F02A}') {
        let rep = trimmed
            .chars()
            .take_while(|&c| matches!(c, '*' | '\u{2217}' | '\u{F02A}'))
            .count()
            .min(8);
        return Some("*".repeat(rep));
    }
    if matches!(first, '\u{2020}' | '\u{2021}' | '\u{00A7}') {
        let rep = trimmed.chars().take_while(|&c| c == first).count().min(8);
        return Some(std::iter::repeat_n(first, rep).collect());
    }
    if first == '\u{0004}' {
        return Some("\u{0004}".to_owned());
    }
    if let Some((close, inner_skip)) = trimmed
        .strip_prefix('[')
        .map(|s| (']', s))
        .or_else(|| trimmed.strip_prefix('(').map(|s| (')', s)))
    {
        if let Some((num, rest)) = inner_skip.split_once(close) {
            if (1..=3).contains(&num.len())
                && num.bytes().all(|b| b.is_ascii_digit())
                && num.parse::<u32>().is_ok_and(|n| (1..=999).contains(&n))
                && rest.chars().next().is_some_and(char::is_whitespace)
            {
                return Some(num.to_owned());
            }
        }
    }
    None
}

/// A reader's notes, written from its moves: each unit a note's line opens with its marks chosen (`Move::answers`) a
/// Footnote over the lines its moves put in it, its label where its first line prints the number it counts on, its body
/// from past the label, its calls the marks it answers. (Tier 0's notes are the pairer's.)
pub(crate) fn is_footer_boilerplate(t: &str) -> bool {
    let trim_t = t.trim_start();
    let lower = trim_t.to_ascii_lowercase();
    let is_short_journal_cite = trim_t.chars().count() <= 110
        && (lower.contains("mcgill jl & health")
            || lower.contains("rd & santé mcgill")
            || lower.contains("rd & sante mcgill")
            || lower.contains("queen's lj")
            || lower.contains("queen\u{2019}s lj")
            || (trim_t.starts_with('(')
                && trim_t.len() >= 8
                && trim_t.as_bytes()[1..5].iter().all(|b| b.is_ascii_digit())
                && trim_t.as_bytes().get(5) == Some(&b')')
                && (lower.contains(" l rev")
                    || lower.contains(" lj ")
                    || lower.contains(" l.j.")
                    || lower.contains(" l. rev.")
                    || lower.contains(" rev ")
                    || lower.contains(" health "))));
    trim_t.starts_with(['\u{00A9}', '\u{F0D3}', '\u{F6D9}', '\u{FFFD}'])
        || lower.starts_with("copyright")
        || lower.starts_with("authors retain copyright")
        || lower.starts_with("this work is licensed")
        || lower.contains("creative commons attribution")
        || lower.contains("cambridge.org/core")
        || lower.contains("published online by")
        || lower.contains("downloaded from")
        || lower.contains("heinonline")
        || lower.starts_with("citation:")
        || lower.starts_with("r\u{00E9}f\u{00E9}rence")
        || lower.starts_with("reference:")
        || lower.starts_with("issn")
        || lower.starts_with("doi:")
        || lower.starts_with("vol.")
        || (lower.starts_with("volume ") && lower.contains("number "))
        || is_short_journal_cite
}

#[cfg(test)]
mod tests {
    use super::detect_standalone_next_note_line;
    use std::collections::HashSet;

    #[test]
    fn standalone_next_note_splits_consecutive_stub_numbers() {
        let opened = HashSet::new();
        assert_eq!(
            detect_standalone_next_note_line("23", 22, &opened, Some("24 Hamilton, supra.")),
            Some((23, 0, 2))
        );
        assert_eq!(
            detect_standalone_next_note_line("6", 5, &opened, Some("8 R. v. Gladue.")),
            Some((6, 0, 1))
        );
        assert_eq!(
            detect_standalone_next_note_line("23", 22, &opened, Some("continued lowercase tail.")),
            None
        );
    }
}

