//! URL whitespace and spacing-diacritic repair helpers for rendered lines.

use legal_structure_model::utf16_len;

/// Matches a leading kerning-split uppercase Roman numeral (`"I V."`, `"V I."`, `"V I I)"`, ...)
/// followed by whitespace or end-of-line, returning `(prefix_byte_len_before_delim, canonical_roman)`.
pub(crate) fn split_roman_prefix_bytes(trimmed: &str) -> Option<(usize, String)> {
    let bytes = trimmed.as_bytes();
    let mut end = 0usize;
    while end < bytes.len() && matches!(bytes[end], b'I' | b'V' | b'X' | b' ') {
        end += 1;
    }
    let core_trimmed = trimmed[..end].trim_end();
    if core_trimmed.is_empty() || !core_trimmed.contains(' ') {
        return None;
    }
    let rest = &trimmed[core_trimmed.len()..];
    let after_delim = rest.strip_prefix('.').or_else(|| rest.strip_prefix(')'))?;
    if !after_delim.is_empty() && !after_delim.starts_with(char::is_whitespace) {
        return None;
    }
    if !core_trimmed
        .split_whitespace()
        .all(|part| !part.is_empty() && part.bytes().all(|b| matches!(b, b'I' | b'V' | b'X')))
    {
        return None;
    }
    let compact: String = core_trimmed
        .chars()
        .filter(|&c| matches!(c, 'I' | 'V' | 'X'))
        .collect();
    (compact.len() >= 2 && legal_structure_model::headings::is_ascii_roman(&compact, true))
        .then_some((core_trimmed.len(), compact))
}

/// Emits a line edit collapsing a leading kerning-split Roman numeral prefix (e.g. `"I V. "` -> `"IV. "`).
pub(crate) fn kerning_split_roman_heading_edits(line: &str) -> Vec<(usize, usize, String)> {
    let ws = line.len() - line.trim_start().len();
    let Some((prefix_len, compact)) = split_roman_prefix_bytes(&line[ws..]) else {
        return Vec::new();
    };
    let start_u16 = utf16_len(&line[..ws]);
    let end_u16 = utf16_len(&line[..ws + prefix_len]);
    vec![(start_u16, end_u16, compact)]
}

/// Inserts a space after unspaced outline heading markers (e.g. `"II.CANADIAN"` -> `"II. CANADIAN"`,
/// `"B.CEA"` -> `"B. CEA"`, `"1.Moral"` -> `"1. Moral"`).
pub(crate) fn unspaced_outline_heading_edits(line: &str) -> Vec<(usize, usize, String)> {
    let ws = line.len() - line.trim_start().len();
    let trimmed = &line[ws..];
    if legal_structure_model::headings::classify_heading_series(trimmed).is_none() {
        return Vec::new();
    }
    let Some(dot_rel) = trimmed.find('.') else {
        return Vec::new();
    };
    if dot_rel == 0 || dot_rel > 6 {
        return Vec::new();
    }
    let tok = &trimmed[..dot_rel];
    let after = &trimmed[dot_rel + 1..];
    let Some(next_ch) = after.chars().next() else {
        return Vec::new();
    };
    if next_ch.is_whitespace() || !next_ch.is_alphabetic() {
        return Vec::new();
    }
    // Avoid initialisms/acronyms like `U.S.` or single-letter initials followed by `.`.
    if after[next_ch.len_utf8()..].starts_with('.') {
        return Vec::new();
    }
    let valid_tok = tok.bytes().all(|b| b.is_ascii_digit())
        || (tok.len() == 1 && tok.as_bytes()[0].is_ascii_uppercase())
        || legal_structure_model::headings::is_ascii_roman(tok, true);
    if !valid_tok {
        return Vec::new();
    }
    let u16 = utf16_len(&line[..ws + dot_rel]);
    vec![(u16, u16 + 1, ". ".to_owned())]
}

/// Removes stray internal spaces inside bracketed citation years (`"[ 1966]"` / `"[1966 ]"` -> `"[1966]"`).
pub(crate) fn citation_spacing_edits(line: &str) -> Vec<(usize, usize, String)> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            let mut left_ws = 0usize;
            while j < bytes.len() && bytes[j] == b' ' {
                left_ws += 1;
                j += 1;
            }
            if j + 4 <= bytes.len()
                && bytes[j..j + 4].iter().all(u8::is_ascii_digit)
                && matches!(bytes[j], b'1' | b'2')
            {
                let mut k = j + 4;
                let mut right_ws = 0usize;
                while k < bytes.len() && bytes[k] == b' ' {
                    right_ws += 1;
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b']' && (left_ws > 0 || right_ws > 0) {
                    let u_s = utf16_len(&line[..i + 1]);
                    let u_e = utf16_len(&line[..k]);
                    let year = &line[j..j + 4];
                    out.push((u_s, u_e, year.to_owned()));
                    i = k + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

pub(crate) fn is_url_open_str(s: &str, was_open: bool) -> bool {
    let low = s.to_ascii_lowercase();
    if was_open {
        return !s.contains('>');
    }
    low.rfind('<').is_some_and(|pos| {
        let tail = low[pos + 1..].trim_start();
        !tail.contains('>')
            && (tail.starts_with("http")
                || tail.starts_with("www")
                || tail.starts_with("doi.org")
                || tail.starts_with("ftp://")
                || tail.contains('/'))
    })
}

pub(crate) fn url_internal_space_edits(line: &str, url_was_open: bool) -> Vec<(usize, usize, String)> {
    let bytes = line.as_bytes();
    let lower = line.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    if url_was_open {
        let end = line.find('>').map_or(line.len(), |g| g + 1);
        ranges.push((0, end));
        pos = end;
    }
    while let Some(rel) = line[pos..].find('<') {
        let abs = pos + rel;
        let tail_low = &lower[abs + 1..];
        let close = line[abs + 1..].find('>').map_or(line.len(), |c| abs + 1 + c);
        let seg_low = lower[abs + 1..close].trim_start();
        let seg_compact: String = seg_low.chars().filter(|c| !c.is_whitespace()).collect();
        let looks_url = seg_compact.contains("://")
            || seg_compact.starts_with("www.")
            || seg_compact.starts_with("www1.")
            || seg_compact.starts_with("doi.org")
            || (seg_compact.contains('/')
                && [
                    ".ca/", ".com/", ".org/", ".edu/", ".gov/", ".uk/", ".au/", ".eu/", ".io/",
                    ".net/", ".int/", ".pdf", ".html",
                ]
                .iter()
                .any(|ext| tail_low.contains(ext) || seg_compact.contains(ext)));
        if looks_url {
            ranges.push((abs + 1, close));
        }
        pos = close.saturating_add(1).min(line.len());
    }
    for (rs, re) in ranges {
        if rs >= re || re > line.len() {
            continue;
        }
        let seg_str = &line[rs..re];
        let is_spaced_url = seg_str
            .split_whitespace()
            .filter(|t| t.chars().count() == 1)
            .count()
            >= 4;
        for i in rs..re {
            if bytes[i] != b' ' {
                continue;
            }
            let slash_or_hyph_before = i > rs && matches!(bytes[i - 1], b'/' | b'-');
            let pct_hex_before = (i >= rs + 2 && bytes[i - 2] == b'%' && bytes[i - 1].is_ascii_hexdigit())
                || (i >= rs + 3
                    && bytes[i - 3] == b'%'
                    && bytes[i - 2].is_ascii_hexdigit()
                    && bytes[i - 1].is_ascii_hexdigit());
            if is_spaced_url || slash_or_hyph_before || pct_hex_before {
                let u16 = utf16_len(&line[..i]);
                out.push((u16, u16 + 1, String::new()));
            }
        }
    }
    out
}

pub(crate) fn spacing_diacritic_edits(line: &str) -> Vec<(usize, usize, String)> {
    if line.is_ascii()
        || (!line.contains('\u{00B8}') && !line.contains('\u{00B4}') && !line.contains('\u{02DC}'))
    {
        return Vec::new();
    }
    let chars: Vec<char> = line.chars().collect();
    let mut u16_pos = Vec::with_capacity(chars.len() + 1);
    let mut acc = 0usize;
    for &c in &chars {
        u16_pos.push(acc);
        acc += c.len_utf16();
    }
    u16_pos.push(acc);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '\u{00B8}' => {
                let prev = i.checked_sub(1).map(|p| chars[p]);
                let next = chars.get(i + 1).copied();
                if matches!(prev, Some('c' | 'C')) && matches!(next, Some('a' | 'o' | 'u' | 'A' | 'O' | 'U')) {
                    let rep = if prev == Some('C') { "\u{00C7}" } else { "\u{00E7}" };
                    out.push((u16_pos[i - 1], u16_pos[i + 1], rep.to_owned()));
                } else if prev.is_some_and(|c| c.is_ascii_alphabetic() && !matches!(c, 'c' | 'C'))
                    || next.is_none_or(|c| c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':'))
                {
                    out.push((u16_pos[i], u16_pos[i + 1], ",".to_owned()));
                }
            }
            '\u{00B4}' => {
                let prev = i.checked_sub(1).map(|p| chars[p]);
                let next = chars.get(i + 1).copied();
                let next2 = chars.get(i + 2).copied();
                let acute_char = next.and_then(|c| match c {
                    'a' => Some("\u{00E1}"), 'A' => Some("\u{00C1}"),
                    'e' => Some("\u{00E9}"), 'E' => Some("\u{00C9}"),
                    'i' => Some("\u{00ED}"), 'I' => Some("\u{00CD}"),
                    'o' => Some("\u{00F3}"), 'O' => Some("\u{00D3}"),
                    'u' => Some("\u{00FA}"), 'U' => Some("\u{00DA}"),
                    'y' => Some("\u{00FD}"), 'Y' => Some("\u{00DD}"),
                    'c' => Some("\u{0107}"), 'C' => Some("\u{0106}"),
                    'n' => Some("\u{0144}"), 'N' => Some("\u{0143}"),
                    's' => Some("\u{015B}"), 'S' => Some("\u{015A}"),
                    'z' => Some("\u{017A}"), 'Z' => Some("\u{0179}"),
                    _ => None,
                });
                let is_elision_prefix = prev.is_some_and(|p| matches!(p, 'd' | 'l' | 'j' | 'n' | 's' | 'c' | 'm' | 't' | 'D' | 'L' | 'J' | 'N' | 'S' | 'C' | 'M' | 'T'))
                    && (i < 2 || !chars[i - 2].is_alphabetic());
                let is_s_possessive = prev.is_some_and(|c| c.is_ascii_alphabetic())
                    && matches!(next, Some('s' | 'S'))
                    && next2.is_none_or(|c| !c.is_alphabetic());
                if is_s_possessive || is_elision_prefix || next.is_some_and(|c| c.is_ascii_digit()) {
                    out.push((u16_pos[i], u16_pos[i + 1], "\u{2019}".to_owned()));
                } else if let Some(rep) = acute_char {
                    out.push((u16_pos[i], u16_pos[i + 2], rep.to_owned()));
                    i += 2;
                    continue;
                }
            }
            '\u{02DC}' => {
                if let Some(rep) = chars.get(i + 1).and_then(|c| match c {
                    'n' => Some("\u{00F1}"), 'N' => Some("\u{00D1}"),
                    'a' => Some("\u{00E3}"), 'A' => Some("\u{00C3}"),
                    'o' => Some("\u{00F5}"), 'O' => Some("\u{00D5}"),
                    _ => None,
                }) {
                    out.push((u16_pos[i], u16_pos[i + 2], rep.to_owned()));
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// Replaces Symbol-font Private Use Area asterisk `\u{F02A}` with ASCII `'*'` and `\u{F0D3}` with `'©'`.
pub(crate) fn pua_symbol_edits(line: &str) -> Vec<(usize, usize, String)> {
    if !line.contains('\u{F02A}') && !line.contains('\u{F0D3}') {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut u16 = 0usize;
    for ch in line.chars() {
        let w = ch.len_utf16();
        if ch == '\u{F02A}' {
            out.push((u16, u16 + w, "*".to_owned()));
        } else if ch == '\u{F0D3}' {
            out.push((u16, u16 + w, "\u{00A9}".to_owned()));
        }
        u16 += w;
    }
    out
}

/// Collapses letter-spaced small-caps ASCII runs (`B R Y A N   S C H W A R T Z`) into words.
pub(crate) fn letter_spaced_small_caps_edits(line: &str) -> Vec<(usize, usize, String)> {
    let bytes = line.as_bytes();
    if bytes.len() < 9 {
        return Vec::new();
    }
    let mut runs: Vec<(usize, usize, String)> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_word_start = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if at_word_start && bytes[i].is_ascii_uppercase() {
            let start = i;
            let mut letters = String::new();
            let mut cur = i;
            loop {
                let next = cur + 1;
                if next < bytes.len() && bytes[next].is_ascii_alphanumeric() {
                    // Normal multi-letter word, abort run
                    letters.clear();
                    break;
                }
                letters.push(bytes[cur] as char);
                if next + 1 < bytes.len()
                    && bytes[next] == b' '
                    && bytes[next + 1].is_ascii_uppercase()
                    && (next + 2 == bytes.len() || !bytes[next + 2].is_ascii_alphanumeric())
                {
                    cur = next + 1;
                } else {
                    cur = next;
                    break;
                }
            }
            if letters.len() >= 2 {
                runs.push((start, cur, letters));
                i = cur;
                continue;
            }
        }
        i += 1;
    }
    if runs.iter().map(|(_, _, l)| l.len()).max().unwrap_or(0) < 5 {
        return Vec::new();
    }
    // Convert byte offsets (guaranteed ASCII) to UTF-16 code units.
    runs.into_iter()
        .map(|(bs, be, letters)| {
            let u_start: usize = line[..bs].chars().map(char::len_utf16).sum();
            let u_end = u_start + (be - bs);
            (u_start, u_end, letters)
        })
        .collect()
}
