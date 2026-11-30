//! The text a PDF's lines hold as the structure stage reads it: a paragraph's measure (`paragraphs`), the numbering a
//! heading opens with (`heading_ladder`), the words of text and labels (`text`), lines joined into text (`joining`),
//! each line's place in the document's text (`text_index`).

pub mod heading_ladder;
pub mod joining;
pub mod paragraphs;
pub mod text;
pub mod text_index;

use legal_structure_model::utf16_len;

/// The figures a line's text opens on: what they read, and their first and past-last UTF-16 code unit.
pub fn leading_figures(text: &str) -> Option<(u32, (usize, usize))> {
    let start = text.find(|c: char| !c.is_whitespace())?;
    let length = text[start..].bytes().take_while(u8::is_ascii_digit).count();
    if length == 0 {
        return None;
    }
    let after = &text[start + length..];
    let next_b = after.as_bytes().first().copied();
    let valid_sep = match next_b {
        None => true,
        Some(b'(' | b':' | b'-' | b'/') => false,
        Some(b'.') => !after.as_bytes().get(1).is_some_and(u8::is_ascii_digit),
        Some(b')' | b']') => after
            .as_bytes()
            .get(1)
            .is_none_or(|b| b.is_ascii_whitespace() || *b == b'.'),
        Some(_) => after.chars().next().is_some_and(char::is_whitespace),
    };
    if !valid_sep {
        return None;
    }
    let val: u32 = text[start..start + length].parse().ok()?;
    let trimmed_after = after.trim_start_matches(['.', ')', ']', ' ', '\t']);
    if val >= 100
        && trimmed_after.starts_with('(')
        && trimmed_after[1..].bytes().take(4).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let at = utf16_len(&text[..start]);
    Some((val, (at, at + length)))
}
