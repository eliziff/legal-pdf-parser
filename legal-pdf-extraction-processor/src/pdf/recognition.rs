//! Recognized pages: recognition's lines made into the model's, a text layer's quality against
//! them, and a whole document recognized.

#[allow(unused_imports, dead_code)]
use std::collections::{BTreeMap, BTreeSet, HashSet};
#[allow(unused_imports)]
use legal_pdf_core::{regex, Error, OcrLine, OcrPageRequest, PdfOcrProvider, Result};
use legal_pdf_core::model::{Diagnostic, Line, Page, Word};
#[allow(unused_imports)]
use super::ExtractedPdf;
#[allow(unused_imports)]
use super::pictures::place_picture_lines;

#[cfg_attr(not(feature = "full"), allow(dead_code))]
pub(crate) fn make_ocr_line(result: OcrLine, page: &Page, local_index: usize) -> Option<Line> {
    let mut text = result.text;
    let trimmed_end = text.trim_end().len();
    text.truncate(trimmed_end);
    let leading = text.len() - text.trim_start().len();
    // Word offsets count characters of the recognized text before it was trimmed.
    let shift = text[..leading].chars().count();
    text.replace_range(..leading, "");
    if text.is_empty() {
        return None;
    }
    let length = text.chars().count();
    let words = result
        .words
        .into_iter()
        .filter(|word| word.start >= shift && word.end - shift <= length)
        .enumerate()
        .map(|(index, word)| Word {
            id: format!("p{:04}-l{:04}-w{:03}", page.number, local_index, index + 1),
            text: word.text,
            bbox: word.bbox,
            start: word.start - shift,
            end: word.end - shift,
            underlined: false,
            struck: false,
            weight: 0.0,
        })
        .collect();
    Some(Line {
        id: format!("p{:04}-l{local_index:04}", page.number),
        page_index: page.index,
        page_number: page.number,
        source_index: 0,
        reading_order: 0,
        block_index: local_index,
        text,
        bbox: result.bbox,
        spans: vec![],
        words,
        detached_references: vec![],
        ocr: Some(legal_pdf_core::OcrEvidence {
            confidence: result.confidence,
            recovered: result.recovered,
            baseline: result.baseline,
            boundary: result.boundary,
            marker: None,
        }),
        region_id: result.region_id,
        source_tag: result.region_type,
        source: "ocr".to_owned(),
        ..Default::default()
    })
}

pub(crate) fn reindex_source_lines(pages: &mut [Page]) {
    let mut source_index = 0;
    for page in pages {
        for line in &mut page.lines {
            source_index += 1;
            line.page_index = page.index;
            line.page_number = page.number;
            line.source_index = source_index;
            line.reading_order = source_index;
        }
    }
}

/// How much of a page's text is recognition noise: the share of its words that are noise, a word
/// carrying a recognizer's reject mark ("~NSC", "~A~K~ROUP~~") weighing five. A word is noise when
/// it holds a symbol no prose writes inside a word, letters between digits or a number running
/// into letters outside an ordinal ("2Q02", "41ho"; "C-36", "T2P", "2nd" and "1601-06131" are
/// words), three of one letter in a row, no vowel in three letters or more, or a capital inside
/// lower case. One measure, read wherever a layer and a recognition are weighed.
pub(crate) fn recognition_noise(lines: &[Line]) -> f64 {
    let mut words = 0usize;
    let mut noise = 0usize;
    let mut rejects = 0usize;
    for raw_word in lines.iter().flat_map(|line| line.text.split_whitespace()) {
        let word = raw_word.trim_matches(|character: char| !character.is_alphanumeric() && character != '~');
        if word.is_empty() {
            continue;
        }
        words += 1;
        let mut stack_chars = ['\0'; 32];
        let mut spill = Vec::new();
        let mut n_chars = 0usize;
        for ch in word.chars() {
            if n_chars < stack_chars.len() && spill.is_empty() {
                stack_chars[n_chars] = ch;
                n_chars += 1;
            } else {
                if spill.is_empty() {
                    spill.extend_from_slice(&stack_chars[..n_chars]);
                }
                spill.push(ch);
            }
        }
        let characters: &[char] = if spill.is_empty() { &stack_chars[..n_chars] } else { &spill };
        let reject = word.contains('~') && characters.iter().any(|character| character.is_alphanumeric());
        rejects += usize::from(reject);
        let letters = characters.iter().filter(|character| character.is_alphabetic()).count();
        let digits = characters.iter().filter(|character| character.is_ascii_digit()).count();
        let symbol = reject
            || characters.iter().any(|character| "{}|^`<>\\•·;".contains(*character))
            || letters > 0 && raw_word.chars().any(|character| matches!(character, '•' | '·'));
        let intra_alpha_digit = letters > 0
            && digits > 0
            && !word.contains(['-', '/', '.'])
            && characters.iter().any(|character| character.is_lowercase())
            && characters
                .iter()
                .position(|character| character.is_alphabetic())
                .zip(characters.iter().rposition(|character| character.is_alphabetic()))
                .is_some_and(|(first, last)| {
                    characters[first..=last].iter().any(|character| character.is_ascii_digit())
                });
        let subclause = word.rsplit_once('(').is_some_and(|(head, tail)| {
            !head.is_empty()
                && head.chars().any(|c| c.is_ascii_digit())
                && head.chars().all(|c| c.is_ascii_digit() || c == '(' || c == ')')
                && (1..=3).contains(&tail.len())
                && tail.chars().all(|c| c.is_ascii_alphabetic())
                && raw_word.rfind('(').is_some_and(|open| raw_word[open..].contains(')'))
        });
        let mixed = !subclause && letters > 0 && digits > 0 && (intra_alpha_digit
            || characters.windows(3).any(|three|
                three[0].is_ascii_digit() && three[1].is_alphabetic() && three[2].is_ascii_digit())
            || characters.first().is_some_and(char::is_ascii_digit)
                && characters.last().is_some_and(|last| last.is_alphabetic())
                && !matches!(word.trim_start_matches(|character: char| character.is_ascii_digit()).to_lowercase().as_str(),
                    "st" | "nd" | "rd" | "th" | "d" | "e" | "er" | "re" | "s" | "a" | "b" | "c"));
        let alphabetic = letters == characters.len();
        let tripled = characters.windows(3).any(|three| three[0] == three[1] && three[1] == three[2] && three[0].is_alphabetic());
        let voiceless = alphabetic && letters >= 3
            && !characters.iter().any(|character| "aeiouyAEIOUYéèàÉ".contains(*character));
        let inner_capital = alphabetic && letters >= 3 && characters.windows(2).enumerate().any(|(at, two)|
            two[0].is_lowercase() && two[1].is_uppercase() && !(at == 1 && matches!(characters[0], 'M' | 'D' | 'O')));
        noise += usize::from(symbol || mixed || tripled || voiceless || inner_capital);
    }
    if words == 0 { 1.0 } else { (noise + 4 * rejects) as f64 / words as f64 }
}

/// How poorly a page reads, for choosing between its text layer and its recognition: its
/// recognition noise, and the share of its words of four letters or more that the other reading
/// of the document never writes.
fn reading_score_with_noise(lines: &[Line], other: &HashSet<String>, noise: f64) -> f64 {
    let words = lines.iter().flat_map(|line| line.text.split(|c: char| !c.is_alphabetic()))
        .filter(|word| word.chars().count() >= 4).collect::<Vec<_>>();
    let foreign = words.iter().filter(|word| !other.contains(&word.to_lowercase())).count();
    noise + if words.is_empty() { 0.0 } else { foreign as f64 / words.len() as f64 }
}

/// Whether a page's text reads as recognized prose: under 2.5% of words are recognition noise.
pub(crate) fn layer_reads_well(lines: &[Line]) -> bool {
    recognition_noise(lines) <= 0.025
}

/// Whether an embedded PDF text layer should be kept instead of replacing it with OCR.
pub(crate) fn keep_native_layer(
    layer_lines: &[Line],
    ocr_lines: &[Line],
    layer_words: &HashSet<String>,
    recognized_words: &HashSet<String>,
) -> bool {
    let layer_noise = recognition_noise(layer_lines);
    let ocr_noise = recognition_noise(ocr_lines);
    if layer_noise >= 0.06 && layer_noise > ocr_noise + 0.03 {
        return false;
    }
    let count = |ls: &[Line]| ls.iter().map(|line| line.text.split_whitespace().count()).sum::<usize>() as f64;
    let (layer_count, recognized_count) = (count(layer_lines), count(ocr_lines));
    let missing = |own: f64, other: f64| if other > 0.0 { (1.0 - own / other).max(0.0) } else { 0.0 };
    reading_score_with_noise(layer_lines, recognized_words, layer_noise) + missing(layer_count, recognized_count)
        <= reading_score_with_noise(ocr_lines, layer_words, ocr_noise) + missing(recognized_count, layer_count)
}

/// How much printable text a page holds; decoding garbage is pdf-inspector's verdict, folded in
/// where the page is assembled.
pub(crate) fn text_quality(lines: &[Line]) -> f64 {
    // Python's str.isprintable accepts Unicode L/M/N/P/S plus ASCII space,
    // and rejects every other separator/control/format/private/unassigned
    // scalar. The already-required regex crate exposes those categories.
    let printable =
        regex!(r"[\p{L}\p{M}\p{N}\p{P}\p{S} ]");
    let mut count = lines.len().saturating_sub(1);
    let mut printable_count = 0;
    let mut trimmed = 0;
    let mut trailing_whitespace = 0;
    let mut has_text = false;
    for (index, line) in lines.iter().enumerate() {
        if index > 0 && has_text {
            trailing_whitespace += 1;
        }
        if line.text.is_ascii() {
            for &b in line.text.as_bytes() {
                count += 1;
                if (0x20..=0x7E).contains(&b) {
                    printable_count += 1;
                }
                if b.is_ascii_whitespace() {
                    trailing_whitespace += usize::from(has_text);
                } else {
                    trimmed += trailing_whitespace + 1;
                    trailing_whitespace = 0;
                    has_text = true;
                }
            }
        } else {
            printable_count += printable.find_iter(&line.text).count();
            for character in line.text.chars() {
                count += 1;
                if character.is_whitespace() {
                    trailing_whitespace += usize::from(has_text);
                } else {
                    trimmed += trailing_whitespace + 1;
                    trailing_whitespace = 0;
                    has_text = true;
                }
            }
        }
    }
    let printable_share = printable_count as f64 / count.max(1) as f64;
    let quantity = (trimmed as f64 / 100.0).min(1.0);
    ((quantity * printable_share).max(0.0) * 10_000.0).round_ties_even() / 10_000.0
}

/// What a recognizer is asked of the page at `page_index`: its size, the regions to read (none: the
/// whole page), and, where `boxes`, its lines' and words' boxes.
fn page_request(page_index: usize, page: &Page, regions: Vec<[f64; 4]>, boxes: bool) -> OcrPageRequest {
    let lines = if boxes { page.lines.iter().map(|line| line.bbox).collect() } else { Vec::new() };
    let words = if boxes { page.lines.iter().map(|line| line.words.iter().map(|word| word.bbox).collect()).collect() } else { Vec::new() };
    OcrPageRequest { page_index, width: page.width, height: page.height, regions, lines, words }
}

/// A recognizer's lines read as the page's lines, numbered on from `first`.
fn read_lines(lines: Vec<OcrLine>, page: &Page, first: usize) -> Vec<Line> {
    lines.into_iter().enumerate().filter_map(|(offset, line)| make_ocr_line(line, page, first + offset)).collect()
}

/// Apply recognition to extracted pages without loading or extracting the PDF again.
#[cfg(feature = "full")]
pub fn recognize_pdf(
    pdf: &[u8],
    extracted: &mut ExtractedPdf,
    ocr: Option<&mut dyn PdfOcrProvider>,
    ocr_pages: Option<&[usize]>,
) -> Result<()> {
    let ExtractedPdf {
        pages,
        separators,
        diagnostics,
        metadata,
        image_regions,
        ..
    } = extracted;
    let mut weak_pages: BTreeSet<usize> = metadata.pages_needing_ocr.iter().copied().collect();
    diagnostics.retain(|diagnostic| diagnostic.code != "OCR_REQUIRED");
    let routed_pages: Vec<_> = weak_pages
        .iter()
        .copied()
        .filter(|page| ocr_pages.is_none_or(|selected| selected.contains(page)))
        .collect();
    let mut reindex = false;
    if let Some(provider) = ocr {
        // Pages recognized whole, and the pictures on other pages, in page order.
        let picture_pages: BTreeMap<usize, &Vec<[f64; 4]>> = image_regions
            .iter()
            .filter(|(page, _)| {
                !weak_pages.contains(page) && ocr_pages.is_none_or(|selected| selected.contains(page))
            })
            .map(|(&page, regions)| (page, regions))
            .collect();
        let mut requests: Vec<_> = routed_pages
            .iter()
            .map(|&page_index| (page_index, Vec::new()))
            .chain(picture_pages.iter().map(|(&page_index, regions)| (page_index, regions.to_vec())))
            .filter_map(|(page_index, regions)| pages.get(page_index).map(|page| page_request(page_index, page, regions, false)))
            .collect();
        requests.sort_by_key(|request| request.page_index);
        let results = legal_pdf_core::profile::measure("extract.ocr", || {
            provider.extract_pages(pdf, &requests)
        })?;
        // Each page's recognition, read as lines.
        let mut recognized = Vec::new();
        for result in results {
            let Some(page) = pages.get_mut(result.page_index) else {
                return Err(Error::Message(format!(
                    "OCR returned an unknown page index: {}",
                    result.page_index
                )));
            };
            if let Some(regions) = picture_pages.get(&result.page_index) {
                let mut lines = result.lines;
                for region in regions.iter() {
                    let (inside, rest): (Vec<_>, Vec<_>) = lines.into_iter().partition(|line| {
                        let x = (line.bbox[0] + line.bbox[2]) / 2.0;
                        let y = (line.bbox[1] + line.bbox[3]) / 2.0;
                        region[0] <= x && x <= region[2] && region[1] <= y && y <= region[3]
                    });
                    lines = rest;
                    let first = page.lines.len() + 1;
                    // A picture's lines join its page when the recognizer is sure of them: at least
                    // 0.97 over their characters. A picture of type reads at 0.99 and more; a seal's
                    // lettering, a chart, a signature or a blurred letterhead at 0.95 and less.
                    let characters = |line: &OcrLine| line.text.trim().chars().count() as f64;
                    let total = inside.iter().map(characters).sum::<f64>();
                    let sure = inside.iter().map(|line| characters(line) * line.confidence).sum::<f64>();
                    if total == 0.0 || sure < 0.97 * total {
                        continue;
                    }
                    let mut read = read_lines(inside, page, first);
                    read.sort_by(|a, b| (a.bbox[1] + a.bbox[3]).total_cmp(&(b.bbox[1] + b.bbox[3])));
                    place_picture_lines(page, region, read);
                    reindex = true;
                }
                continue;
            }
            recognized.push((result.page_index, read_lines(result.lines, page, 1), result.separator_y));
        }
        // A page that has a text layer of its own keeps it unless its recognition reads measurably
        // better by the same measure: noise words, and words the other reading never writes
        // anywhere in the document ("Arangement" where the layer writes "Arrangement" throughout;
        // "IPJTRODUCTION" where the recognition writes "INTRODUCTION"). Both readings are measured
        // against the same ground: the words of the pages not recognized, which they share, and the
        // other reading of the pages that were; a vocabulary of the recognized pages alone would
        // call every word of a long document's layer foreign.
        let vocabulary = |lines: &mut dyn Iterator<Item = &Line>| lines
            .flat_map(|line| line.text.split(|c: char| !c.is_alphabetic()).filter(|word| !word.is_empty())
                .map(str::to_lowercase).collect::<Vec<_>>())
            .collect::<HashSet<_>>();
        let recognized_pages: HashSet<usize> = recognized.iter().map(|(page_index, _, _)| *page_index).collect();
        let layer = |page: &&Page| page.source == "native";
        let common = vocabulary(&mut pages.iter().enumerate().filter(|(index, page)| layer(page) && !recognized_pages.contains(index))
            .flat_map(|(_, page)| page.lines.iter().filter(|line| line.source == "native")));
        let mut layer_words = common.clone();
        layer_words.extend(vocabulary(&mut pages.iter().enumerate().filter(|(index, page)| layer(page) && recognized_pages.contains(index))
            .flat_map(|(_, page)| page.lines.iter().filter(|line| line.source == "native"))));
        let mut recognized_words = common;
        recognized_words.extend(vocabulary(&mut recognized.iter().flat_map(|(_, lines, _)| lines.iter())));
        for (page_index, lines, separator_y) in recognized {
            let page = &mut pages[page_index];
            if lines.is_empty() {
                continue;
            }
            // A scan whose own words are only a stamp over it has no layer to keep: the stamp is
            // in its image, and the document's other pages give it no vocabulary to be read by.
            let stamped = metadata.scanned_pages.contains(&page_index)
                && page.lines.iter().map(|line| line.bbox[2] - line.bbox[0]).sum::<f64>() < 2.0 * page.width;
            let layered = page.source == "native" && !page.lines.is_empty() && !stamped;
            if layered && keep_native_layer(&page.lines, &lines, &layer_words, &recognized_words) {
                weak_pages.remove(&page_index);
                continue;
            }
            reindex = true;
            page.lines = lines;
            page.source = "ocr".to_owned();
            page.text_quality = 0.5;
            weak_pages.remove(&page_index);
            if let Some(separator) = separator_y {
                separators[page_index] = Some(separator);
            }
        }
        // A recognized page's lines and words are measured in its render too: the recognizer writes
        // no font flags or sizes, so their strokes and capitals are its only type evidence.
        let requests: Vec<_> = pages
            .iter()
            .enumerate()
            .filter(|(index, page)| page.source == "ocr" && !page.lines.is_empty() && ocr_pages.is_none_or(|selected| selected.contains(index)))
            .map(|(page_index, page)| page_request(page_index, page, Vec::new(), true))
            .collect();
        if !requests.is_empty() {
            provider.separators(pdf, &requests);
        }
        // A scan that keeps its own text layer still prints the rule above its notes in its
        // image: read the rule there where nothing else found one, and each line's ink.
        let requests: Vec<_> = metadata
            .scanned_pages
            .iter()
            .filter(|&&index| pages.get(index).is_some_and(|page| page.source == "native" && !page.lines.is_empty()))
            .filter_map(|&page_index| pages.get(page_index).map(|page| page_request(page_index, page, Vec::new(), true)))
            .collect();
        if !requests.is_empty() {
            // The rule is the notes' only where a line below it opens as a note does, with its
            // number or mark: a signature line or a table's border has none under it.
            let opens_note = |line: &Line| {
                let text = line.text.trim_start();
                let label = text
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || "*†‡§".contains(*c))
                    .count();
                (1..=3).contains(&label)
                    && text.chars().nth(label).is_some_and(|c| c.is_whitespace() || ".)".contains(c))
            };
            for (request, separator) in requests.iter().zip(provider.separators(pdf, &requests)) {
                if separators[request.page_index].is_some() {
                    continue;
                }
                separators[request.page_index] = separator.filter(|y| {
                    pages[request.page_index]
                        .lines
                        .iter()
                        .any(|line| line.bbox[1] > *y && opens_note(line))
                });
            }
        }
        // A kept layer's lost note numbers, read again by our recognizer.
        let requests: Vec<_> = metadata
            .scanned_pages
            .iter()
            .filter_map(|&page_index| {
                pages.get(page_index).filter(|page| page.source == "native" && !page.lines.is_empty()).map(|page| page_request(page_index, page, Vec::new(), false))
            })
            .collect();
        if !requests.is_empty() {
            for result in provider.extract_pages(pdf, &requests)? {
                let Some(page) = pages.get_mut(result.page_index) else {
                    continue;
                };
                let recognized = read_lines(result.lines, page, 1);
                for line in page.lines.iter_mut().filter(|line| line.source == "native") {
                    let read = crate::reread::reading_of(line, &recognized);
                    crate::reread::splice_numbers(line, &read);
                }
            }
        }
        // Paragraph numbers the scan lost, from the run they stand in and the margin read again.
        if crate::paragraph_recovery::recover(pdf, pages, &metadata.scanned_pages, separators, provider) > 0 {
            reindex = true;
        }
    }
    if reindex {
        reindex_source_lines(pages);
        legal_pdf_core::associate_ocr_markers(pages);
    }
    let unresolved_pages: Vec<_> = weak_pages.into_iter().collect();
    for &page_index in &unresolved_pages {
        diagnostics.push(Diagnostic::new("OCR_REQUIRED", Some(page_index)));
    }

    metadata.pages_needing_ocr = unresolved_pages;
    metadata.ocr_routed_pages = routed_pages;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str) -> Line {
        Line {
            text: text.to_owned(),
            ..Default::default()
        }
    }

    #[test]
    fn corrupt_legacy_ocr_layer_fails_quality_gate() {
        let lines = [
            line("although it i• h11rd to reduce to one common formula the conditions"),
            line("under which the l11w will imply a promise to repay money received to the plaintiff's u1e."),
            line("Hamilton·L.J. argued what course wh11t might h11ve been between m11n and Scotl11nd Ac1jna."),
            line("This illu1uated unju.,;t enrichment in pre• dominant legal writing."),
        ];
        assert!(
            recognition_noise(&lines) > 0.025,
            "expected > 0.025 noise, got {}",
            recognition_noise(&lines)
        );
        assert!(!layer_reads_well(&lines));
    }

    #[test]
    fn clean_legal_prose_with_calls_ordinals_and_codes_passes_quality_gate() {
        let lines = [
            line("In Deglman v. Guaranty Trust Co. and Constantineau,1 the Court held14 otherwise."),
            line("Bill C-36 and form T2P applied under s. 12(a) for the 2nd time since the 1990s."),
            line("Earlier authorities also settled the same point across multiple decided cases.32"),
            line("Where a statutory condition is satisfied in ordinary prose, no noise is recorded."),
        ];
        assert_eq!(recognition_noise(&lines), 0.0, "clean prose should have zero noise");
        assert!(layer_reads_well(&lines));
    }

    #[test]
    fn keep_native_layer_rejects_garbled_layer_even_with_more_tokens() {
        let garbled = [
            line("sssunidees ers | (Nox) sivchpi 189: BATUTAT? mMOCMCAAAA TL"),
            line("Whith be forufplemenG aS St ASS yusuIdO}SADpIy"),
        ];
        let ocr = [
            line("The statutes of Canada apply to the appellant."),
        ];
        let layer_words = HashSet::from([" appellant".trim().to_owned(), "sssunidees".to_owned()]);
        let recognized_words = HashSet::from(["statutes".to_owned(), "canada".to_owned(), "apply".to_owned(), "appellant".to_owned()]);
        assert!(!keep_native_layer(&garbled, &ocr, &layer_words, &recognized_words));
    }

    #[test]
    fn keep_native_layer_rejects_upside_down_garbled_layer_for_clean_ocr() {
        let upside_down = [
            line("YUSUIdO}SADpIy NVMAHOLVISYS H.LYON anc."),
            line("aS St ASS mMOCMCAAAA 2Q02 41ho"),
        ];
        let ocr = [
            line("Ontario Superior Court of Justice."),
        ];
        let layer_words = HashSet::from(["anc".to_owned()]);
        let recognized_words = HashSet::from(["ontario".to_owned(), "superior".to_owned(), "court".to_owned(), "justice".to_owned()]);
        assert!(!keep_native_layer(&upside_down, &ocr, &layer_words, &recognized_words));
    }

    #[test]
    fn keep_native_layer_preserves_clean_native_prose_over_noisier_ocr() {
        let clean = [
            line("The court held that the statutory appeal must be dismissed."),
        ];
        let noisy_ocr = [
            line("The c0urt h3ld th4t the st4tut0ry 4pp3al mu5t be d1sm1ssed."),
        ];
        let layer_words = HashSet::from(["court".to_owned(), "held".to_owned(), "statutory".to_owned(), "appeal".to_owned(), "dismissed".to_owned()]);
        let recognized_words = HashSet::new();
        assert!(keep_native_layer(&clean, &noisy_ocr, &layer_words, &recognized_words));
    }
}
