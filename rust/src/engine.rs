use crate::contract::DocOptions;
use crate::{PdfRequest, RecognitionProgress};
use legal_pdf_core::model::{PARSER_VERSION, SCHEMA_VERSION};
#[cfg(feature = "fs-cache")]
use legal_pdf_core::{default_cache_dir, FsCache};
use legal_pdf_core::{
    decode_gzip_packed, encode_gzip_packed, CacheKind, Error, FailureKind, NoopCache, ParseCache,
    Result,
};
use legal_pdf_extraction_processor::{extract_pdf_pages, recognize_pdf, ExtractedPdf};
#[cfg(feature = "ocr")]
use legal_pdf_ocr::{OcrOptions, OcrProvider, PreparedOcrProvider};
#[cfg(feature = "doc")]
use legal_pdf_structure::Doc;
use legal_pdf_structure::{StructureIdentity, StructureOutput};
use legal_pdf_support::{profile, PdfDocument, PdfStatus};
use legal_structure_model::{
    serialization_sha256, DetectionProfile, DocumentStructure, DOCUMENT_STRUCTURE_SCHEMA,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

// v4: a blank page (no text, no image) is not a page needing recognition.
// v5: text painted inside a clip of no area is hidden, and no longer read.
#[doc(hidden)]
pub const EXTRACTION_CACHE_SCHEMA: &str = "legalpdf.extraction-cache.v5";
/// How a page is drawn for recognition, as the rasters cached for it are keyed: raised when the drawing changes.
#[cfg(feature = "ocr")]
const RASTER_VERSION: &str = "1";
/// The recognizer's code a page's reading is cached under, alongside its provider's identity: a version, as extraction's
/// schema is, never a fingerprint of source files, which discarded every recognized page on edits that read no page
/// differently. Its value is the fingerprint the cache was written under (legal-pdf-parser f67cff9); a change to how a
/// page is read gives it a new one.
#[cfg_attr(not(feature = "ocr"), allow(dead_code))]
const RECOGNITION_CODE: &str = "a15fdddbf3186a9c7e19d1d5d524bf730b92ce19ad6ad2c17d108cd21b1a2d7b";

#[cfg(feature = "ocr")]
struct DeferredOcrProvider<'a> {
    options: &'a OcrOptions,
    prepared: Option<PreparedOcrProvider>,
    runtime: Option<OcrProvider>,
    cache: &'a dyn ParseCache,
    require_cache_write: bool,
    cache_identity: String,
    /// What the raster measures are cached under: this source and the raster code, not recognition.
    raster_identity: String,
    /// The page last rendered for regions read again, by page and scale: a page's regions share it.
    region_render: Option<(usize, i64, legal_pdf_ocr::GrayRender)>,
    progress: RecognitionProgress<'a>,
    /// What each measured page's render shows, by page.
    rasters: BTreeMap<usize, legal_pdf_core::RasterReading>,
}

#[cfg(feature = "ocr")]
#[derive(Serialize, Deserialize)]
struct CachedRaster {
    key: String,
    reading: legal_pdf_core::RasterReading,
}

#[cfg(feature = "ocr")]
#[derive(Serialize, Deserialize)]
struct CachedOcrPage {
    key: String,
    page: legal_pdf_core::OcrPageResult,
}

#[cfg(feature = "ocr")]
#[derive(Serialize, Deserialize)]
struct CachedRegion {
    key: String,
    lines: Vec<legal_pdf_core::OcrLine>,
}

#[cfg(feature = "ocr")]
fn cached_rasters(
    cache: &dyn ParseCache,
    identity: &str,
    pdf: &[u8],
    requests: &[legal_pdf_core::OcrPageRequest],
) -> Vec<CachedRaster> {
    let keys = requests
        .iter()
        .map(|request| {
            serialization_sha256(&(
                "raster-v4",
                identity,
                request.page_index,
                request.width,
                request.height,
                &request.lines,
                &request.words,
            ))
        })
        .collect::<Vec<_>>();
    let mut found = keys
        .iter()
        .map(|key| {
            cache
                .get(CacheKind::Raster, key)
                .and_then(|bytes| decode_gzip_packed::<CachedRaster>(&bytes, "raster cache").ok())
                .filter(|cached| &cached.key == key)
        })
        .collect::<Vec<_>>();
    let missing = (0..requests.len())
        .filter(|&n| found[n].is_none())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        let wanted = missing
            .iter()
            .map(|&n| requests[n].clone())
            .collect::<Vec<_>>();
        for (&n, reading) in missing
            .iter()
            .zip(legal_pdf_ocr::raster_page_rules(pdf, &wanted))
        {
            let cached = CachedRaster {
                key: keys[n].clone(),
                reading,
            };
            if cache.is_enabled() {
                if let Ok(encoded) = encode_gzip_packed(&cached, "raster cache") {
                    let _ = cache.put(CacheKind::Raster, &keys[n], &encoded);
                }
            }
            found[n] = Some(cached);
        }
    }
    found
        .into_iter()
        .map(|cached| {
            cached.unwrap_or(CachedRaster {
                key: String::new(),
                reading: Default::default(),
            })
        })
        .collect()
}

#[cfg(feature = "ocr")]
impl DeferredOcrProvider<'_> {
    /// The recognizer, prepared and initialized lazily the first time a page or region actually needs OCR.
    fn runtime(&mut self) -> Result<&mut OcrProvider> {
        if self.runtime.is_none() {
            let provider = if let Some(prepared) = self.prepared.take() {
                profile::measure("provider_runtime_ocr", || {
                    OcrProvider::from_prepared(self.options, prepared)
                })
            } else {
                profile::measure("provider_runtime_ocr", || OcrProvider::new(self.options))
            }
            .map_err(|error| error.failure(FailureKind::OcrRuntime))?;
            self.runtime = Some(provider);
        }
        Ok(self.runtime.as_mut().expect("OCR runtime initialized"))
    }
}

#[cfg(feature = "ocr")]
impl legal_pdf_core::PdfOcrProvider for DeferredOcrProvider<'_> {
    fn extract_pages(
        &mut self,
        pdf: &[u8],
        requests: &[legal_pdf_core::OcrPageRequest],
    ) -> Result<Vec<legal_pdf_core::OcrPageResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let (mut results, mut missing, mut keys) = (Vec::new(), Vec::new(), BTreeMap::new());
        for request in requests {
            let key = serialization_sha256(&(
                &self.cache_identity,
                request.page_index,
                request.width,
                request.height,
                &request.regions,
            ));
            let cached = self
                .cache
                .get(CacheKind::OcrPage, &key)
                .and_then(|bytes| {
                    decode_gzip_packed::<CachedOcrPage>(&bytes, "ocr page cache").ok()
                })
                .filter(|cached| cached.key == key && cached.page.page_index == request.page_index);
            if let Some(cached) = cached {
                results.push(cached.page);
            } else {
                missing.push(request.clone());
                keys.insert(request.page_index, key);
            }
        }
        let progress = self.progress;
        let report = |done: usize| {
            if let Some(progress) = progress {
                progress(done, requests.len());
            }
        };
        report(results.len());
        if missing.is_empty() {
            return Ok(results);
        }
        self.runtime()?;
        // Progress is reported per window of 4, 8 and then 16 pages, one runtime throughout.
        let mut windows = Vec::new();
        let mut rest = missing.as_slice();
        let mut size = if progress.is_some() { 4 } else { rest.len() };
        while !rest.is_empty() {
            let (window, after) = rest.split_at(size.min(rest.len()));
            windows.push(window);
            rest = after;
            size = (size * 2).min(16);
        }
        let raster_requests = missing
            .iter()
            .filter(|request| request.regions.is_empty())
            .cloned()
            .collect::<Vec<_>>();
        let cache = self.cache;
        let raster_identity = self.raster_identity.clone();
        std::thread::scope(|scope| -> Result<()> {
            // Keep the exact 150 dpi scanner, overlapping its existing cache fill with recognition.
            let raster = scope.spawn(move || {
                cached_rasters(cache, &raster_identity, pdf, &raster_requests)
            });
            for window in windows {
                let recognized = legal_pdf_core::PdfOcrProvider::extract_pages(
                    self.runtime.as_mut().expect("OCR runtime initialized"),
                    pdf,
                    window,
                )
                .map_err(|error| error.failure(FailureKind::OcrRuntime))?;
                for page in recognized {
                    let Some(key) = keys.remove(&page.page_index) else {
                        return Err(Error::Message(
                            "OCR returned an unexpected or repeated page".to_owned(),
                        ));
                    };
                    if self.cache.is_enabled() {
                        let encoded = encode_gzip_packed(
                            &CachedOcrPage {
                                key: key.clone(),
                                page: page.clone(),
                            },
                            "ocr page cache",
                        )?;
                        let put = self.cache.put(CacheKind::OcrPage, &key, &encoded);
                        if self.require_cache_write {
                            put.map_err(Error::Message)?;
                        }
                    }
                    results.push(page);
                }
                report(results.len());
            }
            raster
                .join()
                .map_err(|_| Error::Message("raster scan worker panicked".to_owned()))?;
            Ok(())
        })?;
        if !keys.is_empty() {
            return Err(Error::Message(
                "OCR did not return every requested page".to_owned(),
            ));
        }
        results.sort_by_key(|page| page.page_index);
        Ok(results)
    }

    /// A region read again, through the recognition cache as a page reading is: the same OCR code
    /// and provider read the same region of the same page the same way.
    fn read_region(
        &mut self,
        pdf: &[u8],
        page_index: usize,
        region: [f64; 4],
        scale: f64,
    ) -> Result<Vec<legal_pdf_core::OcrLine>> {
        let key = serialization_sha256(&(
            "region-v1",
            &self.cache_identity,
            page_index,
            region.map(|value| (value * 100.0).round() as i64),
            (scale * 100.0).round() as i64,
        ));
        if let Some(cached) = self
            .cache
            .get(CacheKind::OcrRegion, &key)
            .and_then(|bytes| decode_gzip_packed::<CachedRegion>(&bytes, "ocr region cache").ok())
            .filter(|cached| cached.key == key)
        {
            return Ok(cached.lines);
        }
        self.runtime()?;
        let scaled = (scale * 100.0).round() as i64;
        if self
            .region_render
            .as_ref()
            .is_none_or(|(page, at, _)| (*page, *at) != (page_index, scaled))
        {
            self.region_render = legal_pdf_ocr::render_gray_page(pdf, page_index, scale * 72.0)
                .map(|render| (page_index, scaled, render));
        }
        let Some((_, _, render)) = &self.region_render else {
            return Ok(Vec::new());
        };
        let lines = self
            .runtime
            .as_mut()
            .expect("OCR runtime initialized")
            .read_rendered_region(render, region, scale)
            .map_err(|error| error.failure(FailureKind::OcrRuntime))?;
        if self.cache.is_enabled() {
            let encoded = encode_gzip_packed(
                &CachedRegion {
                    key: key.clone(),
                    lines: lines.clone(),
                },
                "ocr region cache",
            )?;
            let put = self.cache.put(CacheKind::OcrRegion, &key, &encoded);
            if self.require_cache_write {
                put.map_err(Error::Message)?;
            }
        }
        Ok(lines)
    }

    fn separators(
        &mut self,
        pdf: &[u8],
        requests: &[legal_pdf_core::OcrPageRequest],
    ) -> Vec<Option<f64>> {
        profile::measure("extract.raster_separators", || {
            let found = cached_rasters(self.cache, &self.raster_identity, pdf, requests);
            requests
                .iter()
                .zip(found)
                .map(|(request, cached)| {
                    let separator = cached.reading.separator;
                    self.rasters.insert(request.page_index, cached.reading);
                    separator
                })
                .collect()
        })
    }
}

#[doc(hidden)]
#[derive(Serialize, Deserialize)]
pub struct CachedExtraction<T = ExtractedPdf> {
    pub schema_version: String,
    pub source_sha256: String,
    pub extraction: T,
}

fn validate_output_size(document: &PdfDocument, request: &PdfRequest) -> Result<()> {
    match request.max_output_bytes {
        Some(limit) if document.structure().query_text().len() > limit => {
            Err(Error::Message("PDF document text exceeds the read limit".to_owned()))
        }
        _ => Ok(()),
    }
}

fn document_identity() -> &'static Value {
    static IDENTITY: OnceLock<Value> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        let mut identity = json!({
            "parse_version": legal_pdf_structure::STRUCTURE_VERSION,
            "extraction_schema": EXTRACTION_CACHE_SCHEMA,
            "structure_version": legal_structure::ENGINE_VERSION,
        });
        // TEMP (remove before landing): a reading made with LEGALPDF_LEVERS set is cached apart from every other, under
        // what it is set to; unset, the key is the one it was.
        if let Ok(levers) = std::env::var("LEGALPDF_LEVERS") {
            identity["levers"] = json!(levers);
        }
        identity
    })
}

fn cache_key(
    source_hash: &str,
    identity: &Value,
    ocr_provider: Option<(&str, &str)>,
    ocr_pages: Option<&[usize]>,
    content_pages: Option<&[usize]>,
    target_locators: Option<&[String]>,
    target_instrument: Option<&str>,
    semantic_profile: Option<DetectionProfile>,
    doc_identity: Option<&str>,
) -> String {
    let mut value = json!({
        "source_sha256": source_hash,
        "schema_version": SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "engine_code": identity,
        "ocr_provider": ocr_provider.map(|provider| provider.0),
        "ocr_provider_identity": ocr_provider.map(|provider| provider.1),
        "ocr_source_sha256": ocr_provider
            .filter(|provider| provider.0 != "supplied")
            .map(|_| RECOGNITION_CODE),
        "ocr_pages": ocr_pages,
        "content_pages": content_pages,
        "profile": semantic_profile,
    });
    if let Some(locators) = target_locators {
        value["target_locators"] = json!(locators);
    }
    if let Some(instrument) = target_instrument {
        value["target_instrument"] = json!(instrument);
    }
    // A request naming DOC: its stages and the modes it reads in. One naming none keeps the key it had.
    if let Some(identity) = doc_identity {
        value["structure_provider"] = json!({ "doc": identity, "modes": DOC_PROMOTED });
    }
    serialization_sha256(&value)
}

/// The modes ("born-digital", or "recognized" where recognition read a page) whose census promoted DOC, the structure
/// stage's tier 1, over tier 0.
const DOC_PROMOTED: &[&str] = &["born-digital", "recognized"];

/// What a request's DOC is keyed by: its pure-Rust bundle (`doc.safetensors`), hashed once per process.
#[cfg(feature = "doc")]
fn doc_identity(doc: &DocOptions) -> Result<String> {
    let path = if doc.model_pack.is_file() {
        doc.model_pack.clone()
    } else {
        doc.model_pack.join("doc.safetensors")
    };
    legal_pdf_core::provider_asset_sha256(&path)
}

/// DOC's stages loaded once for every parse that reads with them, by their bundle path: an app's parse reads one
/// document at a time, on every core.
#[cfg(feature = "doc")]
fn loaded_doc(doc: &DocOptions) -> Result<std::sync::Arc<Doc>> {
    type Loaded = Vec<(PathBuf, std::sync::Arc<Doc>)>;
    static LOADED: std::sync::Mutex<Loaded> = std::sync::Mutex::new(Vec::new());
    let mut loaded = LOADED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, reader)) = loaded.iter().find(|(known, _)| *known == doc.model_pack) {
        return Ok(std::sync::Arc::clone(reader));
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);
    let reader = std::sync::Arc::new(
        Doc::load(&doc.model_pack, None, false, threads)
            .map_err(|error| Error::Message(error).failure(FailureKind::Parser))?,
    );
    loaded.push((doc.model_pack.clone(), std::sync::Arc::clone(&reader)));
    Ok(reader)
}

/// The extraction's structure, its moves DOC's where the request names `doc` and the PDF's mode is promoted, else tier 0's;
/// its dump entry written to `dump` where named (the structure gold's).
fn derive_extracted(
    extracted: &mut ExtractedPdf,
    source_hash: &str,
    semantic_profile: Option<DetectionProfile>,
    doc: Option<&DocOptions>,
    dump: Option<legal_pdf_structure::Keep<'_>>,
    pdf_bytes: Option<&[u8]>,
) -> Result<StructureOutput> {
    #[cfg(feature = "doc")]
    let doc = {
        let mode = if extracted.pages.iter().any(|page| page.source != "native") {
            "recognized"
        } else {
            "born-digital"
        };
        doc.filter(|_| DOC_PROMOTED.contains(&mode))
            .map(loaded_doc)
            .transpose()?
    };
    #[cfg(not(feature = "doc"))]
    let doc: Option<std::sync::Arc<legal_pdf_structure::Doc>> = {
        let _ = doc;
        None
    };
    let mut derived = legal_pdf_structure::derive_with_pdf(
        &mut extracted.pages,
        &extracted.separators,
        &extracted.outline,
        StructureIdentity {
            source_sha256: source_hash.to_owned(),
            profile: semantic_profile,
            page_labels: extracted.metadata.embedded_page_labels.clone(),
        },
        std::env::var_os("LEGALPDF_DECISION_TRACE")
            .map(PathBuf::from)
            .as_deref(),
        doc.as_deref(),
        dump,
        pdf_bytes,
    )?;
    extracted.diagnostics.append(&mut derived.diagnostics);
    Ok(derived)
}

/// Recognized pages made ready for the readers: the strokes each recognized page's image shows,
/// as rule regions, the words a rule underlines, each measured line's ink, stroke weight and
/// capital height, and its words' stroke weights.
fn finish_recognition(
    pages: &mut [legal_pdf_core::model::Page],
    rasters: BTreeMap<usize, legal_pdf_core::RasterReading>,
) {
    for (page_index, reading) in rasters {
        let Some(page) = pages.get_mut(page_index) else {
            continue;
        };
        if page.lines.len() == reading.weights.len() {
            for (slot, line) in page.lines.iter_mut().enumerate() {
                line.weight = reading.weights[slot];
                line.ink = reading.inks.get(slot).copied().unwrap_or(0.0);
                line.cap_height = reading.cap_heights.get(slot).copied().unwrap_or(0.0);
                if let Some(weights) = reading
                    .word_weights
                    .get(slot)
                    .filter(|weights| weights.len() == line.words.len())
                {
                    for (word, weight) in line.words.iter_mut().zip(weights) {
                        word.weight = *weight;
                    }
                }
            }
        }
        let number = page.number;
        page.regions
            .extend(reading.strokes.into_iter().enumerate().map(|(n, bbox)| {
                let id = format!("p{number:04}-stroke{:04}", n + 1);
                legal_pdf_core::model::Region {
                    id,
                    page_index,
                    kind: "rule".to_owned(),
                    line_ids: Vec::new(),
                    bbox,
                    reading_order: 0,
                }
            }));
    }
    for page in pages {
        legal_pdf_extraction_processor::mark_rule_underlines(page);
    }
}

/// A recognized extraction's structure, projected as the document consumers read, over the pages as the structure
/// stage left them: its source fragments and line labels name those lines (a transcript's line number split off its line).
#[doc(hidden)]
pub fn derive_document(
    extracted: ExtractedPdf,
    source_hash: &str,
    key: &str,
    semantic_profile: Option<DetectionProfile>,
    doc: Option<&DocOptions>,
    dump: Option<legal_pdf_structure::Keep<'_>>,
) -> Result<PdfDocument> {
    derive_document_with_pdf(extracted, source_hash, key, semantic_profile, doc, dump, None)
}

fn derive_document_with_pdf(
    mut extracted: ExtractedPdf,
    source_hash: &str,
    key: &str,
    semantic_profile: Option<DetectionProfile>,
    doc: Option<&DocOptions>,
    dump: Option<legal_pdf_structure::Keep<'_>>,
    pdf_bytes: Option<&[u8]>,
) -> Result<PdfDocument> {
    let derived = profile::measure("derive_document", || {
        derive_extracted(
            &mut extracted,
            source_hash,
            semantic_profile,
            doc,
            dump,
            pdf_bytes,
        )
    })?;
    let document_status = if extracted.diagnostics.is_empty() {
        PdfStatus::Ready
    } else {
        PdfStatus::Degraded
    };
    let qualities = extracted
        .pages
        .iter()
        .map(|page| page.text_quality)
        .collect();
    Ok(profile::measure("project_document", || {
        PdfDocument::from_parts(
            source_hash,
            key,
            document_status,
            extracted.metadata,
            extracted.outline,
            qualities,
            extracted.pages,
            derived.authority_text_units,
            derived.structure_graph,
        )
    }))
}

/// A cached extraction through the structure stage, as a parse reads it, checked: the pages as the stage left them and the
/// structure, its revision taken, with the extraction's diagnostics.
#[doc(hidden)]
pub fn corpus_structure(
    source_hash: &str,
    mut extracted: ExtractedPdf,
) -> Result<(ExtractedPdf, DocumentStructure)> {
    let mut derived = derive_extracted(&mut extracted, source_hash, None, None, None, None)?;
    derived.structure_graph.refresh_revision()?;
    Ok((extracted, derived.structure_graph))
}

fn cached_document(cache: &dyn ParseCache, key: &str, source_hash: &str) -> Option<PdfDocument> {
    let bytes = cache.get(CacheKind::Document, key)?;
    let cached = profile::measure("document_cache_read_decode", || {
        decode_gzip_packed::<PdfDocument>(&bytes, "document cache").ok()
    });
    let current = |cached: &PdfDocument| {
        let (structure, summary) = (cached.structure(), cached.summary());
        structure.schema_version.as_ref() == DOCUMENT_STRUCTURE_SCHEMA
            && summary.sha256 == source_hash
            && summary.parser_version == PARSER_VERSION
    };
    let Some(cached) = cached.filter(current) else {
        cache.remove(CacheKind::Document, key);
        return None;
    };
    Some(cached)
}

/// The PDF's document using filesystem caching when `fs-cache` is enabled, or `NoopCache` otherwise.
pub(crate) fn parse_pdf(
    bytes: Option<&[u8]>,
    options: &PdfRequest,
    progress: RecognitionProgress<'_>,
    require_cache_write: bool,
) -> Result<Option<PdfDocument>> {
    #[cfg(feature = "fs-cache")]
    {
        let cache_root = options.cache_dir.clone().unwrap_or_else(default_cache_dir);
        let cache = FsCache::new(cache_root, options.ocr_cache_dir.clone());
        parse_pdf_with_cache(bytes, options, &cache, progress, require_cache_write)
    }
    #[cfg(not(feature = "fs-cache"))]
    {
        let _ = require_cache_write;
        parse_pdf_with_cache(bytes, options, &NoopCache, progress, false)
    }
}

/// The PDF's document as `options` asks for it over an explicit `ParseCache` port.
pub(crate) fn parse_pdf_with_cache(
    bytes: Option<&[u8]>,
    options: &PdfRequest,
    cache: &dyn ParseCache,
    progress: RecognitionProgress<'_>,
    require_cache_write: bool,
) -> Result<Option<PdfDocument>> {
    #[cfg(feature = "ocr")]
    let provider_named = options.ocr.is_some();
    #[cfg(not(feature = "ocr"))]
    let provider_named = false;
    if options.supplied_ocr.is_some() && (provider_named || options.cache_key.is_some()) {
        return Err(Error::Message(
            "Supplied OCR cannot be combined with a provider or cache key".into(),
        ));
    }
    let Some(mut document) =
        parsed_pdf(bytes, options, cache, progress, require_cache_write)?
    else {
        return Ok(None);
    };
    if options
        .ocr_pages
        .as_ref()
        .is_some_and(|pages| pages.iter().any(|page| *page >= document.page_count()))
    {
        return Err(Error::Message(
            "document request pages contains a page beyond the source PDF".to_owned(),
        ));
    }
    if options
        .content_pages
        .as_ref()
        .is_some_and(|pages| pages.iter().any(|page| *page >= document.page_count()))
    {
        return Err(Error::Message(
            "document request contentPages contains a page beyond the source PDF".to_owned(),
        ));
    }
    let structure = document.structure_mut();
    if let Some(id) = &options.id {
        structure.document_id = id.to_owned();
    }
    structure.url = options.url.clone();
    Ok(Some(document))
}

#[cfg(feature = "fs-cache")]
fn oracle_text(extracted: &mut ExtractedPdf, source_hash: &str) {
    if !legal_structure_model::lever("oracle-text") {
        return;
    }
    let Some(store) = std::env::var_os("LEGALPDF_ORACLE_STORE").map(PathBuf::from) else {
        return;
    };
    fn golds(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                golds(&path, found);
            } else if path.file_name().is_some_and(|name| name == "gold.json.gz") {
                found.push(path);
            }
        }
    }
    let mut found = Vec::new();
    golds(&store.join(source_hash).join("structure"), &mut found);
    found.sort();
    let Some(path) = found.last() else { return };
    let Ok(gold) = legal_pdf_core::read_gzip_json::<Value>(path) else {
        return;
    };
    let texts: BTreeMap<String, (String, i64, [f64; 4])> = gold["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|line| {
            let id = line["id"].as_str()?;
            let text = line["corrected"]
                .as_str()
                .filter(|text| !text.trim().is_empty())
                .or_else(|| line["text"].as_str())?;
            let page = line["page"].as_i64()?;
            let bbox = line["bbox"]
                .as_array()
                .filter(|b| b.len() == 4)
                .map(|b| [0, 1, 2, 3].map(|k| b[k].as_f64().unwrap_or(0.0)))?;
            Some((id.to_owned(), (text.to_owned(), page, bbox)))
        })
        .collect();
    let overlap = |a: [f64; 4], b: [f64; 4]| {
        let (w, h) = (
            (a[2].min(b[2]) - a[0].max(b[0])).max(0.0),
            (a[3].min(b[3]) - a[1].max(b[1])).max(0.0),
        );
        let smaller = ((a[2] - a[0]) * (a[3] - a[1])).min((b[2] - b[0]) * (b[3] - b[1]));
        if smaller > 0.0 {
            w * h / smaller
        } else {
            0.0
        }
    };
    let (mut replaced, mut refused) = (0usize, 0usize);
    let seen: std::collections::HashSet<String> = extracted
        .pages
        .iter()
        .flat_map(|page| page.lines.iter().map(|line| line.id.clone()))
        .collect();
    let unmatched = texts.keys().filter(|id| !seen.contains(*id)).count();
    for line in extracted
        .pages
        .iter_mut()
        .flat_map(|page| page.lines.iter_mut())
    {
        let Some((text, page, bbox)) = texts.get(&line.id).filter(|(text, ..)| *text != line.text)
        else {
            continue;
        };
        if *page != line.page_index as i64 + 1 || overlap(*bbox, line.bbox) < 0.5 {
            refused += 1;
            continue;
        }
        replaced += 1;
        line.text = text.clone();
        if let Some(mut span) = line.spans.first().cloned() {
            span.text = text.clone();
            span.bbox = line.bbox;
            line.spans = vec![span];
        }
        if let Some(template) = line.words.first().cloned() {
            let characters: Vec<char> = text.chars().collect();
            let [x0, y0, x1, y1] = line.bbox;
            let share = if characters.is_empty() {
                0.0
            } else {
                (x1 - x0) / characters.len() as f64
            };
            let mut words = Vec::new();
            let mut at = 0;
            while at < characters.len() {
                if characters[at].is_whitespace() {
                    at += 1;
                    continue;
                }
                let mut end = at;
                while end < characters.len() && !characters[end].is_whitespace() {
                    end += 1;
                }
                let mut word = template.clone();
                word.id = format!("{}-w{}", line.id, words.len());
                word.text = characters[at..end].iter().collect();
                word.bbox = [x0 + share * at as f64, y0, x0 + share * end as f64, y1];
                word.start = at;
                word.end = end;
                words.push(word);
                at = end;
            }
            line.words = words;
        }
    }
    eprintln!(
        "ORACLE {source_hash} replaced {replaced} refused {refused} gold-unmatched {unmatched} of {}",
        texts.len()
    );
}

#[cfg(not(feature = "fs-cache"))]
fn oracle_text(_extracted: &mut ExtractedPdf, _source_hash: &str) {}

fn parsed_pdf(
    bytes: Option<&[u8]>,
    options: &PdfRequest,
    cache: &dyn ParseCache,
    progress: RecognitionProgress<'_>,
    require_cache_write: bool,
) -> Result<Option<PdfDocument>> {
    let source_hash = source_hash(bytes, options)?;
    if let Some(key) = options.cache_key.as_deref() {
        let cached = cached_document(cache, key, &source_hash);
        if let Some(document) = &cached {
            validate_output_size(document, options)?;
        }
        return Ok(cached);
    }
    // Compute lightweight cache keys first and probe document cache before preparing any OCR/DOC runtimes.
    let (key, prepared, ocr_identity) = reading_identity(&source_hash, options)?;
    if let Some(cached) = cached_document(cache, &key, &source_hash) {
        validate_output_size(&cached, options)?;
        return Ok(Some(cached));
    }
    let Some(bytes) = bytes else {
        return Ok(None);
    };
    let providers = Providers {
        #[cfg(feature = "ocr")]
        ocr_identity,
        #[cfg(feature = "ocr")]
        ocr: None,
    };
    #[cfg(not(feature = "ocr"))]
    let _ = ocr_identity;
    let mut extracted = recognized_extraction_with_cache(
        bytes,
        &source_hash,
        options,
        cache,
        providers,
        progress,
        require_cache_write,
        &prepared,
    )?;
    oracle_text(&mut extracted, &source_hash);
    if let Some(cp) = options.content_pages.as_deref() {
        for page in &mut extracted.pages {
            if cp.binary_search(&page.index).is_err() {
                page.lines.clear();
                page.regions.clear();
                page.printed_label = None;
                page.printed_label_line_id = None;
            }
        }
        for (idx, sep) in extracted.separators.iter_mut().enumerate() {
            if cp.binary_search(&idx).is_err() {
                *sep = None;
            }
        }
        extracted
            .diagnostics
            .retain(|d| d.page_index.is_none_or(|idx| cp.binary_search(&idx).is_ok()));
        extracted
            .image_regions
            .retain(|idx, _| cp.binary_search(idx).is_ok());
        extracted
            .metadata
            .pages_needing_ocr
            .retain(|idx| cp.binary_search(idx).is_ok());
        extracted
            .metadata
            .ocr_routed_pages
            .retain(|idx| cp.binary_search(idx).is_ok());
        extracted
            .metadata
            .scanned_pages
            .retain(|idx| cp.binary_search(idx).is_ok());
        extracted
            .outline
            .retain(|entry| cp.binary_search(&entry.page_index).is_ok());
    }
    let parsed = derive_document_with_pdf(
        extracted,
        &source_hash,
        &key,
        options.profile,
        options.doc_options(),
        None,
        Some(bytes),
    )?;
    validate_output_size(&parsed, options)?;
    if cache.is_enabled() {
        let encoded = profile::measure("document_cache_encode", || {
            encode_gzip_packed(&parsed, "document cache")
        })?;
        let put = profile::measure("document_cache_write", || {
            cache.put(CacheKind::Document, &key, &encoded)
        });
        if require_cache_write {
            put.map_err(Error::Message)?;
        }
    }
    // The parse's phases, written once it is read and kept.
    profile::tallied();
    Ok(Some(parsed))
}

/// Computes cache keys from request options and cached asset hashes without opening runtimes or weights.
fn reading_identity(
    source_hash: &str,
    options: &PdfRequest,
) -> Result<(String, String, Option<(String, String)>)> {
    #[cfg(feature = "ocr")]
    let ocr_identity = options
        .ocr
        .as_ref()
        .map(|ocr| {
            OcrProvider::cache_identity(ocr)
                .map(|identity| ("indra".to_owned(), identity))
                .map_err(|error| error.failure(FailureKind::OcrRuntime))
        })
        .transpose()?;
    #[cfg(not(feature = "ocr"))]
    let ocr_identity: Option<(String, String)> = None;
    let ocr_identity = match &options.supplied_ocr {
        Some(supplied) => Some(("supplied".to_owned(), supplied.identity(source_hash)?)),
        None => ocr_identity,
    };
    #[cfg(feature = "doc")]
    let doc = options.doc.as_ref().map(doc_identity).transpose()?;
    #[cfg(not(feature = "doc"))]
    let doc: Option<String> = None;
    let ocr_pair = ocr_identity
        .as_ref()
        .map(|provider| (provider.0.as_str(), provider.1.as_str()));
    let key = cache_key(
        source_hash,
        document_identity(),
        ocr_pair,
        options.ocr_pages.as_deref(),
        options.content_pages.as_deref(),
        options.target_locators.as_deref(),
        options.target_instrument.as_deref(),
        options.profile,
        doc.as_deref(),
    );
    let prepared = prepared_identity(
        ocr_pair,
        options.ocr_pages.as_deref(),
        options.content_pages.as_deref(),
        options.target_locators.as_deref(),
        options.target_instrument.as_deref(),
    );
    Ok((key, prepared, ocr_identity))
}

/// The pages a PDF's recognition would read, by index from 0: those its extraction (cached) finds no text layer reads
/// well, as a parse with no recognizer leaves them, its structure not read.
pub fn pages_needing_ocr(bytes: &[u8], options: &PdfRequest) -> Result<Vec<usize>> {
    let source_hash = source_hash(Some(bytes), options)?;
    let providers = Providers {
        #[cfg(feature = "ocr")]
        ocr_identity: None,
        #[cfg(feature = "ocr")]
        ocr: None,
    };
    let prepared = prepared_identity(
        None,
        options.ocr_pages.as_deref(),
        options.content_pages.as_deref(),
        options.target_locators.as_deref(),
        options.target_instrument.as_deref(),
    );
    #[cfg(feature = "fs-cache")]
    {
        let cache_root = options.cache_dir.clone().unwrap_or_else(default_cache_dir);
        let cache = FsCache::new(cache_root, options.ocr_cache_dir.clone());
        Ok(recognized_extraction_with_cache(
            bytes,
            &source_hash,
            options,
            &cache,
            providers,
            None,
            false,
            &prepared,
        )?
        .metadata
        .pages_needing_ocr)
    }
    #[cfg(not(feature = "fs-cache"))]
    {
        Ok(recognized_extraction_with_cache(
            bytes,
            &source_hash,
            options,
            &NoopCache,
            providers,
            None,
            false,
            &prepared,
        )?
        .metadata
        .pages_needing_ocr)
    }
}

/// The cache key a PDF's reading is kept under: of `bytes` where given (they must be the source expected), else of
/// the source expected.
pub fn pdf_cache_key(bytes: Option<&[u8]>, options: &PdfRequest) -> Result<String> {
    Ok(reading_identity(&source_hash(bytes, options)?, options)?.0)
}

/// Where a PDF's finished extraction is kept: under the identity of what made it, by the PDF, packed
/// (`encode_gzip_packed`).
#[doc(hidden)]
pub fn prepared_path(root: &Path, identity: &str, source_hash: &str) -> PathBuf {
    root.join(identity).join(format!("{source_hash}.pack.gz"))
}

/// A finished extraction kept at `path`, read back (and its time touched, for the cache's pruning), where it is whole.
#[doc(hidden)]
#[cfg(feature = "fs-cache")]
pub fn kept_extraction(path: &Path) -> Option<ExtractedPdf> {
    let kept = profile::measure("extraction_cache_read", || {
        legal_pdf_core::read_gzip_packed::<ExtractedPdf>(path).ok()
    })
    .filter(|kept| !kept.pages.is_empty() && kept.pages.len() == kept.separators.len())?;
    legal_pdf_core::touch_cache(path);
    Some(kept)
}

#[doc(hidden)]
#[cfg(not(feature = "fs-cache"))]
pub fn kept_extraction(_path: &Path) -> Option<ExtractedPdf> {
    None
}

/// What a finished extraction is kept under: the extraction's schema and the providers that made it.
fn prepared_identity(
    ocr: Option<(&str, &str)>,
    ocr_pages: Option<&[usize]>,
    content_pages: Option<&[usize]>,
    target_locators: Option<&[String]>,
    target_instrument: Option<&str>,
) -> String {
    let identity = if content_pages.is_some() || target_locators.is_some() || target_instrument.is_some() {
        serialization_sha256(&(
            "legalpdf.prepared.v1",
            EXTRACTION_CACHE_SCHEMA,
            ocr,
            ocr_pages,
            content_pages,
            target_locators,
            target_instrument,
        ))
    } else {
        serialization_sha256(&("legalpdf.prepared.v1", EXTRACTION_CACHE_SCHEMA, ocr, ocr_pages))
    };
    identity[..16.min(identity.len())].to_owned()
}

/// The source's SHA-256: of its bytes, a PDF's, where given, which must be the source expected; else the source
/// expected.
fn source_hash(bytes: Option<&[u8]>, options: &PdfRequest) -> Result<String> {
    let Some(bytes) = bytes else {
        return options.expected_source_sha256.clone().ok_or_else(|| {
            Error::Message("PDF cache lookup requires expected_source_sha256".to_owned())
        });
    };
    if bytes.is_empty()
        || bytes.len() > 100 * 1024 * 1024
        || !bytes[..bytes.len().min(1024)]
            .windows(5)
            .any(|window| window == b"%PDF-")
    {
        return Err(Error::Message("PDF source bytes are invalid".to_owned())
            .failure(FailureKind::Corrupt));
    }
    let actual = profile::measure("source_sha256", || {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    });
    if options
        .expected_source_sha256
        .as_deref()
        .is_some_and(|expected| expected != actual)
    {
        return Err(
            Error::Message("PDF source changed after preparation began".to_owned())
                .failure(FailureKind::SourceChanged),
        );
    }
    Ok(actual)
}

/// The providers a parse reads its pages with: its recognizer and the identity its readings are cached under.
#[doc(hidden)]
pub struct Providers {
    #[cfg(feature = "ocr")]
    pub ocr_identity: Option<(String, String)>,
    #[cfg(feature = "ocr")]
    pub ocr: Option<PreparedOcrProvider>,
}

/// A PDF's pages as the structure stage receives them, over an explicit `ParseCache` port.
#[doc(hidden)]
pub fn recognized_extraction_with_cache(
    bytes: &[u8],
    source_hash: &str,
    options: &PdfRequest,
    cache: &dyn ParseCache,
    #[cfg_attr(not(feature = "ocr"), allow(unused_variables, unused_mut))] mut providers: Providers,
    #[cfg_attr(not(feature = "ocr"), allow(unused_variables))] progress: RecognitionProgress<'_>,
    require_cache_write: bool,
    prepared: &str,
) -> Result<ExtractedPdf> {
    let extraction_key = format!("{prepared}/{source_hash}");
    if let Some(cached) = cache
        .get(CacheKind::Extraction, &extraction_key)
        .and_then(|bytes| {
            profile::measure("extraction_cache_read", || {
                decode_gzip_packed::<ExtractedPdf>(&bytes, "extraction cache").ok()
            })
        })
        .filter(|kept| !kept.pages.is_empty() && kept.pages.len() == kept.separators.len())
    {
        return Ok(cached);
    }

    #[cfg(feature = "ocr")]
    let mut ocr_provider = {
        let identity = providers
            .ocr_identity
            .as_ref()
            .map(|provider| (provider.0.as_str(), provider.1.as_str()));
        let recognition_key = serialization_sha256(&(
            "legalpdf.recognition-cache.v1",
            source_hash,
            RECOGNITION_CODE,
            identity,
        ));
        let raster_key =
            serialization_sha256(&("legalpdf.raster-cache.v1", source_hash, RASTER_VERSION));
        options.ocr.as_ref().map(|ocr_opts| DeferredOcrProvider {
            options: ocr_opts,
            prepared: providers.ocr.take(),
            runtime: None,
            cache,
            require_cache_write,
            cache_identity: recognition_key,
            raster_identity: raster_key,
            region_render: None,
            progress,
            rasters: BTreeMap::new(),
        })
    };
    #[cfg(feature = "ocr")]
    let selected_ocr = ocr_provider
        .as_mut()
        .map(|provider| provider as &mut dyn legal_pdf_core::PdfOcrProvider);
    #[cfg(not(feature = "ocr"))]
    let selected_ocr = None;
    let mut supplied = options.supplied_ocr.as_ref();
    let selected_ocr = match supplied.as_mut() {
        Some(provider) => Some(provider as &mut dyn legal_pdf_core::PdfOcrProvider),
        None => selected_ocr,
    };

    let mut extracted = profile::measure("extract_pdf", || {
        extract_pdf_pages(
            bytes,
            options.content_pages.as_deref(),
            options.target_locators.as_deref(),
            options.target_instrument.as_deref(),
        )
    })?;
    recognize_pdf(
        bytes,
        &mut extracted,
        selected_ocr,
        options.ocr_pages.as_deref(),
    )?;
    #[cfg(feature = "ocr")]
    let rasters = ocr_provider
        .as_mut()
        .map(|provider| std::mem::take(&mut provider.rasters))
        .unwrap_or_default();
    #[cfg(not(feature = "ocr"))]
    let rasters = BTreeMap::new();
    let used_ocr = !rasters.is_empty();
    finish_recognition(&mut extracted.pages, rasters);

    if cache.is_enabled() && (used_ocr || require_cache_write) {
        let encoded = profile::measure("extraction_cache_encode", || {
            encode_gzip_packed(&extracted, "extraction cache")
        })?;
        let put = profile::measure("extraction_cache_write", || {
            cache.put(CacheKind::Extraction, &extraction_key, &encoded)
        });
        if require_cache_write {
            put.map_err(Error::Message)?;
        }
    }
    Ok(extracted)
}

/// Compatibility helper for `legal-pdf-gold` using a filesystem cache root.
#[doc(hidden)]
#[cfg_attr(not(feature = "fs-cache"), allow(unused_variables))]
pub fn recognized_extraction(
    bytes: &[u8],
    source_hash: &str,
    options: &PdfRequest,
    cache_root: Option<&Path>,
    providers: Providers,
    progress: RecognitionProgress<'_>,
    require_cache_write: bool,
    prepared: &str,
) -> Result<ExtractedPdf> {
    #[cfg(feature = "fs-cache")]
    if let Some(root) = cache_root {
        let cache = FsCache::new(root.to_owned(), options.ocr_cache_dir.clone());
        return recognized_extraction_with_cache(
            bytes,
            source_hash,
            options,
            &cache,
            providers,
            progress,
            require_cache_write,
            prepared,
        );
    }
    let _ = cache_root;
    recognized_extraction_with_cache(
        bytes,
        source_hash,
        options,
        &NoopCache,
        providers,
        progress,
        false,
        prepared,
    )
}
