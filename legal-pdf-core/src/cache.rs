use crate::{Error, Result};
use flate2::bufread::GzDecoder;
use flate2::{Compression, GzBuilder};
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::io::{Read, Write};

/// Logical cache buckets used by `parse_pdf_in_memory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheKind {
    Document,
    Extraction,
    OcrPage,
    OcrRegion,
    Raster,
}

/// Abstract byte-oriented cache port for PDF parsing, extraction, OCR, and rasters.
pub trait ParseCache: Send + Sync {
    fn is_enabled(&self) -> bool {
        true
    }
    fn get(&self, kind: CacheKind, key: &str) -> Option<Vec<u8>>;
    fn put(&self, kind: CacheKind, key: &str, bytes: &[u8]) -> std::result::Result<(), String>;
    fn remove(&self, _kind: CacheKind, _key: &str) {}
}

/// Zero-cost in-memory default cache that stores nothing and reads nothing.
pub struct NoopCache;

impl ParseCache for NoopCache {
    fn is_enabled(&self) -> bool {
        false
    }

    fn get(&self, _kind: CacheKind, _key: &str) -> Option<Vec<u8>> {
        None
    }

    fn put(&self, _kind: CacheKind, _key: &str, _bytes: &[u8]) -> std::result::Result<(), String> {
        Ok(())
    }
}

/// Serializes `value` as named MessagePack and compresses with fast gzip.
pub fn encode_gzip_packed<T: Serialize>(value: &T, label: &str) -> Result<Vec<u8>> {
    let packed = rmp_serde::to_vec_named(value)
        .map_err(|error| Error::Message(format!("{label}: {error}")))?;
    let mut out = Vec::with_capacity(packed.len() / 2);
    let mut gzip = GzBuilder::new().mtime(0).write(&mut out, Compression::fast());
    gzip.write_all(&packed)
        .map_err(|error| Error::Message(format!("{label}: {error}")))?;
    gzip.finish()
        .map_err(|error| Error::Message(format!("{label}: {error}")))?;
    Ok(out)
}

/// Decompresses fast-gzipped MessagePack bytes produced by `encode_gzip_packed`.
pub fn decode_gzip_packed<T: DeserializeOwned>(compressed: &[u8], label: &str) -> Result<T> {
    let mut packed = Vec::with_capacity(compressed.len() * 6);
    GzDecoder::new(compressed)
        .read_to_end(&mut packed)
        .map_err(|error| Error::Message(format!("{label}: {error}")))?;
    rmp_serde::from_slice(&packed)
        .map_err(|error| Error::Message(format!("{label}: {error}")))
}

#[cfg(feature = "fs-cache")]
mod fs_cache {
    use super::{CacheKind, ParseCache};
    use crate::storage::write_atomic_bytes;
    use std::fs::{self, File, FileTimes};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::SystemTime;

    const DEFAULT_PARSE_CACHE_MAX_BYTES: u64 = 1024 * 1024 * 1024;

    /// Returns the default platform-specific cache directory when callers do not supply one.
    pub fn default_cache_dir() -> PathBuf {
        if let Some(root) = std::env::var_os("OPEN_LEGAL_DATA_HOME").filter(|value| !value.is_empty()) {
            return PathBuf::from(root).join("apps/legalpdf/cache");
        }
        if cfg!(windows) {
            let base = std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            return base.join("OpenLegalData/apps/legalpdf/cache");
        }
        let base = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
            .unwrap_or_else(|| PathBuf::from("."));
        base.join("OpenLegalData/legalpdf")
    }

    pub fn default_cache_max_bytes() -> u64 {
        std::env::var("LEGALPDF_CACHE_MAX_BYTES")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_PARSE_CACHE_MAX_BYTES)
    }

    pub fn touch_cache(path: &Path) {
        if let Ok(file) = File::options().write(true).open(path) {
            let _ = file.set_times(FileTimes::new().set_modified(SystemTime::now()));
        }
    }

    fn prune_cache(directories: &[PathBuf], limit: u64) {
        let mut files = directories
            .iter()
            .flat_map(fs::read_dir)
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let metadata = entry.metadata().ok()?;
                metadata.is_file().then(|| {
                    (
                        metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                        metadata.len(),
                        entry.path(),
                    )
                })
            })
            .collect::<Vec<_>>();
        let mut total = files.iter().map(|(_, bytes, _)| bytes).sum::<u64>();
        if total <= limit {
            return;
        }
        files.sort_unstable_by_key(|(modified, _, _)| *modified);
        for (_, bytes, path) in files {
            if total <= limit {
                break;
            }
            if fs::remove_file(path).is_ok() {
                total = total.saturating_sub(bytes);
            }
        }
    }

    /// Filesystem-backed `ParseCache` using atomic writes and amortized LRU pruning.
    pub struct FsCache {
        parse_root: PathBuf,
        ocr_root: PathBuf,
        max_bytes: u64,
        writes: AtomicUsize,
    }

    impl FsCache {
        pub fn new(parse_root: PathBuf, ocr_root: Option<PathBuf>) -> Self {
            let resolved_ocr = ocr_root.unwrap_or_else(|| parse_root.join("ocr"));
            Self {
                parse_root,
                ocr_root: resolved_ocr,
                max_bytes: default_cache_max_bytes(),
                writes: AtomicUsize::new(0),
            }
        }

        fn path_for(&self, kind: CacheKind, key: &str) -> PathBuf {
            match kind {
                CacheKind::Document => self
                    .parse_root
                    .join("parse-v1")
                    .join("documents")
                    .join(format!("{key}.pack.gz")),
                CacheKind::Extraction => self.parse_root.join(format!("{key}.pack.gz")),
                CacheKind::OcrPage => self.ocr_root.join("recognition").join(format!("{key}.pack.gz")),
                CacheKind::OcrRegion => self
                    .ocr_root
                    .join("recognition")
                    .join(format!("region-{key}.pack.gz")),
                CacheKind::Raster => self.ocr_root.join("raster").join(format!("{key}.pack.gz")),
            }
        }

        fn maybe_prune(&self, extraction_key: &str) {
            if self.writes.fetch_add(1, Ordering::Relaxed) % 32 == 0 {
                prune_cache(&[self.parse_root.join("parse-v1").join("documents")], self.max_bytes);
                if let Some((prepared, _)) = extraction_key.split_once('/') {
                    prune_cache(&[self.parse_root.join(prepared)], self.max_bytes);
                }
                prune_cache(&[self.ocr_root.join("recognition")], self.max_bytes);
            }
        }
    }

    impl ParseCache for FsCache {
        fn get(&self, kind: CacheKind, key: &str) -> Option<Vec<u8>> {
            let path = self.path_for(kind, key);
            if !path.is_file() {
                return None;
            }
            let bytes = fs::read(&path).ok()?;
            touch_cache(&path);
            Some(bytes)
        }

        fn put(&self, kind: CacheKind, key: &str, bytes: &[u8]) -> std::result::Result<(), String> {
            let path = self.path_for(kind, key);
            write_atomic_bytes(&path, bytes).map_err(|error| error.to_string())?;
            if kind == CacheKind::Document {
                // `Document` puts amortize pruning across document/OCR buckets; callers pass plain key here.
                prune_if_needed(self);
            } else if kind == CacheKind::Extraction {
                self.maybe_prune(key);
            }
            Ok(())
        }

        fn remove(&self, kind: CacheKind, key: &str) {
            let path = self.path_for(kind, key);
            let _ = fs::remove_file(path);
        }
    }

    fn prune_if_needed(cache: &FsCache) {
        if cache.writes.fetch_add(1, Ordering::Relaxed) % 32 == 0 {
            prune_cache(&[cache.parse_root.join("parse-v1").join("documents")], cache.max_bytes);
            prune_cache(&[cache.ocr_root.join("recognition")], cache.max_bytes);
        }
    }
}

#[cfg(feature = "fs-cache")]
pub use fs_cache::{default_cache_dir, default_cache_max_bytes, touch_cache, FsCache};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Line, Page, Word};
    use crate::ocr_contract::RasterReading;

    #[test]
    fn noop_cache_returns_none_and_accepts_writes() {
        let cache = NoopCache;
        assert_eq!(cache.put(CacheKind::Document, "abc", b"payload"), Ok(()));
        assert!(cache.get(CacheKind::Document, "abc").is_none());
        cache.remove(CacheKind::Document, "abc");
    }

    #[test]
    fn gzip_packed_round_trips_raster_and_page_types() {
        let raster = RasterReading {
            separator: Some(540.5),
            strokes: vec![[72.0, 540.0, 300.0, 541.0]],
            weights: vec![0.42],
            inks: vec![0.18],
            cap_heights: vec![9.5],
            word_weights: vec![vec![0.4]],
        };
        let encoded_raster = encode_gzip_packed(&raster, "raster test").unwrap();
        let decoded_raster: RasterReading = decode_gzip_packed(&encoded_raster, "raster test").unwrap();
        assert_eq!(decoded_raster.separator, Some(540.5));
        assert_eq!(decoded_raster.strokes, raster.strokes);

        let page = Page {
            index: 0,
            number: 1,
            width: 612.0,
            height: 792.0,
            source: "native".to_owned(),
            text_quality: 1.0,
            lines: vec![Line {
                id: "p1-l1".to_owned(),
                page_index: 0,
                bbox: [72.0, 100.0, 200.0, 112.0],
                text: "Hello".to_owned(),
                words: vec![Word {
                    id: "p1-w1".to_owned(),
                    bbox: [72.0, 100.0, 110.0, 112.0],
                    text: "Hello".to_owned(),
                    start: 0,
                    end: 5,
                    underlined: false,
                    struck: false,
                    weight: 0.0,
                }],
                ..Line::default()
            }],
            ..Page::default()
        };
        let encoded_page = encode_gzip_packed(&page, "page test").unwrap();
        let decoded_page: Page = decode_gzip_packed(&encoded_page, "page test").unwrap();
        assert_eq!(decoded_page.lines.len(), 1);
        assert_eq!(decoded_page.lines[0].text, "Hello");
    }
}
