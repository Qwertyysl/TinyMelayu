//! The files of the page. Only what was in the folder at the start is served, by exact name; the contents are read from disk each time, a little
//! at a time, so that the voice model does not lie in memory.
use anyhow::{Context, Result};
use axum::body::{Body, Bytes};
use axum::http::{header, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::task::{Context as Cx, Poll};

enum Content {
    Disk(PathBuf),
    Memory(Bytes),
}

pub(crate) struct Files(HashMap<String, Content>);

struct Reading(File, u64);

impl http_body::Body for Reading {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(mut self: Pin<&mut Self>, _: &mut Cx<'_>) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        if self.1 == 0 {
            return Poll::Ready(None);
        }
        let mut b = vec![0; self.1.min(1 << 16) as usize];
        // a file that became shorter is an error, which ends the connection
        Poll::Ready(Some(self.0.read_exact(&mut b).map(|_| {
            self.1 -= b.len() as u64;
            http_body::Frame::data(b.into())
        })))
    }

    fn size_hint(&self) -> http_body::SizeHint {
        http_body::SizeHint::with_exact(self.1)
    }
}

fn kind(name: &str) -> &'static str {
    match name.rsplit_once('.').map_or("", |(_, e)| e) {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript",
        "css" => "text/css",
        "json" => "application/json",
        "wasm" => "application/wasm",
        "woff2" => "font/woff2",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

impl Files {
    /// `llm` is added to what `site.json` tells the page.
    pub fn read(dir: &Path, llm: Value) -> Result<Self> {
        let mut all = HashMap::new();
        for f in std::fs::read_dir(dir).with_context(|| format!("no folder {} (scripts/build-site.sh makes the page)", dir.display()))? {
            let f = f?;
            if let (true, Ok(name)) = (f.file_type()?.is_file(), f.file_name().into_string()) {
                all.insert(format!("/{name}"), Content::Disk(f.path()));
            }
        }
        let mut site: Value = serde_json::from_slice(&std::fs::read(dir.join("site.json")).context("the page has no site.json")?)?;
        site["llm"] = llm;
        all.insert("/site.json".into(), Content::Memory(site.to_string().into()));
        Ok(Self(all))
    }

    pub fn answer(&self, method: &Method, path: &str) -> Response {
        let name = if path == "/" { "/index.html" } else { path };
        let Some(content) = self.0.get(name).filter(|_| matches!(*method, Method::GET | Method::HEAD)) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let (body, length) = match content {
            Content::Memory(b) => (Body::from(b.clone()), b.len() as u64),
            Content::Disk(p) => match File::open(p).and_then(|f| Ok((f.metadata()?.len(), f))) {
                Ok((n, f)) => (Body::new(Reading(f, n)), n),
                Err(_) => return StatusCode::NOT_FOUND.into_response(),
            },
        };
        let fixed = name.starts_with("/engine-") || name.starts_with("/model-"); // their names change with what is in them
        let headers = [
            (header::CONTENT_TYPE, kind(name).to_owned()),
            (header::CONTENT_LENGTH, length.to_string()),
            (header::CACHE_CONTROL, if fixed { "public, max-age=31536000, immutable" } else { "no-cache" }.to_owned()),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_owned()),
        ];
        (headers, if method == Method::HEAD { Body::empty() } else { body }).into_response()
    }
}
