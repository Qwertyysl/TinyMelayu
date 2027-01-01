use anyhow::{Context, Result};
use nusatts_talk::{router, App, Ear, Gemma, Networks};
use std::sync::Arc;
use std::time::Duration;

const HELP: &str = "nusatts-talk [FOLDER] - the web page (target/site) with a language model and an ear, to talk with the voice

  LLM        the language model: a GGUF file of Gemma 4 E2B with Q4_0 layers (`nusatts-talk trim` makes a small one)
  LLM_NAME   how the page calls it [AI]
  LLM_IDLE   minutes without a question after which it leaves the memory, until the next one; 0: never [10]
  EAR        the folder with the speech recognition; without it one can only type
  TALK_KEY   the password that is asked of who talks. Set it whenever anyone but you can reach the port
  THREADS    for the language model [the number of CPU cores]
  PORT       on 127.0.0.1 [8090]

nusatts-talk trim IN.gguf KEEP OUT.gguf - cut a Gemma 4 E2B down to the words in KEEP, such as models/gemma-ms-en.keep

See docs/talk.md.";

fn number(name: &str, usual: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v.parse().with_context(|| format!("{name}={v} is not a number")),
        _ => Ok(usual),
    }
}

fn main() -> Result<()> {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "target/site".into());
    if arg.starts_with('-') {
        println!("{HELP}");
        return Ok(());
    }
    if arg == "trim" {
        let files: Vec<std::path::PathBuf> = std::env::args_os().skip(2).map(Into::into).collect();
        let [source, keep, target] = &files[..] else { anyhow::bail!("expected: nusatts-talk trim IN.gguf KEEP OUT.gguf") };
        let n = nusatts_llm::trim(source, &std::fs::read(keep).with_context(|| format!("cannot read {}", keep.display()))?, target)?;
        println!("{n} word pieces, {} MB", std::fs::metadata(target)?.len() / 1_000_000);
        return Ok(());
    }
    let var = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let threads = number("THREADS", std::thread::available_parallelism().map_or(1, |n| n.get()))?;
    let idle = Some(number("LLM_IDLE", 10)?).filter(|n| *n > 0).map(|n| Duration::from_secs(60 * n as u64));
    let mind = Gemma::open(var("LLM").context("LLM is not set (see nusatts-talk --help)")?.into(), threads, 4096, idle)?;
    let ear: Option<Arc<dyn Ear>> = match var("EAR") {
        Some(dir) => Some(Arc::new(Networks::open(dir.as_ref(), 2.min(threads))?)),
        None => None,
    };
    let (key, port) = (var("TALK_KEY"), number("PORT", 8090)?);
    let open = if key.is_none() { " (no password)" } else { "" };
    let app = App::new(arg.as_ref(), &var("LLM_NAME").unwrap_or_else(|| "AI".into()), key, mind, ear)?;
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", u16::try_from(port)?)).await.with_context(|| format!("port {port}"))?;
        println!("the page is at http://{}{open}", listener.local_addr()?);
        // conversations end at once when told to stop
        tokio::select! {
            r = axum::serve(listener, router(app)) => Ok(r?),
            _ = stop_signal() => Ok(()),
        }
    })
}

async fn stop_signal() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}
