//! Speech to text: a transducer, read greedily.
use crate::sound::{Mel, BINS};
use anyhow::{ensure, Context, Result};
use rten::{Model, RunOptions, ThreadPool, Value, ValueOrView};
use rten_tensor::prelude::*;
use rten_tensor::NdTensor;
use std::path::Path;
use std::sync::Arc;

pub struct Writer {
    encoder: Model,
    decoder: Model,
    joiner: Model,
    tokens: Vec<String>,
    mel: Mel,
    pool: Arc<ThreadPool>,
}

pub(crate) fn open(path: &Path) -> Result<Model> {
    Model::load_file(path).with_context(|| format!("loading {}", path.display()))
}

/// Runs a model on inputs in the order of the file and gives its first `N` outputs.
pub(crate) fn run<const N: usize>(m: &Model, pool: &Arc<ThreadPool>, inputs: Vec<ValueOrView>) -> Result<[Value; N]> {
    let inputs = m.input_ids().iter().copied().zip(inputs).collect();
    let mut out = [rten::NodeId::from_u32(0); N];
    ensure!(m.output_ids().len() >= N, "the model has too few outputs");
    out.copy_from_slice(&m.output_ids()[..N]);
    Ok(m.run_n(inputs, out, Some(RunOptions::default().with_thread_pool(Some(pool.clone()))))?)
}

impl Writer {
    pub fn open(dir: &Path, threads: usize) -> Result<Self> {
        let list = std::fs::read_to_string(dir.join("tokens.txt")).with_context(|| format!("no tokens.txt in {}", dir.display()))?;
        let mut tokens = vec![];
        for l in list.lines() {
            let (t, i) = l.rsplit_once([' ', '\t']).context("a line of tokens.txt without a number")?;
            ensure!(i.trim().parse() == Ok(tokens.len()), "tokens.txt is not in order");
            tokens.push(t.replace('▁', " "));
        }
        Ok(Self {
            encoder: open(&dir.join("encoder.int8.onnx"))?,
            decoder: open(&dir.join("decoder.int8.onnx"))?,
            joiner: open(&dir.join("joiner.int8.onnx"))?,
            tokens,
            mel: Mel::new(),
            pool: Arc::new(ThreadPool::with_num_threads(threads)),
        })
    }

    /// What is said in a piece of sound at 16 kHz; empty when nothing is.
    pub fn write(&self, samples: &[f32]) -> Result<String> {
        let x = self.mel.run(samples);
        let frames = x.len() / BINS;
        if frames < 9 {
            return Ok(String::new()); // shorter than the network's first layers reach
        }
        let x = NdTensor::from_data([1, frames, BINS], x);
        let n = NdTensor::from_data([1], vec![frames as i32]);
        let [sound] = run(&self.encoder, &self.pool, vec![x.view().into(), n.view().into()])?;
        let sound: NdTensor<f32, 3> = sound.try_into()?;
        let [_, steps, width] = sound.shape();
        let all = sound.to_vec();
        let (mut before, mut text) = ([-1i32, 0], String::new());
        let mut said = self.said(before)?;
        for frame in all.chunks_exact(width).take(steps) {
            let frame = NdTensor::from_data([1, width], frame.to_vec());
            let [score] = run(&self.joiner, &self.pool, vec![frame.view().into(), (&said).into()])?;
            let score: NdTensor<f32, 2> = score.try_into()?;
            let (best, _) = score.iter().enumerate().fold((0, f32::MIN), |a, (i, x)| if *x > a.1 { (i, *x) } else { a });
            if best != 0 && best != 2 {
                text += self.tokens.get(best).context("a token that tokens.txt does not have")?;
                before = [before[1], best as i32];
                said = self.said(before)?;
            }
        }
        Ok(text.trim().into())
    }

    fn said(&self, before: [i32; 2]) -> Result<Value> {
        let y = NdTensor::from_data([1, 2], before.to_vec());
        let [v] = run(&self.decoder, &self.pool, vec![y.view().into()])?;
        Ok(v)
    }
}
