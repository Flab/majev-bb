//! Minimal pure-Rust CPU inference example for a trained `majev-bb` checkpoint
//! exported to static-shape ONNX via `export_onnx.py`.
//!
//! Usage:
//!   cargo run --release -- <export_dir> "<text to classify>" [--tau 0.85]

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;
use tract_onnx::prelude::*;

#[derive(Debug, Deserialize)]
struct QuestionConfig {
    name: String,
    classes: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ExportConfig {
    max_length: usize,
    questions: Vec<QuestionConfig>,
}

#[derive(Debug, Serialize)]
struct HeadPrediction {
    predicted_class: String,
    confidence: f32,
    abstain: bool,
    temperature: f32,
    probabilities: BTreeMap<String, f32>,
}

#[derive(Debug, Serialize)]
struct InferenceOutput {
    latency_ms: f64,
    threshold_tau: f32,
    heads: BTreeMap<String, HeadPrediction>,
}

fn softmax_with_temperature(logits: &[f32], temperature: f32) -> Vec<f32> {
    let t = temperature.max(1e-6);
    let max_val = logits
        .iter()
        .map(|&v| v / t)
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| ((v / t) - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        anyhow::bail!(
            "Usage: {} <export_dir> <text> [--tau <threshold>]",
            args[0]
        );
    }

    let export_dir = Path::new(&args[1]);
    let text = &args[2];
    let mut tau: f32 = 0.85;
    if args.len() >= 5 && args[3] == "--tau" {
        tau = args[4].parse().context("invalid --tau float value")?;
    }

    let cfg: ExportConfig = serde_json::from_str(
        &fs::read_to_string(export_dir.join("config.json"))
            .context("failed to read config.json")?,
    )?;
    let temperatures: BTreeMap<String, f32> = serde_json::from_str(
        &fs::read_to_string(export_dir.join("temperatures.json"))
            .context("failed to read temperatures.json")?,
    )?;
    let tokenizer = Tokenizer::from_file(export_dir.join("tokenizer/tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer.json: {e}"))?;

    let seq_len = cfg.max_length;
    let model = tract_onnx::onnx()
        .model_for_path(export_dir.join("model.onnx"))
        .context("failed to load model.onnx")?
        .with_input_fact(0, i64::fact([1, seq_len]).into())?
        .with_input_fact(1, i64::fact([1, seq_len]).into())?
        .into_optimized()?
        .into_runnable()?;

    let t0 = Instant::now();
    let encoding = tokenizer
        .encode(text.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;

    let mut input_ids = vec![0_i64; seq_len];
    let mut attention_mask = vec![0_i64; seq_len];
    let n_tokens = encoding.get_ids().len().min(seq_len);
    for i in 0..n_tokens {
        input_ids[i] = encoding.get_ids()[i] as i64;
        attention_mask[i] = encoding.get_attention_mask()[i] as i64;
    }

    let ids_tensor: Tensor =
        tract_ndarray::Array2::from_shape_vec((1, seq_len), input_ids)?.into();
    let mask_tensor: Tensor =
        tract_ndarray::Array2::from_shape_vec((1, seq_len), attention_mask)?.into();

    let outputs = model.run(tvec!(ids_tensor.into(), mask_tensor.into()))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut heads = BTreeMap::new();
    for (idx, q) in cfg.questions.iter().enumerate() {
        let logits_view = outputs[idx].to_array_view::<f32>()?;
        let logits: Vec<f32> = logits_view.iter().copied().collect();
        let temp = *temperatures.get(&q.name).unwrap_or(&1.0);
        let probs = softmax_with_temperature(&logits, temp);

        let mut best_idx = 0usize;
        let mut best_prob = -1.0_f32;
        let mut prob_map = BTreeMap::new();
        for (c_idx, cls_name) in q.classes.iter().enumerate() {
            let p = *probs.get(c_idx).unwrap_or(&0.0);
            prob_map.insert(cls_name.clone(), p);
            if p > best_prob {
                best_prob = p;
                best_idx = c_idx;
            }
        }

        heads.insert(
            q.name.clone(),
            HeadPrediction {
                predicted_class: q.classes[best_idx].clone(),
                confidence: best_prob,
                abstain: best_prob < tau,
                temperature: temp,
                probabilities: prob_map,
            },
        );
    }

    let result = InferenceOutput {
        latency_ms: (elapsed_ms * 100.0).round() / 100.0,
        threshold_tau: tau,
        heads,
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
