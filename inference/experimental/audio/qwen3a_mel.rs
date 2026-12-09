//! Standalone Rust reference for Qwen3-ASR host-side log-mel preparation.
//!
//! Matches the experimental Python reference and llama.cpp's qwen3a contract:
//! mono 16 kHz PCM16 input, 400-sample FFT, 160-sample hop, reflection padding,
//! 128 Slaney mel bins, log10 compression, `(max-8)/4` normalization and
//! 800-frame inference windows. This is deliberately dependency-free so the
//! experiment measures the host algorithm without native-library ambiguity.

use std::env;
use std::f32::consts::PI;
use std::fs;
use std::time::Instant;

fn read_pcm16_mono_wav(path: &str) -> (Vec<f32>, u32) {
    let bytes = fs::read(path).expect("read wav");
    assert!(bytes.len() >= 44, "short wav");
    assert_eq!(&bytes[0..4], b"RIFF", "not riff");
    assert_eq!(&bytes[8..12], b"WAVE", "not wave");
    let mut offset = 12usize;
    let mut channels = 0u16;
    let mut rate = 0u32;
    let mut bits = 0u16;
    let mut data = &bytes[0..0];
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let start = offset + 8;
        let end = start + size;
        assert!(end <= bytes.len(), "truncated wav chunk");
        match id {
            b"fmt " => {
                channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
                rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
                bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
            }
            b"data" => data = &bytes[start..end],
            _ => {}
        }
        offset = end + (size & 1);
    }
    assert_eq!(channels, 1, "experimental preprocessor takes mono WAV input");
    assert_eq!(bits, 16, "experimental preprocessor takes PCM16 WAV input");
    assert!(!data.is_empty(), "missing wav data");
    let samples = data
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0)
        .collect();
    (samples, rate)
}

fn hz_to_mel(hz: f32) -> f32 {
    if hz < 1000.0 {
        hz * 3.0 / 200.0
    } else {
        15.0 + (hz / 1000.0).ln() / (6.4f32.ln() / 27.0)
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4f32.ln() / 27.0).exp()
    }
}

fn mel_filterbank(n_mel: usize, n_fft: usize, sample_rate: u32) -> Vec<Vec<f32>> {
    let bins = n_fft / 2 + 1;
    let low = hz_to_mel(0.0);
    let high = hz_to_mel(sample_rate as f32 / 2.0);
    let mut points = Vec::with_capacity(n_mel + 2);
    for index in 0..n_mel + 2 {
        points.push(mel_to_hz(low + (high - low) * index as f32 / (n_mel + 1) as f32));
    }
    let mut filters = vec![vec![0.0; bins]; n_mel];
    for mel in 0..n_mel {
        let left = points[mel];
        let center = points[mel + 1];
        let right = points[mel + 2];
        let enorm = 2.0 / (right - left).max(1e-30);
        for bin in 0..bins {
            let frequency = bin as f32 * sample_rate as f32 / n_fft as f32;
            let rising = (frequency - left) / (center - left).max(1e-30);
            let falling = (right - frequency) / (right - center).max(1e-30);
            filters[mel][bin] = rising.min(falling).max(0.0) * enorm;
        }
    }
    filters
}

fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let n = samples.len();
    assert!(n > pad + 1, "input too short for reflection padding");
    let mut padded = vec![0.0; n + 2 * pad];
    for index in 0..pad {
        padded[index] = samples[pad - index];
    }
    padded[pad..pad + n].copy_from_slice(samples);
    for index in 0..pad {
        padded[pad + n + index] = samples[n - 2 - index];
    }
    padded
}

fn qwen3a_log_mel(samples: &[f32], sample_rate: u32) -> (Vec<Vec<f32>>, usize) {
    assert_eq!(sample_rate, 16_000, "resample input to 16000 Hz first");
    const N_FFT: usize = 400;
    const HOP: usize = 160;
    const N_MEL: usize = 128;
    let padded = reflect_pad(samples, N_FFT / 2);
    let frame_count = 1 + (padded.len() - N_FFT) / HOP;
    let filters = mel_filterbank(N_MEL, N_FFT, sample_rate);
    let bins = N_FFT / 2 + 1;

    let mut cos_table = vec![vec![0.0f32; N_FFT]; bins];
    let mut sin_table = vec![vec![0.0f32; N_FFT]; bins];
    for bin in 0..bins {
        for n in 0..N_FFT {
            let angle = -2.0 * PI * bin as f32 * n as f32 / N_FFT as f32;
            cos_table[bin][n] = angle.cos();
            sin_table[bin][n] = angle.sin();
        }
    }
    let window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / N_FFT as f32).cos())
        .collect();

    let mut frame_log_mel = vec![vec![0.0f32; N_MEL]; frame_count];
    for (frame_index, output) in frame_log_mel.iter_mut().enumerate() {
        let start = frame_index * HOP;
        let frame = &padded[start..start + N_FFT];
        let mut power = vec![0.0f32; bins];
        for bin in 0..bins {
            let mut real = 0.0f32;
            let mut imag = 0.0f32;
            for n in 0..N_FFT {
                let sample = frame[n] * window[n];
                real += sample * cos_table[bin][n];
                imag += sample * sin_table[bin][n];
            }
            power[bin] = real * real + imag * imag;
        }
        for mel in 0..N_MEL {
            let mut sum = 0.0f32;
            for bin in 0..bins {
                sum += power[bin] * filters[mel][bin];
            }
            output[mel] = sum.max(1e-10).log10();
        }
    }

    let effective = (samples.len() / HOP).min(frame_count.saturating_sub(1)).max(1);
    let mut maximum = -1e20f32;
    for frame in 0..effective {
        for mel in 0..N_MEL {
            maximum = maximum.max(frame_log_mel[frame][mel]);
        }
    }
    let floor = maximum - 8.0;
    let mut result = vec![vec![0.0f32; effective]; N_MEL];
    let mut sum = 0.0f64;
    let mut minimum = 1e20f32;
    let mut normalized_max = -1e20f32;
    for frame in 0..effective {
        for mel in 0..N_MEL {
            let value = (frame_log_mel[frame][mel].max(floor) + 4.0) / 4.0;
            result[mel][frame] = value;
            sum += value as f64;
            minimum = minimum.min(value);
            normalized_max = normalized_max.max(value);
        }
    }
    let _stats = (minimum, normalized_max, sum);
    (result, effective)
}

fn main() {
    let path = env::args().nth(1).expect("usage: qwen3a_mel INPUT.wav");
    let (samples, rate) = read_pcm16_mono_wav(&path);
    let seconds = samples.len() as f64 / rate as f64;
    let started = Instant::now();
    let (mel, frames) = qwen3a_log_mel(&samples, rate);
    let elapsed = started.elapsed().as_secs_f64();
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for row in &mel {
        for &value in row {
            minimum = minimum.min(value);
            maximum = maximum.max(value);
            sum += value as f64;
            count += 1;
        }
    }
    let window_count = frames.div_ceil(800);
    println!(
        "{{\"input\":\"{}\",\"sample_rate\":{},\"samples\":{},\"seconds\":{:.6},\"frames\":{},\"mel_shape\":[128,{}],\"window_count\":{},\"preprocess_seconds\":{:.6},\"preprocess_rtf\":{:.6},\"min\":{:.9},\"max\":{:.9},\"mean\":{:.9}}}",
        path,
        rate,
        samples.len(),
        seconds,
        frames,
        frames,
        window_count,
        elapsed,
        elapsed / seconds,
        minimum,
        maximum,
        sum / count as f64,
    );
}
