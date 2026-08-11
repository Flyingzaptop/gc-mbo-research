use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const EVENT_SIZE: usize = 124;
const PRICE_SCALE: f64 = 1_000_000_000.0;
const MULTIPLIER: f64 = 100.0;
const ROUND_TRIP_COST: f64 = 5.0;
const HORIZON_NS: [u64; 8] = [
    1_000_000_000,
    2_000_000_000,
    5_000_000_000,
    10_000_000_000,
    30_000_000_000,
    60_000_000_000,
    120_000_000_000,
    300_000_000_000,
];
const HORIZON_S: [u32; 8] = [1, 2, 5, 10, 30, 60, 120, 300];

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    candidates: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    audit: PathBuf,
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn i64_at(bytes: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[derive(Clone, Copy)]
struct Event {
    ts: u64,
    bid: i64,
    ask: i64,
    instrument_id: u32,
    action: u8,
    valid: bool,
}

impl Event {
    fn parse(bytes: &[u8]) -> Self {
        Self {
            ts: u64_at(bytes, 0),
            bid: i64_at(bytes, 48),
            ask: i64_at(bytes, 56),
            instrument_id: u32_at(bytes, 80),
            action: bytes[117],
            valid: bytes[120] == 1,
        }
    }
}

#[derive(Clone, Copy)]
struct CandidateInput {
    candidate_id: u64,
    latency_ms: u32,
    sample_index: u32,
    fill_ts: u64,
    side: i8,
    entry_raw: i64,
    instrument_id: u32,
}

fn read_candidates(path: &PathBuf) -> Result<Vec<CandidateInput>> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    let header = lines.next().context("empty candidate file")??;
    let columns: Vec<&str> = header.split(',').collect();
    let col = |name: &str| {
        columns
            .iter()
            .position(|item| *item == name)
            .with_context(|| format!("missing {name}"))
    };
    let id_i = col("candidate_id")?;
    let latency_i = col("latency_ms")?;
    let sample_i = col("sample_index")?;
    let fill_i = col("fill_ts")?;
    let side_i = col("side")?;
    let entry_i = col("entry_raw")?;
    let instrument_i = col("instrument_id")?;
    let mut output = Vec::new();
    for line in lines {
        let line = line?;
        let fields: Vec<&str> = line.split(',').collect();
        output.push(CandidateInput {
            candidate_id: fields[id_i].parse()?,
            latency_ms: fields[latency_i].parse()?,
            sample_index: fields[sample_i].parse()?,
            fill_ts: fields[fill_i].parse()?,
            side: fields[side_i].parse()?,
            entry_raw: fields[entry_i].parse()?,
            instrument_id: fields[instrument_i].parse()?,
        });
    }
    output.sort_by_key(|item| (item.fill_ts, item.candidate_id));
    Ok(output)
}

#[derive(Clone, Copy)]
struct TargetState {
    scheduled_ts: u64,
    exited: bool,
    exit_ts: u64,
    exit_raw: i64,
    gross: f64,
    mfe: f64,
    mae: f64,
    observations: u64,
    reason: &'static str,
}

impl Default for TargetState {
    fn default() -> Self {
        Self {
            scheduled_ts: 0,
            exited: false,
            exit_ts: 0,
            exit_raw: 0,
            gross: 0.0,
            mfe: f64::NEG_INFINITY,
            mae: f64::INFINITY,
            observations: 0,
            reason: "incomplete",
        }
    }
}

struct ActiveCandidate {
    input: CandidateInput,
    states: [TargetState; 8],
    force_after_reset: bool,
}

impl ActiveCandidate {
    fn new(input: CandidateInput) -> Self {
        let mut states = [TargetState::default(); 8];
        for (state, offset) in states.iter_mut().zip(HORIZON_NS) {
            state.scheduled_ts = input.fill_ts + offset;
        }
        Self { input, states, force_after_reset: false }
    }

    fn complete(&self) -> bool {
        self.states.iter().all(|state| state.exited)
    }
}

#[derive(Serialize, Default)]
struct Audit {
    records: u64,
    groups: u64,
    mixed_instrument_groups: u64,
    candidates: usize,
    activated: u64,
    completed_candidates: u64,
    completed_target_rows: u64,
    reset_force_closes: u64,
    eof_force_closes: u64,
    invalid_bbo_groups: u64,
    max_simultaneous_candidates: usize,
    unactivated_candidates: usize,
    incomplete_candidates: usize,
    implementation_pass: bool,
    policy_definitions: Vec<String>,
}

fn executable_raw(side: i8, bid: i64, ask: i64) -> i64 {
    if side > 0 { bid } else { ask }
}

fn gross_usd(side: i8, entry: i64, exit: i64) -> f64 {
    let delta = if side > 0 { exit - entry } else { entry - exit };
    delta as f64 / PRICE_SCALE * MULTIPLIER
}

fn mark_and_maybe_exit(
    candidate: &mut ActiveCandidate,
    timestamp: u64,
    bid: i64,
    ask: i64,
    audit: &mut Audit,
) {
    if timestamp < candidate.input.fill_ts {
        return;
    }
    let exit_raw = executable_raw(candidate.input.side, bid, ask);
    let gross = gross_usd(candidate.input.side, candidate.input.entry_raw, exit_raw);
    let force = candidate.force_after_reset;
    for state in &mut candidate.states {
        if state.exited {
            continue;
        }
        state.observations += 1;
        state.mfe = state.mfe.max(gross);
        state.mae = state.mae.min(gross);
        if force || timestamp >= state.scheduled_ts {
            state.exited = true;
            state.exit_ts = timestamp;
            state.exit_raw = exit_raw;
            state.gross = gross;
            state.reason = if force { "post_reset_first_valid_bbo" } else { "fixed_horizon_first_valid_bbo" };
            audit.completed_target_rows += 1;
            if force {
                audit.reset_force_closes += 1;
            }
        }
    }
    if force {
        candidate.force_after_reset = false;
    }
}

fn force_eof(
    candidate: &mut ActiveCandidate,
    timestamp: u64,
    bid: i64,
    ask: i64,
    audit: &mut Audit,
) {
    let exit_raw = executable_raw(candidate.input.side, bid, ask);
    let gross = gross_usd(candidate.input.side, candidate.input.entry_raw, exit_raw);
    for state in &mut candidate.states {
        if state.exited {
            continue;
        }
        state.observations += 1;
        state.mfe = state.mfe.max(gross);
        state.mae = state.mae.min(gross);
        state.exited = true;
        state.exit_ts = timestamp;
        state.exit_raw = exit_raw;
        state.gross = gross;
        state.reason = "end_of_feed_last_valid_bbo";
        audit.completed_target_rows += 1;
        audit.eof_force_closes += 1;
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let candidates = read_candidates(&args.candidates)?;
    let mut audit = Audit { candidates: candidates.len(), ..Audit::default() };
    let mut cursor = 0usize;
    let mut waiting: Vec<CandidateInput> = Vec::new();
    let mut active: Vec<ActiveCandidate> = Vec::new();
    let mut completed: Vec<ActiveCandidate> = Vec::with_capacity(candidates.len());
    let mut last_valid: HashMap<u32, (u64, i64, i64)> = HashMap::new();

    let input = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(input)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC || u32_at(&header, 8) != EVENT_SIZE as u32 {
        bail!("bad event header");
    }
    let mut bytes = [0u8; EVENT_SIZE];
    let mut group: Vec<Event> = Vec::new();
    loop {
        match reader.read_exact(&mut bytes) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
        audit.records += 1;
        group.push(Event::parse(&bytes));
        if bytes[116] & 128 == 0 {
            continue;
        }
        audit.groups += 1;
        let timestamp = group[0].ts;
        let instrument = group[0].instrument_id;
        if group.iter().any(|event| event.instrument_id != instrument) {
            audit.mixed_instrument_groups += 1;
        }
        while cursor < candidates.len() && candidates[cursor].fill_ts <= timestamp {
            waiting.push(candidates[cursor]);
            cursor += 1;
        }
        let reset = group.iter().any(|event| event.action == b'R');
        if reset {
            last_valid.remove(&instrument);
            for candidate in &mut active {
                if candidate.input.instrument_id == instrument && !candidate.complete() {
                    candidate.force_after_reset = true;
                }
            }
        }

        let last = *group.last().unwrap();
        let valid = last.valid && last.bid > 0 && last.ask > last.bid;
        if valid {
            last_valid.insert(instrument, (timestamp, last.bid, last.ask));
        } else {
            audit.invalid_bbo_groups += 1;
        }

        let mut still_waiting = Vec::with_capacity(waiting.len());
        for input in waiting.drain(..) {
            if input.instrument_id == instrument {
                active.push(ActiveCandidate::new(input));
                audit.activated += 1;
            } else {
                still_waiting.push(input);
            }
        }
        waiting = still_waiting;
        audit.max_simultaneous_candidates = audit.max_simultaneous_candidates.max(active.len());

        if valid {
            for candidate in &mut active {
                if candidate.input.instrument_id == instrument {
                    mark_and_maybe_exit(candidate, timestamp, last.bid, last.ask, &mut audit);
                }
            }
        }
        let mut still_active = Vec::with_capacity(active.len());
        for item in active.drain(..) {
            if item.complete() {
                audit.completed_candidates += 1;
                completed.push(item);
            } else {
                still_active.push(item);
            }
        }
        active = still_active;
        group.clear();
    }

    waiting.extend_from_slice(&candidates[cursor..]);
    audit.unactivated_candidates = waiting.len();
    for candidate in &mut active {
        if let Some(&(ts, bid, ask)) = last_valid.get(&candidate.input.instrument_id) {
            force_eof(candidate, ts, bid, ask, &mut audit);
        }
    }
    let residual = std::mem::take(&mut active);
    for item in residual {
        if item.complete() {
            audit.completed_candidates += 1;
            completed.push(item);
        } else {
            active.push(item);
        }
    }
    audit.incomplete_candidates = active.len();
    audit.implementation_pass = audit.unactivated_candidates == 0
        && audit.incomplete_candidates == 0
        && audit.completed_candidates as usize == candidates.len()
        && audit.completed_target_rows as usize == candidates.len() * HORIZON_NS.len();
    audit.policy_definitions = vec![
        "Each fixed exit is submitted at fill_ts + H and receives the first complete valid executable BBO at or after that timestamp.".into(),
        "If an MBO reset invalidates the book before H, all still-open horizons are force-closed at the first valid post-reset BBO; no earlier horizon is selected retroactively.".into(),
        "At end of feed, any residual position is force-closed at the last valid BBO for its own instrument and explicitly tagged.".into(),
        "Long exits use Bid, short exits use Ask, and net PnL includes exactly $5 round-trip GC cost.".into(),
    ];

    completed.sort_by_key(|item| item.input.candidate_id);
    let mut writer = BufWriter::new(File::create(&args.output)?);
    writeln!(
        writer,
        "candidate_id,latency_ms,sample_index,side,fill_ts,entry_raw,horizon_s,scheduled_ts,exit_ts,exit_raw,gross_usd,net_usd,exact_mfe_usd,exact_mae_usd,exit_reason,observations,completed"
    )?;
    for item in completed {
        for (index, state) in item.states.iter().enumerate() {
            writeln!(
                writer,
                "{},{},{},{},{},{},{},{},{},{},{:.10},{:.10},{:.10},{:.10},{},{},{}",
                item.input.candidate_id,
                item.input.latency_ms,
                item.input.sample_index,
                item.input.side,
                item.input.fill_ts,
                item.input.entry_raw,
                HORIZON_S[index],
                state.scheduled_ts,
                state.exit_ts,
                state.exit_raw,
                state.gross,
                state.gross - ROUND_TRIP_COST,
                state.mfe,
                state.mae,
                state.reason,
                state.observations,
                state.exited as u8,
            )?;
        }
    }
    writer.flush()?;
    std::fs::write(&args.audit, serde_json::to_vec_pretty(&audit)?)?;
    if !audit.implementation_pass {
        bail!("attempt target replay audit failed; see {}", args.audit.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizons_are_frozen_and_increasing() {
        assert_eq!(HORIZON_S, [1, 2, 5, 10, 30, 60, 120, 300]);
        assert!(HORIZON_NS.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn reset_closes_every_remaining_horizon_without_fallback() {
        let input = CandidateInput {
            candidate_id: 1,
            latency_ms: 50,
            sample_index: 0,
            fill_ts: 1_000,
            side: 1,
            entry_raw: 4_000_000_000_000,
            instrument_id: 7,
        };
        let mut candidate = ActiveCandidate::new(input);
        candidate.force_after_reset = true;
        let mut audit = Audit::default();
        mark_and_maybe_exit(
            &mut candidate,
            2_000,
            4_001_000_000_000,
            4_002_000_000_000,
            &mut audit,
        );
        assert!(candidate.complete());
        assert!(candidate.states.iter().all(|state| state.exit_ts == 2_000));
        assert!(candidate
            .states
            .iter()
            .all(|state| state.reason == "post_reset_first_valid_bbo"));
        assert_eq!(audit.completed_target_rows, 8);
        assert_eq!(audit.reset_force_closes, 8);
    }
}
