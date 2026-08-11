use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const EVENT_SIZE: usize = 124;
const PRICE_SCALE: f64 = 1_000_000_000.0;
const MULTIPLIER: f64 = 100.0;
const ROUND_TRIP_COST: f64 = 5.0;
const TICK_RAW: i64 = 100_000_000;
const MAX_HOLD_NS: u64 = 300_000_000_000;
const FLOW_HALF_LIFE_NS: f64 = 1_000_000_000.0;
const FLOW_MIN_HOLD_NS: u64 = 1_000_000_000;
const FLOW_PERSIST_NS: u64 = 250_000_000;
const FLOW_ADVERSE_LEVEL: f64 = -0.10;
const POLICY_COUNT: usize = 8;
const POLICY_NAMES: [&str; POLICY_COUNT] = [
    "fixed_30s",
    "fixed_60s",
    "fixed_120s",
    "fixed_300s",
    "barrier_10t",
    "barrier_20t",
    "barrier_40t",
    "flow_reversal",
];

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
    order_id: u64,
    price: i64,
    bid: i64,
    ask: i64,
    instrument_id: u32,
    size: u32,
    action: u8,
    side: u8,
    valid: bool,
}

impl Event {
    fn parse(bytes: &[u8]) -> Self {
        Self {
            ts: u64_at(bytes, 0),
            order_id: u64_at(bytes, 32),
            price: i64_at(bytes, 40),
            bid: i64_at(bytes, 48),
            ask: i64_at(bytes, 56),
            instrument_id: u32_at(bytes, 80),
            size: u32_at(bytes, 84),
            action: bytes[117],
            side: bytes[118],
            valid: bytes[120] == 1,
        }
    }
}

#[derive(Clone, Copy)]
struct Order {
    side: u8,
    price: i64,
    size: u32,
}

#[derive(Default)]
struct Level {
    size: u64,
    orders: u32,
}

#[derive(Default)]
struct Book {
    orders: HashMap<u64, Order>,
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
    instrument_id: Option<u32>,
    valid: bool,
}

impl Book {
    fn levels_mut(&mut self, side: u8) -> &mut BTreeMap<i64, Level> {
        if side == b'B' { &mut self.bids } else { &mut self.asks }
    }

    fn insert(&mut self, order: Order) {
        let level = self.levels_mut(order.side).entry(order.price).or_default();
        level.size += u64::from(order.size);
        level.orders += 1;
    }

    fn remove(&mut self, order: Order) {
        let levels = self.levels_mut(order.side);
        if let Some(level) = levels.get_mut(&order.price) {
            level.size = level.size.saturating_sub(u64::from(order.size));
            level.orders = level.orders.saturating_sub(1);
            if level.orders == 0 {
                levels.remove(&order.price);
            }
        }
    }

    fn clear(&mut self) {
        self.orders.clear();
        self.bids.clear();
        self.asks.clear();
        self.valid = false;
    }

    fn apply(&mut self, event: Event) {
        match event.action {
            b'R' => self.clear(),
            b'A' => {
                if let Some(old) = self.orders.remove(&event.order_id) {
                    self.remove(old);
                }
                let order = Order { side: event.side, price: event.price, size: event.size };
                self.orders.insert(event.order_id, order);
                self.insert(order);
            }
            b'C' => {
                if let Some(mut order) = self.orders.remove(&event.order_id) {
                    self.remove(order);
                    order.size = order.size.saturating_sub(event.size.min(order.size));
                    if order.size > 0 {
                        self.orders.insert(event.order_id, order);
                        self.insert(order);
                    }
                }
            }
            b'M' => {
                if let Some(old) = self.orders.remove(&event.order_id) {
                    self.remove(old);
                }
                if event.size > 0 {
                    let order = Order { side: event.side, price: event.price, size: event.size };
                    self.orders.insert(event.order_id, order);
                    self.insert(order);
                }
            }
            _ => {}
        }
    }

    fn top_sizes(&self, bid: i64, ask: i64) -> Option<(u64, u64)> {
        if !self.valid {
            return None;
        }
        Some((self.bids.get(&bid)?.size, self.asks.get(&ask)?.size))
    }

    fn bbo(&self) -> Option<(i64, i64)> {
        let bid = *self.bids.keys().next_back()?;
        let ask = *self.asks.keys().next()?;
        (self.valid && bid < ask).then_some((bid, ask))
    }
}

#[derive(Clone, Copy)]
struct CandidateInput {
    candidate_id: u64,
    latency_ms: u32,
    fill_ts: u64,
    side: i8,
    entry_raw: i64,
    instrument_id: u32,
}

fn read_candidates(path: &PathBuf) -> Result<Vec<CandidateInput>> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    let header = lines.next().context("empty candidate file")??;
    let columns: Vec<&str> = header.split(',').collect();
    let col = |name: &str| columns.iter().position(|item| *item == name).with_context(|| format!("missing {name}"));
    let id_i = col("candidate_id")?;
    let latency_i = col("latency_ms")?;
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
            fill_ts: fields[fill_i].parse()?,
            side: fields[side_i].parse()?,
            entry_raw: fields[entry_i].parse()?,
            instrument_id: fields[instrument_i].parse()?,
        });
    }
    output.sort_by_key(|item| item.fill_ts);
    Ok(output)
}

#[derive(Clone, Copy)]
struct PolicyState {
    scheduled_exit: u64,
    adverse_since: u64,
    exited: bool,
    exit_ts: u64,
    exit_raw: i64,
    gross: f64,
    mfe: f64,
    mae: f64,
    peak_net: f64,
    max_drawdown: f64,
    observations: u64,
    reason: &'static str,
    exit_flow_score: f64,
}

impl Default for PolicyState {
    fn default() -> Self {
        Self {
            scheduled_exit: 0,
            adverse_since: 0,
            exited: false,
            exit_ts: 0,
            exit_raw: 0,
            gross: 0.0,
            mfe: 0.0,
            mae: 0.0,
            peak_net: 0.0,
            max_drawdown: 0.0,
            observations: 0,
            reason: "incomplete",
            exit_flow_score: f64::NAN,
        }
    }
}

struct ActiveCandidate {
    input: CandidateInput,
    states: [PolicyState; POLICY_COUNT],
}

#[derive(Serialize, Default)]
struct Audit {
    records: u64,
    groups: u64,
    candidates: usize,
    activated: u64,
    completed_policy_rows: u64,
    invalidated_policy_rows: u64,
    bbo_mismatches: u64,
    max_simultaneous_candidates: usize,
    policy_definitions: Vec<String>,
}

fn executable_raw(side: i8, bid: i64, ask: i64) -> i64 {
    if side > 0 { bid } else { ask }
}

fn gross_usd(side: i8, entry: i64, exit: i64) -> f64 {
    let delta = if side > 0 { exit - entry } else { entry - exit };
    delta as f64 / PRICE_SCALE * MULTIPLIER
}

fn fixed_offset(policy: usize) -> Option<u64> {
    match policy {
        0 => Some(30_000_000_000),
        1 => Some(60_000_000_000),
        2 => Some(120_000_000_000),
        3 => Some(300_000_000_000),
        _ => None,
    }
}

fn barrier_ticks(policy: usize) -> Option<i64> {
    match policy {
        4 => Some(10),
        5 => Some(20),
        6 => Some(40),
        _ => None,
    }
}

fn composite_flow_score(bid_qty: u64, ask_qty: u64, signed_flow: f64, absolute_flow: f64) -> f64 {
    let depth_total = bid_qty + ask_qty;
    let queue = if depth_total > 0 {
        (bid_qty as f64 - ask_qty as f64) / depth_total as f64
    } else {
        0.0
    };
    let trade = if absolute_flow > 1e-12 { signed_flow / absolute_flow } else { 0.0 };
    (0.5 * queue + 0.5 * trade).clamp(-1.0, 1.0)
}

fn update_candidate(
    candidate: &mut ActiveCandidate,
    timestamp: u64,
    bid: i64,
    ask: i64,
    flow_score: f64,
    audit: &mut Audit,
) {
    let input = candidate.input;
    let deadline = input.fill_ts + MAX_HOLD_NS;
    let exit_raw = executable_raw(input.side, bid, ask);
    let gross = gross_usd(input.side, input.entry_raw, exit_raw);
    for (policy, state) in candidate.states.iter_mut().enumerate() {
        if state.exited || timestamp < input.fill_ts {
            continue;
        }
        state.observations += 1;
        state.mfe = state.mfe.max(gross);
        state.mae = state.mae.min(gross);
        let net = gross - ROUND_TRIP_COST;
        state.max_drawdown = state.max_drawdown.min(net - state.peak_net);
        state.peak_net = state.peak_net.max(net);

        if let Some(offset) = fixed_offset(policy) {
            state.scheduled_exit = input.fill_ts + offset;
            state.reason = "fixed_hold";
        } else if state.scheduled_exit == 0 {
            if timestamp >= deadline {
                state.scheduled_exit = deadline;
                state.reason = "timeout_300s";
            } else if let Some(ticks) = barrier_ticks(policy) {
                let signed_raw = if input.side > 0 { exit_raw - input.entry_raw } else { input.entry_raw - exit_raw };
                if signed_raw.abs() >= ticks * TICK_RAW {
                    state.scheduled_exit = (timestamp + u64::from(input.latency_ms) * 1_000_000).min(deadline);
                    state.reason = if signed_raw > 0 { "take_profit" } else { "stop_loss" };
                }
            } else if policy == 7 && timestamp >= input.fill_ts + FLOW_MIN_HOLD_NS {
                if f64::from(input.side) * flow_score <= FLOW_ADVERSE_LEVEL {
                    if state.adverse_since == 0 {
                        state.adverse_since = timestamp;
                    }
                    if timestamp.saturating_sub(state.adverse_since) >= FLOW_PERSIST_NS {
                        state.scheduled_exit = (timestamp + u64::from(input.latency_ms) * 1_000_000).min(deadline);
                        state.reason = "flow_reversal";
                    }
                } else {
                    state.adverse_since = 0;
                }
            }
        }

        if state.scheduled_exit != 0 && timestamp >= state.scheduled_exit {
            state.exited = true;
            state.exit_ts = state.scheduled_exit;
            state.exit_raw = exit_raw;
            state.gross = gross;
            state.exit_flow_score = flow_score;
            audit.completed_policy_rows += 1;
        }
    }
}

fn execute_due_before(
    candidate: &mut ActiveCandidate,
    next_event_ts: u64,
    bid: i64,
    ask: i64,
    flow_score: f64,
    audit: &mut Audit,
) {
    let deadline = candidate.input.fill_ts + MAX_HOLD_NS;
    let exit_raw = executable_raw(candidate.input.side, bid, ask);
    let gross = gross_usd(candidate.input.side, candidate.input.entry_raw, exit_raw);
    for state in &mut candidate.states {
        if state.exited {
            continue;
        }
        if state.scheduled_exit == 0 && deadline < next_event_ts {
            state.scheduled_exit = deadline;
            state.reason = "timeout_300s";
        }
        if state.scheduled_exit != 0 && state.scheduled_exit < next_event_ts {
            state.exited = true;
            state.exit_ts = state.scheduled_exit;
            state.exit_raw = exit_raw;
            state.gross = gross;
            state.exit_flow_score = flow_score;
            audit.completed_policy_rows += 1;
        }
    }
}

fn force_close_candidate(
    candidate: &mut ActiveCandidate,
    timestamp: u64,
    bid: i64,
    ask: i64,
    reason: &'static str,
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
        let net = gross - ROUND_TRIP_COST;
        state.max_drawdown = state.max_drawdown.min(net - state.peak_net);
        state.peak_net = state.peak_net.max(net);
        state.exited = true;
        state.exit_ts = timestamp;
        state.exit_raw = exit_raw;
        state.gross = gross;
        state.reason = reason;
        audit.completed_policy_rows += 1;
        audit.invalidated_policy_rows += 1;
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let candidates = read_candidates(&args.candidates)?;
    let mut audit = Audit { candidates: candidates.len(), ..Audit::default() };
    let mut cursor = 0usize;
    let mut active: Vec<ActiveCandidate> = Vec::new();
    let mut completed: Vec<ActiveCandidate> = Vec::with_capacity(candidates.len());
    let mut book = Book::default();
    let mut signed_flow = 0.0f64;
    let mut absolute_flow = 0.0f64;
    let mut last_flow_ts = 0u64;
    let mut last_valid_bbo: Option<(u64, i64, i64)> = None;
    let mut last_flow_score = 0.0f64;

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
        let event = Event::parse(&bytes);
        group.push(event);
        if bytes[116] & 128 == 0 {
            continue;
        }
        audit.groups += 1;
        let timestamp = group[0].ts;
        if let Some((_, bid, ask)) = last_valid_bbo {
            for candidate in &mut active {
                execute_due_before(candidate, timestamp, bid, ask, last_flow_score, &mut audit);
            }
            let mut still_active = Vec::with_capacity(active.len());
            for item in active.drain(..) {
                if item.states.iter().all(|state| state.exited) {
                    completed.push(item);
                } else {
                    still_active.push(item);
                }
            }
            active = still_active;
        }
        let instrument = group[0].instrument_id;
        if book.instrument_id.is_some_and(|current| current != instrument) {
            if let Some((last_ts, bid, ask)) = last_valid_bbo {
                for candidate in &mut active {
                    force_close_candidate(candidate, last_ts, bid, ask, "contract_change", &mut audit);
                }
            }
            completed.append(&mut active);
            book.clear();
            signed_flow = 0.0;
            absolute_flow = 0.0;
            last_flow_ts = 0;
        }
        book.instrument_id = Some(instrument);

        if last_flow_ts != 0 && timestamp > last_flow_ts {
            let decay = (-std::f64::consts::LN_2 * (timestamp - last_flow_ts) as f64 / FLOW_HALF_LIFE_NS).exp();
            signed_flow *= decay;
            absolute_flow *= decay;
        }
        for event in &group {
            book.apply(*event);
            if event.action == b'T' && event.size > 0 {
                let signed = if event.side == b'B' { f64::from(event.size) } else if event.side == b'A' { -f64::from(event.size) } else { 0.0 };
                signed_flow += signed;
                absolute_flow += f64::from(event.size);
            }
        }
        last_flow_ts = timestamp;
        let last = group.last().unwrap();
        book.valid = last.valid;
        if last.valid && last.bid > 0 && last.ask > last.bid && book.bbo() != Some((last.bid, last.ask)) {
            audit.bbo_mismatches += 1;
        }

        while cursor < candidates.len() && candidates[cursor].fill_ts <= timestamp {
            let input = candidates[cursor];
            if input.instrument_id == instrument {
                let mut item = ActiveCandidate { input, states: [PolicyState::default(); POLICY_COUNT] };
                for (policy, state) in item.states.iter_mut().enumerate() {
                    if let Some(offset) = fixed_offset(policy) {
                        state.scheduled_exit = input.fill_ts + offset;
                        state.reason = "fixed_hold";
                    }
                }
                active.push(item);
                audit.activated += 1;
            }
            cursor += 1;
        }
        audit.max_simultaneous_candidates = audit.max_simultaneous_candidates.max(active.len());

        if last.valid && last.bid > 0 && last.ask > last.bid {
            last_valid_bbo = Some((timestamp, last.bid, last.ask));
            if let Some((bid_qty, ask_qty)) = book.top_sizes(last.bid, last.ask) {
                let flow_score = composite_flow_score(bid_qty, ask_qty, signed_flow, absolute_flow);
                last_flow_score = flow_score;
                for candidate in &mut active {
                    update_candidate(candidate, timestamp, last.bid, last.ask, flow_score, &mut audit);
                }
            }
        }
        let mut still_active = Vec::with_capacity(active.len());
        for item in active.drain(..) {
            if item.states.iter().all(|state| state.exited || state.reason == "contract_change") {
                completed.push(item);
            } else {
                still_active.push(item);
            }
        }
        active = still_active;
        group.clear();
    }
    if let Some((last_ts, bid, ask)) = last_valid_bbo {
        for candidate in &mut active {
            force_close_candidate(candidate, last_ts, bid, ask, "end_of_file", &mut audit);
        }
    }
    completed.append(&mut active);

    audit.policy_definitions = vec![
        "fixed holds execute on first valid event-time BBO at/after 30/60/120/300 seconds".into(),
        "symmetric 10/20/40 tick barriers are detected on executable BBO; market exit arrives after scenario latency; timeout is capped at 300 seconds".into(),
        "flow score = 0.5 * top-queue imbalance + 0.5 * 1-second-half-life aggressive-trade imbalance".into(),
        "flow exit requires direction*score <= -0.10 for 250ms after a 1s minimum hold; maximum hold is 300s".into(),
        "all PnL is executable bid/ask for one GC with $5 round-trip cost downstream".into(),
    ];
    std::fs::write(&args.audit, serde_json::to_vec_pretty(&audit)?)?;

    completed.sort_by_key(|item| item.input.candidate_id);
    let mut writer = BufWriter::new(File::create(&args.output)?);
    writeln!(writer, "candidate_id,policy,exit_ts,exit_raw,gross_usd,net_usd,exact_mfe_usd,exact_mae_usd,trade_mtm_max_dd_usd,exit_reason,exit_flow_score,observations,completed")?;
    for item in completed {
        for (policy, state) in item.states.iter().enumerate() {
            writeln!(
                writer,
                "{},{},{},{},{:.10},{:.10},{:.10},{:.10},{:.10},{},{:.10},{},{}",
                item.input.candidate_id,
                POLICY_NAMES[policy],
                state.exit_ts,
                state.exit_raw,
                state.gross,
                state.gross - ROUND_TRIP_COST,
                state.mfe,
                state.mae,
                state.max_drawdown,
                state.reason,
                state.exit_flow_score,
                state.observations,
                state.exited as u8,
            )?;
        }
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_score_is_bounded_and_directional() {
        assert!(composite_flow_score(90, 10, 9.0, 10.0) > 0.8);
        assert!(composite_flow_score(10, 90, -9.0, 10.0) < -0.8);
        assert!(composite_flow_score(0, 0, 0.0, 0.0).abs() < 1e-12);
    }

    #[test]
    fn policies_are_frozen() {
        assert_eq!(fixed_offset(0), Some(30_000_000_000));
        assert_eq!(fixed_offset(3), Some(MAX_HOLD_NS));
        assert_eq!(barrier_ticks(4), Some(10));
        assert_eq!(barrier_ticks(6), Some(40));
        assert_eq!(POLICY_NAMES.len(), POLICY_COUNT);
    }
}
