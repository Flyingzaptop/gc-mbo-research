use anyhow::{Context, Result, bail};
use clap::Parser;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const CANDIDATE_MAGIC: &[u8; 8] = b"GCSIXC1\0";
const EPISODE_MAGIC: &[u8; 8] = b"GCSIXE1\0";
const EVENT_SIZE: usize = 124;
const CANDIDATE_SIZE: u32 = 76;
const EPISODE_SIZE: u32 = 32;
const NS_SECOND: u64 = 1_000_000_000;
const VWAP_WINDOW: u64 = 300 * NS_SECOND;
const EPISODE_HORIZON: u64 = 120 * NS_SECOND;
const TRADE_TIMEOUT: u64 = 30 * NS_SECOND;
const DECISION_LATENCY: u64 = 50_000_000;
const INFO_BUCKET: u64 = 25_000_000;
const SNAPSHOT_BUCKET: u64 = 100_000_000;
const PRICE_SCALE: f64 = 1_000_000_000.0;
const TICK_RAW: i64 = 100_000_000;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    candidates: PathBuf,
    #[arg(long)]
    episodes: PathBuf,
    #[arg(long, default_value_t = 3)]
    zstd_level: i32,
    #[arg(long)]
    max_records: Option<u64>,
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn i64_at(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

#[derive(Clone, Copy, Default)]
struct Event {
    ts: u64,
    symbol: u64,
    price: i64,
    bid: i64,
    ask: i64,
    size: u32,
    bid_size: u32,
    ask_size: u32,
    flags: u8,
    action: u8,
    side: u8,
    valid: bool,
}

impl Event {
    fn parse(b: &[u8]) -> Self {
        Self {
            ts: u64_at(b, 8),
            symbol: u64_at(b, 24),
            price: i64_at(b, 40),
            bid: i64_at(b, 48),
            ask: i64_at(b, 56),
            size: u32_at(b, 84),
            bid_size: u32_at(b, 96),
            ask_size: u32_at(b, 100),
            flags: b[116],
            action: b[117],
            side: b[118],
            valid: b[120] == 1,
        }
    }
}

#[derive(Default)]
struct Group {
    records: u32,
    trades: Vec<(u64, f64, f64)>,
    add_cancel: u64,
    trade_count: u32,
}

impl Group {
    fn add(&mut self, e: Event) {
        self.records += 1;
        if (e.action == b'A' || e.action == b'C') && (e.side == b'B' || e.side == b'A') {
            self.add_cancel += u64::from(e.size);
        }
        if e.action == b'T' && e.price > 0 && e.size > 0 {
            let volume = f64::from(e.size);
            self.trades.push((e.ts, e.price as f64 * volume, volume));
            self.trade_count += 1;
        }
    }
    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Clone)]
struct Candidate {
    decision_ts: u64,
    entry_ts: u64,
    exit_ts: u64,
    episode: u32,
    day: i32,
    direction: i8,
    executed: u8,
    outcome: u8,
    pnl: f32,
    bid: i64,
    ask: i64,
    bid_size: u32,
    ask_size: u32,
    vwap: f64,
    elapsed: f32,
    status: u8,
    entry_price: i64,
    target: i64,
    stop: i64,
    deadline: u64,
}

impl Candidate {
    fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        let mut b = Vec::with_capacity(CANDIDATE_SIZE as usize);
        b.extend_from_slice(&self.decision_ts.to_le_bytes());
        b.extend_from_slice(&self.entry_ts.to_le_bytes());
        b.extend_from_slice(&self.exit_ts.to_le_bytes());
        b.extend_from_slice(&self.episode.to_le_bytes());
        b.extend_from_slice(&self.day.to_le_bytes());
        b.extend_from_slice(&[self.direction as u8, self.executed, self.outcome, 0]);
        b.extend_from_slice(&self.pnl.to_le_bytes());
        b.extend_from_slice(&self.bid.to_le_bytes());
        b.extend_from_slice(&self.ask.to_le_bytes());
        b.extend_from_slice(&self.bid_size.to_le_bytes());
        b.extend_from_slice(&self.ask_size.to_le_bytes());
        b.extend_from_slice(&self.vwap.to_le_bytes());
        b.extend_from_slice(&self.elapsed.to_le_bytes());
        if b.len() != CANDIDATE_SIZE as usize {
            bail!("candidate row size {}", b.len());
        }
        w.write_all(&b)?;
        Ok(())
    }
}

struct Episode {
    id: u32,
    day: i32,
    start: u64,
    direction: i8,
    candidate_start: usize,
    last_info_bucket: Option<u64>,
    last_snapshot_bucket: Option<u64>,
}

struct EpisodeRow {
    id: u32,
    day: i32,
    start: u64,
    end: u64,
    direction: i8,
    reason: u8,
    candidates: u32,
}
impl EpisodeRow {
    fn write<W: Write>(&self, w: &mut W) -> Result<()> {
        let mut b = Vec::with_capacity(EPISODE_SIZE as usize);
        b.extend_from_slice(&self.id.to_le_bytes());
        b.extend_from_slice(&self.day.to_le_bytes());
        b.extend_from_slice(&self.start.to_le_bytes());
        b.extend_from_slice(&self.end.to_le_bytes());
        b.extend_from_slice(&[self.direction as u8, self.reason]);
        b.extend_from_slice(&self.candidates.to_le_bytes());
        b.extend_from_slice(&[0, 0]);
        if b.len() != EPISODE_SIZE as usize {
            bail!("episode row size {}", b.len());
        }
        w.write_all(&b)?;
        Ok(())
    }
}

struct Processor {
    symbol: Option<u64>,
    trades: VecDeque<(u64, f64, f64)>,
    rolling_notional: f64,
    rolling_volume: f64,
    bid: i64,
    ask: i64,
    bid_size: u32,
    ask_size: u32,
    valid: bool,
    previous_abs_gap: Option<f64>,
    previous_micro_sign: i8,
    episode: Option<Episode>,
    next_episode: u32,
    candidates: Vec<Candidate>,
    episodes: Vec<EpisodeRow>,
    pending: VecDeque<usize>,
    target_min: BinaryHeap<Reverse<(i64, usize)>>,
    target_max: BinaryHeap<(i64, usize)>,
    stop_min: BinaryHeap<Reverse<(i64, usize)>>,
    stop_max: BinaryHeap<(i64, usize)>,
    timeout: BinaryHeap<Reverse<(u64, usize)>>,
}

impl Processor {
    fn new() -> Self {
        Self {
            symbol: None,
            trades: VecDeque::new(),
            rolling_notional: 0.0,
            rolling_volume: 0.0,
            bid: 0,
            ask: 0,
            bid_size: 0,
            ask_size: 0,
            valid: false,
            previous_abs_gap: None,
            previous_micro_sign: 0,
            episode: None,
            next_episode: 0,
            candidates: Vec::new(),
            episodes: Vec::new(),
            pending: VecDeque::new(),
            target_min: BinaryHeap::new(),
            target_max: BinaryHeap::new(),
            stop_min: BinaryHeap::new(),
            stop_max: BinaryHeap::new(),
            timeout: BinaryHeap::new(),
        }
    }

    fn vwap(&self) -> Option<f64> {
        (self.rolling_volume > 0.0).then_some(self.rolling_notional / self.rolling_volume)
    }

    fn reset_symbol(&mut self, symbol: u64, ts: u64) {
        if self.episode.is_some() {
            self.finish_episode(ts, 2);
        }
        self.symbol = Some(symbol);
        self.trades.clear();
        self.rolling_notional = 0.0;
        self.rolling_volume = 0.0;
        self.valid = false;
        self.previous_abs_gap = None;
        self.previous_micro_sign = 0;
    }

    fn expire_until(&mut self, ts: u64) {
        while let Some(&(trade_ts, _, _)) = self.trades.front() {
            let expiry = trade_ts.saturating_add(VWAP_WINDOW);
            if expiry > ts {
                break;
            }
            while let Some(&(front_ts, n, v)) = self.trades.front() {
                if front_ts.saturating_add(VWAP_WINDOW) != expiry {
                    break;
                }
                self.trades.pop_front();
                self.rolling_notional -= n;
                self.rolling_volume -= v;
            }
            if self.rolling_volume.abs() < 1e-9 {
                self.rolling_volume = 0.0;
                self.rolling_notional = 0.0;
            }
            self.transition(expiry);
        }
    }

    fn transition(&mut self, ts: u64) {
        if !self.valid {
            self.previous_abs_gap = None;
            return;
        }
        let Some(vwap) = self.vwap() else {
            if self.episode.is_some() {
                self.finish_episode(ts, 3);
            }
            self.previous_abs_gap = None;
            return;
        };
        let mid = (self.bid as f64 + self.ask as f64) * 0.5;
        let gap_ticks = (vwap - mid) / TICK_RAW as f64;
        if let Some(ep) = &self.episode {
            if ep.direction as f64 * gap_ticks <= 0.0 {
                self.finish_episode(ts, 1);
            } else if ts.saturating_sub(ep.start) >= EPISODE_HORIZON {
                self.finish_episode(ts, 4);
            }
        }
        let abs_gap = gap_ticks.abs();
        if self.episode.is_none()
            && self.previous_abs_gap.unwrap_or(abs_gap) < 2.0
            && abs_gap >= 2.0
        {
            let direction = if gap_ticks > 0.0 { 1 } else { -1 };
            let id = self.next_episode;
            self.next_episode += 1;
            self.episode = Some(Episode {
                id,
                day: (ts / (86_400 * NS_SECOND)) as i32,
                start: ts,
                direction,
                candidate_start: self.candidates.len(),
                last_info_bucket: None,
                last_snapshot_bucket: None,
            });
            self.clear_trade_state();
        }
        self.previous_abs_gap = Some(abs_gap);
    }

    fn clear_trade_state(&mut self) {
        self.pending.clear();
        self.target_min.clear();
        self.target_max.clear();
        self.stop_min.clear();
        self.stop_max.clear();
        self.timeout.clear();
    }

    fn resolve(&mut self, idx: usize, ts: u64, outcome: u8) {
        if self.candidates[idx].status != 2 {
            return;
        }
        let direction = self.candidates[idx].direction;
        let exit_raw = if direction > 0 { self.bid } else { self.ask };
        let entry = self.candidates[idx].entry_price as f64 / PRICE_SCALE;
        let exit = exit_raw as f64 / PRICE_SCALE;
        let commission = (entry + exit) * 25.0 / 1_000_000.0;
        self.candidates[idx].pnl = (direction as f64 * (exit - entry) - commission) as f32;
        self.candidates[idx].exit_ts = ts;
        self.candidates[idx].outcome = outcome;
        self.candidates[idx].status = 3;
    }

    fn open_due(&mut self, ts: u64) {
        while let Some(&idx) = self.pending.front() {
            if self.candidates[idx]
                .decision_ts
                .saturating_add(DECISION_LATENCY)
                > ts
            {
                break;
            }
            self.pending.pop_front();
            if !self.valid
                || self.ask <= self.bid
                || self.ask - self.bid > 2 * TICK_RAW
                || self.episode.is_none()
            {
                self.candidates[idx].status = 4;
                self.candidates[idx].outcome = 5;
                continue;
            }
            let direction = self.candidates[idx].direction;
            let entry = if direction > 0 { self.ask } else { self.bid };
            let target = entry + direction as i64 * 8 * TICK_RAW;
            let stop = entry - direction as i64 * 4 * TICK_RAW;
            self.candidates[idx].entry_ts = ts;
            self.candidates[idx].executed = 1;
            self.candidates[idx].entry_price = entry;
            self.candidates[idx].target = target;
            self.candidates[idx].stop = stop;
            self.candidates[idx].deadline = ts + TRADE_TIMEOUT;
            self.candidates[idx].status = 2;
            if direction > 0 {
                self.target_min.push(Reverse((target, idx)));
                self.stop_max.push((stop, idx));
            } else {
                self.target_max.push((target, idx));
                self.stop_min.push(Reverse((stop, idx)));
            }
            self.timeout.push(Reverse((ts + TRADE_TIMEOUT, idx)));
        }
    }

    fn barriers(&mut self, ts: u64) {
        while let Some(&(stop, idx)) = self.stop_max.peek() {
            if self.candidates[idx].status != 2 {
                self.stop_max.pop();
                continue;
            }
            if stop < self.bid {
                break;
            }
            self.stop_max.pop();
            self.resolve(idx, ts, 0);
        }
        while let Some(&Reverse((stop, idx))) = self.stop_min.peek() {
            if self.candidates[idx].status != 2 {
                self.stop_min.pop();
                continue;
            }
            if stop > self.ask {
                break;
            }
            self.stop_min.pop();
            self.resolve(idx, ts, 0);
        }
        while let Some(&Reverse((target, idx))) = self.target_min.peek() {
            if self.candidates[idx].status != 2 {
                self.target_min.pop();
                continue;
            }
            if target > self.bid {
                break;
            }
            self.target_min.pop();
            self.resolve(idx, ts, 1);
        }
        while let Some(&(target, idx)) = self.target_max.peek() {
            if self.candidates[idx].status != 2 {
                self.target_max.pop();
                continue;
            }
            if target < self.ask {
                break;
            }
            self.target_max.pop();
            self.resolve(idx, ts, 1);
        }
        while let Some(&Reverse((deadline, idx))) = self.timeout.peek() {
            if self.candidates[idx].status != 2 {
                self.timeout.pop();
                continue;
            }
            if deadline > ts {
                break;
            }
            self.timeout.pop();
            self.resolve(idx, ts, 3);
        }
    }

    fn finish_episode(&mut self, ts: u64, reason: u8) {
        let Some(ep) = self.episode.take() else {
            return;
        };
        for idx in ep.candidate_start..self.candidates.len() {
            match self.candidates[idx].status {
                1 => {
                    self.candidates[idx].status = 4;
                    self.candidates[idx].outcome = 5;
                }
                2 => self.resolve(idx, ts, if reason == 1 { 2 } else { 4 }),
                _ => {}
            }
        }
        self.episodes.push(EpisodeRow {
            id: ep.id,
            day: ep.day,
            start: ep.start,
            end: ts,
            direction: ep.direction,
            reason,
            candidates: (self.candidates.len() - ep.candidate_start) as u32,
        });
        self.clear_trade_state();
    }

    fn maybe_candidate(&mut self, ts: u64, group: &Group, bbo_changed: bool, micro_sign: i8) {
        let Some(vwap) = self.vwap() else {
            return;
        };
        let Some(ep_ref) = self.episode.as_ref() else {
            return;
        };
        let direction = ep_ref.direction;
        let material = group.add_cancel as f64
            >= 0.10 * f64::from(self.bid_size.saturating_add(self.ask_size).max(1));
        let informative = bbo_changed
            || group.trade_count > 0
            || material
            || (micro_sign != 0 && micro_sign != self.previous_micro_sign);
        let info_bucket = ts / INFO_BUCKET;
        let snap_bucket = ts / SNAPSHOT_BUCKET;
        let ep = self.episode.as_mut().unwrap();
        let take_info = informative && ep.last_info_bucket != Some(info_bucket);
        let take_snapshot = ep.last_snapshot_bucket != Some(snap_bucket);
        if informative {
            ep.last_info_bucket = Some(info_bucket);
        }
        ep.last_snapshot_bucket = Some(snap_bucket);
        if !(take_info || take_snapshot) {
            return;
        }
        let executable_distance = if direction > 0 {
            vwap - self.ask as f64
        } else {
            self.bid as f64 - vwap
        };
        if self.ask <= self.bid
            || self.ask - self.bid > 2 * TICK_RAW
            || executable_distance < 8.0 * TICK_RAW as f64
        {
            return;
        }
        let idx = self.candidates.len();
        self.candidates.push(Candidate {
            decision_ts: ts,
            entry_ts: 0,
            exit_ts: 0,
            episode: ep.id,
            day: ep.day,
            direction,
            executed: 0,
            outcome: 5,
            pnl: 0.0,
            bid: self.bid,
            ask: self.ask,
            bid_size: self.bid_size,
            ask_size: self.ask_size,
            vwap,
            elapsed: (ts - ep.start) as f32 / NS_SECOND as f32,
            status: 1,
            entry_price: 0,
            target: 0,
            stop: 0,
            deadline: 0,
        });
        self.pending.push_back(idx);
    }

    fn state(&mut self, e: Event, group: &Group) {
        if self.symbol != Some(e.symbol) {
            self.reset_symbol(e.symbol, e.ts);
        }
        self.expire_until(e.ts);
        for &(ts, n, v) in &group.trades {
            self.trades.push_back((ts, n, v));
            self.rolling_notional += n;
            self.rolling_volume += v;
        }
        let old = (self.bid, self.ask, self.bid_size, self.ask_size);
        self.bid = e.bid;
        self.ask = e.ask;
        self.bid_size = e.bid_size;
        self.ask_size = e.ask_size;
        self.valid = e.valid && e.bid > 0 && e.ask > e.bid;
        if !self.valid {
            if self.episode.is_some() {
                self.finish_episode(e.ts, 3);
            }
            self.previous_abs_gap = None;
            return;
        }
        self.open_due(e.ts);
        self.barriers(e.ts);
        self.transition(e.ts);
        let total = f64::from(self.bid_size.saturating_add(self.ask_size).max(1));
        let micro = (self.bid_size as f64 * self.ask as f64
            + self.ask_size as f64 * self.bid as f64)
            / total;
        let mid = (self.bid as f64 + self.ask as f64) * 0.5;
        let micro_sign = if micro > mid {
            1
        } else if micro < mid {
            -1
        } else {
            0
        };
        let changed = old != (self.bid, self.ask, self.bid_size, self.ask_size);
        self.maybe_candidate(e.ts, group, changed, micro_sign);
        self.previous_micro_sign = micro_sign;
    }
}

fn write_header<W: Write>(w: &mut W, magic: &[u8; 8], size: u32) -> Result<()> {
    w.write_all(magic)?;
    w.write_all(&size.to_le_bytes())?;
    w.write_all(&1u32.to_le_bytes())?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let file = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(file)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC
        || u32::from_le_bytes(header[8..12].try_into().unwrap()) != EVENT_SIZE as u32
    {
        bail!("bad event header");
    }
    let mut p = Processor::new();
    let mut group = Group::default();
    let mut buf = [0u8; EVENT_SIZE];
    let mut records = 0u64;
    loop {
        match reader.read_exact(&mut buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        records += 1;
        let e = Event::parse(&buf);
        group.add(e);
        if e.flags & 128 != 0 {
            p.state(e, &group);
            group.clear();
        }
        if records.is_multiple_of(50_000_000) {
            eprintln!(
                "records={records} episodes={} candidates={}",
                p.episodes.len(),
                p.candidates.len()
            );
        }
        if args.max_records.is_some_and(|limit| records >= limit) {
            break;
        }
    }
    if p.episode.is_some() {
        p.finish_episode(p.candidates.last().map(|x| x.decision_ts).unwrap_or(0), 3);
    }
    let mut cw = zstd::stream::write::Encoder::new(
        BufWriter::new(File::create(&args.candidates)?),
        args.zstd_level,
    )?;
    write_header(&mut cw, CANDIDATE_MAGIC, CANDIDATE_SIZE)?;
    for row in &p.candidates {
        row.write(&mut cw)?;
    }
    cw.finish()?;
    let mut ew = zstd::stream::write::Encoder::new(
        BufWriter::new(File::create(&args.episodes)?),
        args.zstd_level,
    )?;
    write_header(&mut ew, EPISODE_MAGIC, EPISODE_SIZE)?;
    for row in &p.episodes {
        row.write(&mut ew)?;
    }
    ew.finish()?;
    eprintln!(
        "done records={records} episodes={} candidates={}",
        p.episodes.len(),
        p.candidates.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_candidate(status: u8) -> Candidate {
        Candidate {
            decision_ts: 1,
            entry_ts: 2,
            exit_ts: 0,
            episode: 0,
            day: 0,
            direction: 1,
            executed: 1,
            outcome: 5,
            pnl: 0.0,
            bid: 4_000_000_000_000,
            ask: 4_000_100_000_000,
            bid_size: 10,
            ask_size: 12,
            vwap: 4_001_000_000_000.0,
            elapsed: 0.0,
            status,
            entry_price: 4_000_100_000_000,
            target: 0,
            stop: 0,
            deadline: 0,
        }
    }

    #[test]
    fn candidate_binary_row_has_frozen_size() {
        let mut bytes = Vec::new();
        sample_candidate(3).write(&mut bytes).unwrap();
        assert_eq!(bytes.len(), CANDIDATE_SIZE as usize);
    }

    #[test]
    fn resolve_long_uses_bid_and_round_trip_commission() {
        let mut p = Processor::new();
        p.bid = 4_000_900_000_000;
        p.ask = 4_001_000_000_000;
        p.candidates.push(sample_candidate(2));
        p.resolve(0, 10, 1);
        let gross = 0.8;
        let commission = (4000.1 + 4000.9) * 25.0 / 1_000_000.0;
        assert!((p.candidates[0].pnl as f64 - (gross - commission)).abs() < 1e-6);
        assert_eq!(p.candidates[0].exit_ts, 10);
    }

    #[test]
    fn episode_starts_only_after_causal_two_tick_cross() {
        let mut p = Processor::new();
        p.valid = true;
        p.bid = 3_999_900_000_000;
        p.ask = 4_000_100_000_000;
        p.rolling_volume = 1.0;
        p.rolling_notional = 4_000_050_000_000.0;
        p.previous_abs_gap = Some(0.5);
        p.transition(NS_SECOND);
        assert!(p.episode.is_none());
        p.rolling_notional = 4_000_250_000_000.0;
        p.transition(2 * NS_SECOND);
        assert_eq!(p.episode.as_ref().unwrap().direction, 1);
    }
}
