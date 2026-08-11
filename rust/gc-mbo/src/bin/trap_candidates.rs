use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const ALIGNMENT_MAGIC: &[u8; 8] = b"GCL3A1\0\0";
const EVENT_SIZE: usize = 124;
const ALIGNMENT_SIZE: u32 = 32;
const ATTACK_WINDOW_NS: u64 = 500_000_000;
const PRESSURE_DECAY_NS: u64 = 100_000_000;
const MAX_STATE_NS: u64 = 2_000_000_000;
const COOLDOWN_NS: u64 = 1_000_000_000;
const MIN_ATTACK_QTY: u64 = 10;
const SURVIVAL_NS: [u64; 3] = [100_000_000, 250_000_000, 500_000_000];

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    alignment: PathBuf,
    #[arg(long)]
    metadata: PathBuf,
    #[arg(long)]
    audit: PathBuf,
    #[arg(long, default_value_t = 3)]
    zstd_level: i32,
    #[arg(long)]
    max_records: Option<u64>,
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
    bid_size: u32,
    ask_size: u32,
    flags: u8,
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
            bid_size: u32_at(bytes, 96),
            ask_size: u32_at(bytes, 100),
            flags: bytes[116],
            action: bytes[117],
            side: bytes[118],
            valid: bytes[120] == 1,
        }
    }
}

#[derive(Clone, Copy)]
struct RefillOrder {
    add_ts: u64,
    remaining: u32,
}

#[derive(Clone, Default)]
struct Attack {
    active: bool,
    start_ts: u64,
    last_attack_ts: u64,
    level: i64,
    attack_qty: u64,
    initial_depth: u64,
    raw_add_qty: u64,
    breached: bool,
    emitted_mask: u8,
    refills: HashMap<u64, RefillOrder>,
}

impl Attack {
    fn reset(&mut self, ts: u64, level: i64, qty: u32, initial_depth: u32) {
        *self = Self {
            active: true,
            start_ts: ts,
            last_attack_ts: ts,
            level,
            attack_qty: u64::from(qty),
            initial_depth: u64::from(initial_depth.max(1)),
            raw_add_qty: 0,
            breached: false,
            emitted_mask: 0,
            refills: HashMap::new(),
        };
    }

    fn attack(&mut self, ts: u64, level: i64, qty: u32, initial_depth: u32) {
        if !self.active || ts.saturating_sub(self.start_ts) > ATTACK_WINDOW_NS || self.level != level {
            self.reset(ts, level, qty, initial_depth);
        } else {
            self.last_attack_ts = ts;
            self.attack_qty += u64::from(qty);
        }
    }

    fn add_refill(&mut self, event: Event) {
        self.raw_add_qty += u64::from(event.size);
        self.refills.insert(event.order_id, RefillOrder { add_ts: event.ts, remaining: event.size });
    }

    fn cancel_refill(&mut self, event: Event) {
        if let Some(refill) = self.refills.get_mut(&event.order_id) {
            refill.remaining = refill.remaining.saturating_sub(event.size.min(refill.remaining));
            if refill.remaining == 0 {
                self.refills.remove(&event.order_id);
            }
        }
    }

    fn modify_refill(&mut self, event: Event, expected_side: u8) {
        let Some(refill) = self.refills.get_mut(&event.order_id) else {
            return;
        };
        if event.side != expected_side || event.price != self.level || event.size == 0 {
            self.refills.remove(&event.order_id);
        } else {
            if event.size > refill.remaining {
                refill.add_ts = event.ts;
            }
            refill.remaining = event.size;
        }
    }

    fn net_refill(&self) -> u64 {
        self.refills.values().map(|refill| u64::from(refill.remaining)).sum()
    }

    fn persistent_refill(&self, ts: u64, survival_ns: u64) -> u64 {
        self.refills
            .values()
            .filter(|refill| ts.saturating_sub(refill.add_ts) >= survival_ns)
            .map(|refill| u64::from(refill.remaining))
            .sum()
    }
}

#[derive(Default, Serialize)]
struct Audit {
    records: u64,
    groups: u64,
    aggressive_buy_records: u64,
    aggressive_sell_records: u64,
    long_traps: u64,
    short_traps: u64,
    strict_hold: u64,
    break_reclaim: u64,
    survival_100ms: u64,
    survival_250ms: u64,
    survival_500ms: u64,
    candidates: u64,
    rule: String,
}

struct Detector<W: Write> {
    alignment: W,
    metadata: BufWriter<File>,
    sell: Attack,
    buy: Attack,
    instrument_id: Option<u32>,
    long_cooldown_until: [u64; 3],
    short_cooldown_until: [u64; 3],
    trades_60s: VecDeque<(u64, u32)>,
    rolling_trade_qty: u64,
    audit: Audit,
}

impl<W: Write> Detector<W> {
    fn emit(
        &mut self,
        ts: u64,
        direction: i8,
        attack: &Attack,
        survival_index: usize,
        persistent_refill: u64,
        bid: i64,
        ask: i64,
        instrument: u32,
    ) -> Result<()> {
        let sample = self.audit.candidates;
        for value in [ts, ts] {
            self.alignment.write_all(&value.to_le_bytes())?;
        }
        let maker_bid = if direction > 0 { attack.level } else { 0 };
        let maker_ask = if direction < 0 { attack.level } else { 0 };
        self.alignment.write_all(&maker_bid.to_le_bytes())?;
        self.alignment.write_all(&maker_ask.to_le_bytes())?;
        let pattern = if attack.breached { "break_reclaim" } else { "strict_hold" };
        let survival_ms = SURVIVAL_NS[survival_index] / 1_000_000;
        let depth_ratio = attack.attack_qty as f64 / attack.initial_depth.max(1) as f64;
        let activity_share = attack.attack_qty as f64 / self.rolling_trade_qty.max(1) as f64;
        writeln!(
            self.metadata,
            "{sample},{ts},{direction},{pattern},{survival_ms},{},{},{},{},{:.6},{},{:.6},{},{},{},{:.3},{:.3},{bid},{ask},{instrument}",
            if direction > 0 { "sell" } else { "buy" },
            attack.level,
            attack.attack_qty,
            attack.initial_depth,
            depth_ratio,
            self.rolling_trade_qty,
            activity_share,
            attack.raw_add_qty,
            attack.net_refill(),
            persistent_refill,
            (attack.last_attack_ts - attack.start_ts) as f64 / 1e6,
            (ts - attack.last_attack_ts) as f64 / 1e6,
        )?;
        self.audit.candidates += 1;
        if direction > 0 {
            self.audit.long_traps += 1;
        } else {
            self.audit.short_traps += 1;
        }
        if attack.breached {
            self.audit.break_reclaim += 1;
        } else {
            self.audit.strict_hold += 1;
        }
        match survival_index {
            0 => self.audit.survival_100ms += 1,
            1 => self.audit.survival_250ms += 1,
            _ => self.audit.survival_500ms += 1,
        }
        Ok(())
    }

    fn update_rolling_activity(&mut self, ts: u64, group: &[Event]) {
        while self.trades_60s.front().is_some_and(|(trade_ts, _)| ts.saturating_sub(*trade_ts) > 60_000_000_000) {
            if let Some((_, qty)) = self.trades_60s.pop_front() {
                self.rolling_trade_qty = self.rolling_trade_qty.saturating_sub(u64::from(qty));
            }
        }
        for event in group {
            if event.action == b'T' && event.size > 0 {
                self.trades_60s.push_back((ts, event.size));
                self.rolling_trade_qty += u64::from(event.size);
            }
        }
    }

    fn process_group(&mut self, group: &[Event]) -> Result<()> {
        if group.is_empty() {
            return Ok(());
        }
        self.audit.groups += 1;
        let ts = group[0].ts;
        let instrument = group[0].instrument_id;
        if self.instrument_id.is_some_and(|current| current != instrument) {
            self.sell = Attack::default();
            self.buy = Attack::default();
        }
        self.instrument_id = Some(instrument);
        self.update_rolling_activity(ts, group);
        for event in group {
            if event.action == b'R' {
                self.sell = Attack::default();
                self.buy = Attack::default();
            } else if event.action == b'T' && event.price > 0 && event.size > 0 {
                if event.side == b'A' {
                    self.sell.attack(ts, event.price, event.size, event.bid_size.max(event.size));
                    self.audit.aggressive_sell_records += 1;
                } else if event.side == b'B' {
                    self.buy.attack(ts, event.price, event.size, event.ask_size.max(event.size));
                    self.audit.aggressive_buy_records += 1;
                }
            } else if event.action == b'A' && event.price > 0 && event.size > 0 {
                if self.sell.active && event.side == b'B' && event.price == self.sell.level {
                    self.sell.add_refill(*event);
                }
                if self.buy.active && event.side == b'A' && event.price == self.buy.level {
                    self.buy.add_refill(*event);
                }
            } else if event.action == b'C' {
                self.sell.cancel_refill(*event);
                self.buy.cancel_refill(*event);
            } else if event.action == b'M' {
                self.sell.modify_refill(*event, b'B');
                self.buy.modify_refill(*event, b'A');
            }
            if self.sell.active && event.valid && event.bid > 0 && event.bid < self.sell.level {
                self.sell.breached = true;
            }
            if self.buy.active && event.valid && event.ask > self.buy.level {
                self.buy.breached = true;
            }
        }
        let last = *group.last().unwrap();
        if last.valid && last.bid > 0 && last.ask > last.bid {
            for (survival_index, survival_ns) in SURVIVAL_NS.iter().enumerate() {
                let sell_persistent = self.sell.persistent_refill(ts, *survival_ns);
                let sell_ready = self.sell.active
                    && self.sell.emitted_mask & (1 << survival_index) == 0
                    && ts.saturating_sub(self.sell.last_attack_ts) >= PRESSURE_DECAY_NS
                    && ts.saturating_sub(self.sell.start_ts) <= MAX_STATE_NS
                    && self.sell.attack_qty >= MIN_ATTACK_QTY
                    && sell_persistent * 2 >= self.sell.attack_qty
                    && last.bid >= self.sell.level
                    && ts >= self.long_cooldown_until[survival_index];
                if sell_ready {
                    let attack = self.sell.clone();
                    self.emit(ts, 1, &attack, survival_index, sell_persistent, last.bid, last.ask, instrument)?;
                    self.long_cooldown_until[survival_index] = ts + COOLDOWN_NS;
                    self.sell.emitted_mask |= 1 << survival_index;
                }
                let buy_persistent = self.buy.persistent_refill(ts, *survival_ns);
                let buy_ready = self.buy.active
                    && self.buy.emitted_mask & (1 << survival_index) == 0
                    && ts.saturating_sub(self.buy.last_attack_ts) >= PRESSURE_DECAY_NS
                    && ts.saturating_sub(self.buy.start_ts) <= MAX_STATE_NS
                    && self.buy.attack_qty >= MIN_ATTACK_QTY
                    && buy_persistent * 2 >= self.buy.attack_qty
                    && last.ask <= self.buy.level
                    && ts >= self.short_cooldown_until[survival_index];
                if buy_ready {
                    let attack = self.buy.clone();
                    self.emit(ts, -1, &attack, survival_index, buy_persistent, last.bid, last.ask, instrument)?;
                    self.short_cooldown_until[survival_index] = ts + COOLDOWN_NS;
                    self.buy.emitted_mask |= 1 << survival_index;
                }
            }
        }
        if self.sell.active && ts.saturating_sub(self.sell.start_ts) > MAX_STATE_NS {
            self.sell = Attack::default();
        }
        if self.buy.active && ts.saturating_sub(self.buy.start_ts) > MAX_STATE_NS {
            self.buy = Attack::default();
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let input = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(input)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC || u32_at(&header, 8) != EVENT_SIZE as u32 || u32_at(&header, 12) != 1 {
        bail!("bad event header");
    }
    let output = File::create(&args.alignment)?;
    let mut alignment = zstd::stream::write::Encoder::new(BufWriter::new(output), args.zstd_level)?;
    alignment.write_all(ALIGNMENT_MAGIC)?;
    alignment.write_all(&ALIGNMENT_SIZE.to_le_bytes())?;
    alignment.write_all(&1u32.to_le_bytes())?;
    let metadata_file = File::create(&args.metadata)?;
    let mut metadata = BufWriter::new(metadata_file);
    writeln!(metadata, "sample_index,signal_ts,direction,pattern,survival_ms,attack_side,level_px,attack_qty,initial_depth,attack_depth_ratio,rolling_60s_qty,attack_share_60s,raw_add_qty,net_refill_qty,persistent_refill_qty,attack_duration_ms,quiet_ms,bid_px,ask_px,instrument_id")?;
    let mut detector = Detector {
        alignment,
        metadata,
        sell: Attack::default(),
        buy: Attack::default(),
        instrument_id: None,
        long_cooldown_until: [0; 3],
        short_cooldown_until: [0; 3],
        trades_60s: VecDeque::new(),
        rolling_trade_qty: 0,
        audit: Audit::default(),
    };
    let mut row = [0u8; EVENT_SIZE];
    let mut group = Vec::new();
    loop {
        if args.max_records.is_some_and(|limit| detector.audit.records >= limit) {
            break;
        }
        match reader.read_exact(&mut row) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
        detector.audit.records += 1;
        let event = Event::parse(&row);
        group.push(event);
        if event.flags & 128 != 0 {
            detector.process_group(&group)?;
            group.clear();
        }
    }
    if !group.is_empty() {
        detector.process_group(&group)?;
    }
    detector.audit.rule = "Aggressive same-level attack >=10 lots within 500ms; net surviving same-level refill >=50% at 100/250/500ms; strict-hold and break-reclaim separated; >=100ms pressure decay; attacked-level targeted maker; 1s variant cooldown".into();
    detector.alignment.finish()?.flush()?;
    detector.metadata.flush()?;
    std::fs::write(&args.audit, serde_json::to_vec_pretty(&detector.audit)?)?;
    eprintln!("records={} candidates={}", detector.audit.records, detector.audit.candidates);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_level_attack_accumulates_inside_window() {
        let mut attack = Attack::default();
        attack.attack(1_000, 100, 6, 8);
        attack.attack(1_000 + ATTACK_WINDOW_NS, 100, 5, 8);
        assert_eq!(attack.attack_qty, 11);
        assert_eq!(attack.start_ts, 1_000);
    }

    #[test]
    fn changed_level_starts_a_new_attack() {
        let mut attack = Attack::default();
        attack.attack(1_000, 100, 12, 10);
        attack.raw_add_qty = 8;
        attack.attack(2_000, 99, 3, 4);
        assert_eq!(attack.level, 99);
        assert_eq!(attack.attack_qty, 3);
        assert_eq!(attack.raw_add_qty, 0);
    }

    #[test]
    fn canceled_refill_is_not_persistent() {
        let mut attack = Attack::default();
        attack.attack(0, 100, 10, 10);
        let add = Event {
            ts: 1, order_id: 7, price: 100, bid: 100, ask: 101, instrument_id: 1,
            size: 6, bid_size: 6, ask_size: 1, flags: 0, action: b'A', side: b'B', valid: true,
        };
        attack.add_refill(add);
        let mut cancel = add;
        cancel.ts = 200_000_000;
        cancel.action = b'C';
        cancel.size = 6;
        attack.cancel_refill(cancel);
        assert_eq!(attack.persistent_refill(500_000_000, 100_000_000), 0);
    }
}
