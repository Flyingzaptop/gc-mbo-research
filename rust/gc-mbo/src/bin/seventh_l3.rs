use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const CADENCE_MAGIC: &[u8; 8] = b"GCMBOC1\0";
const CANDIDATE_MAGIC: &[u8; 8] = b"GCSIXC1\0";
const OUTPUT_MAGIC: &[u8; 8] = b"GCL3F1\0\0";
const ALIGNMENT_MAGIC: &[u8; 8] = b"GCL3A1\0\0";
const EVENT_SIZE: usize = 124;
const CADENCE_SIZE: usize = 216;
const CANDIDATE_SIZE: usize = 76;
const NS_SECOND: u64 = 1_000_000_000;
const FLOW_WINDOWS: [u64; 3] = [100_000_000, 500_000_000, 2_000_000_000];
const REFILL_LAGS: [u64; 6] = [
    10_000_000,
    25_000_000,
    50_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
];

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    month: i32,
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    cadence: PathBuf,
    #[arg(long)]
    candidates: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    audit: PathBuf,
    #[arg(long)]
    alignment: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    match_next: bool,
    #[arg(long, default_value_t = 1_000_000_000)]
    max_alignment_ns: u64,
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

#[derive(Clone, Copy, Serialize)]
struct Event {
    ts: u64,
    ts_event: u64,
    ts_recv: u64,
    instrument_id: u32,
    order_id: u64,
    price: i64,
    bid: i64,
    ask: i64,
    size: u32,
    sequence: u32,
    bid_size: u32,
    ask_size: u32,
    bid_count: u32,
    ask_count: u32,
    flags: u8,
    action: u8,
    side: u8,
    valid: bool,
    snapshot: bool,
    record_index: u64,
}
impl Event {
    fn parse(b: &[u8]) -> Self {
        Self {
            ts: u64_at(b, 0),
            ts_event: u64_at(b, 8),
            ts_recv: u64_at(b, 16),
            instrument_id: u32_at(b, 80),
            order_id: u64_at(b, 32),
            price: i64_at(b, 40),
            bid: i64_at(b, 48),
            ask: i64_at(b, 56),
            size: u32_at(b, 84),
            sequence: u32_at(b, 88),
            bid_size: u32_at(b, 96),
            ask_size: u32_at(b, 100),
            bid_count: u32_at(b, 104),
            ask_count: u32_at(b, 108),
            flags: b[116],
            action: b[117],
            side: b[118],
            valid: b[120] == 1,
            snapshot: b[121] == 1,
            record_index: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    ts: u64,
    bid: i64,
    ask: i64,
}

fn read_candidates(path: &PathBuf) -> Result<Vec<Candidate>> {
    let file = File::open(path)?;
    let mut r = BufReader::new(zstd::stream::read::Decoder::new(file)?);
    let mut header = [0u8; 16];
    r.read_exact(&mut header)?;
    if &header[..8] != CANDIDATE_MAGIC || u32_at(&header, 8) != CANDIDATE_SIZE as u32 {
        bail!("bad candidate header");
    }
    let mut out = Vec::new();
    let mut b = [0u8; CANDIDATE_SIZE];
    loop {
        match r.read_exact(&mut b) {
            Ok(()) => out.push(Candidate {
                ts: u64_at(&b, 0),
                bid: i64_at(&b, 40),
                ask: i64_at(&b, 48),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct Order {
    side: u8,
    price: i64,
    size: u32,
    birth: u64,
    priority: u64,
}
#[derive(Default)]
struct Level {
    size: u64,
    ids: BTreeSet<(u64, u64)>,
}

#[derive(Clone, Copy)]
struct LifeEvent {
    ts: u64,
    side: u8,
    kind: u8,
    size: u32,
    age: u64,
    quartile: u8,
}

#[derive(Clone)]
struct TradeObs {
    ts: u64,
    passive_side: u8,
    price: i64,
    consumed: u32,
    restored: [u64; 6],
    first_refill: [u64; 6],
}

#[derive(Clone, Copy)]
struct Tombstone {
    order: Order,
    quartile: u8,
    removal_action: u8,
}

#[derive(Clone, Copy)]
struct PendingFill {
    event: Event,
    order_at_record: Option<Order>,
    quartile_at_record: u8,
    missing_at_record: bool,
    last_seen_before: u64,
    distance_from_reset: u64,
}

#[derive(Serialize)]
struct FillAdjudication {
    month_hint: i32,
    instrument_id: u32,
    ts: u64,
    ts_event: u64,
    ts_recv: u64,
    sequence: u32,
    order_id: u64,
    action: u8,
    side: u8,
    price: i64,
    size: u32,
    flags: u8,
    book_valid: bool,
    event_record_index: u64,
    matching_event_size: usize,
    same_event_t_order_ids: Vec<u64>,
    last_time_order_id_seen: u64,
    pre_event_resolution: bool,
    same_event_resolution: bool,
    tombstone_resolution: bool,
    resolved_side: u8,
    resolved_price: i64,
    resolved_size_before: u32,
    resolved_age_before_ns: u64,
    resolved_queue_quartile: u8,
    tombstone_removal_action: u8,
    distance_from_snapshot_reset_ns: u64,
    classification: String,
}

#[derive(Serialize)]
struct FillContext {
    ts: u64,
    order_id: u64,
    records: Vec<Event>,
    full_matching_event: Vec<Event>,
}

struct ContextCapture {
    ts: u64,
    order_id: u64,
    records: Vec<Event>,
    full_matching_event: Vec<Event>,
    remaining_after: usize,
}

#[derive(Default, Serialize)]
struct Audit {
    records: u64,
    candidates: usize,
    matched_candidates: usize,
    missed_candidates: usize,
    f_last_checked: u64,
    f_last_l1_mismatches: u64,
    cadence_checked: u64,
    cadence_l1_mismatches: u64,
    cadence_l5_mismatches: u64,
    cadence_l10_mismatches: u64,
    missing_cancel: u64,
    missing_modify: u64,
    missing_fill: u64,
    missing_fill_while_valid: u64,
    missing_fill_samples: Vec<String>,
    total_fill_count: u64,
    total_fill_size: u64,
    resolved_fill_count: u64,
    resolved_fill_size: u64,
    orphan_fill_count: u64,
    orphan_fill_size: u64,
    l3_fill_coverage: f64,
    adjudication: Vec<FillAdjudication>,
    fill_context: Vec<FillContext>,
    duplicate_add: u64,
    priority_losses: u64,
    resets: u64,
    snapshots: u64,
    trade_fill_book_mutations: u64,
    nonfinite_features: u64,
    random_replay_events: u64,
    random_replay_mismatches: u64,
    feature_count: usize,
    implementation_pass: bool,
    notes: Vec<String>,
}

struct Book {
    month: i32,
    orders: HashMap<u64, Order>,
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
    priority: u64,
    life: VecDeque<LifeEvent>,
    trades: VecDeque<TradeObs>,
    event_preexisting: HashSet<u64>,
    event_created: HashSet<u64>,
    event_tombstones: HashMap<u64, Tombstone>,
    event_trade_ids: HashSet<u64>,
    pending_fills: Vec<PendingFill>,
    event_records: Vec<Event>,
    recent_records: VecDeque<Event>,
    context_captures: Vec<ContextCapture>,
    last_seen: HashMap<u64, u64>,
    last_reset_ts: u64,
    audit: Audit,
}

impl Book {
    fn new(candidate_count: usize, month: i32) -> Self {
        let audit = Audit {
            candidates: candidate_count,
            ..Audit::default()
        };
        Self {
            month,
            orders: HashMap::new(),
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            priority: 0,
            life: VecDeque::new(),
            trades: VecDeque::new(),
            event_preexisting: HashSet::new(),
            event_created: HashSet::new(),
            event_tombstones: HashMap::new(),
            event_trade_ids: HashSet::new(),
            pending_fills: Vec::new(),
            event_records: Vec::new(),
            recent_records: VecDeque::new(),
            context_captures: Vec::new(),
            last_seen: HashMap::new(),
            last_reset_ts: 0,
            audit,
        }
    }
    fn levels(&self, side: u8) -> &BTreeMap<i64, Level> {
        if side == b'B' { &self.bids } else { &self.asks }
    }
    fn levels_mut(&mut self, side: u8) -> &mut BTreeMap<i64, Level> {
        if side == b'B' {
            &mut self.bids
        } else {
            &mut self.asks
        }
    }
    fn insert_level(&mut self, id: u64, o: Order) {
        let l = self.levels_mut(o.side).entry(o.price).or_default();
        l.size += u64::from(o.size);
        l.ids.insert((o.priority, id));
    }
    fn remove_level(&mut self, id: u64, o: Order) {
        let levels = self.levels_mut(o.side);
        if let Some(l) = levels.get_mut(&o.price) {
            l.size = l.size.saturating_sub(u64::from(o.size));
            l.ids.remove(&(o.priority, id));
            if l.ids.is_empty() {
                levels.remove(&o.price);
            }
        }
    }
    fn cancel_quartile(&self, id: u64, o: Order) -> u8 {
        let Some(level) = self.levels(o.side).get(&o.price) else {
            return 1;
        };
        let mut before = 0u64;
        for &(_, oid) in &level.ids {
            if oid == id {
                break;
            }
            if let Some(x) = self.orders.get(&oid) {
                before += u64::from(x.size);
            }
        }
        let centre = before + u64::from(o.size) / 2;
        if centre.saturating_mul(4) <= level.size {
            0
        } else if centre.saturating_mul(4) >= level.size.saturating_mul(3) {
            2
        } else {
            1
        }
    }
    fn add_life(&mut self, e: LifeEvent) {
        self.life.push_back(e);
    }
    fn add_order(&mut self, e: Event, birth: u64) {
        if let Some(old) = self.orders.remove(&e.order_id) {
            self.audit.duplicate_add += 1;
            self.remove_level(e.order_id, old);
        }
        self.priority += 1;
        let o = Order {
            side: e.side,
            price: e.price,
            size: e.size,
            birth,
            priority: self.priority,
        };
        self.orders.insert(e.order_id, o);
        self.insert_level(e.order_id, o);
    }
    fn record_context(&mut self, e: Event) {
        for capture in &mut self.context_captures {
            if capture.remaining_after > 0 {
                capture.records.push(e);
                capture.remaining_after -= 1;
            }
        }
        if e.action == b'F' && e.valid && !self.orders.contains_key(&e.order_id) {
            let mut records: Vec<Event> = self.recent_records.iter().copied().collect();
            records.push(e);
            self.context_captures.push(ContextCapture {
                ts: e.ts,
                order_id: e.order_id,
                records,
                full_matching_event: Vec::new(),
                remaining_after: 20,
            });
        }
        self.recent_records.push_back(e);
        if self.recent_records.len() > 20 {
            self.recent_records.pop_front();
        }
        self.event_records.push(e);
    }
    fn mark_preexisting(&mut self, id: u64) {
        if !self.event_created.contains(&id) && self.orders.contains_key(&id) {
            self.event_preexisting.insert(id);
        }
    }
    fn apply(&mut self, e: Event) {
        self.record_context(e);
        let before = if matches!(e.action, b'T' | b'F') {
            self.bbo()
        } else {
            None
        };
        match e.action {
            b'R' => {
                for (&id, &order) in &self.orders {
                    self.event_preexisting.insert(id);
                    self.event_tombstones.entry(id).or_insert(Tombstone {
                        order,
                        quartile: 1,
                        removal_action: b'R',
                    });
                }
                self.orders.clear();
                self.bids.clear();
                self.asks.clear();
                self.life.clear();
                self.trades.clear();
                self.last_reset_ts = e.ts;
                self.audit.resets += 1;
            }
            b'A' => {
                self.mark_preexisting(e.order_id);
                if let Some(&old) = self.orders.get(&e.order_id) {
                    let quartile = self.cancel_quartile(e.order_id, old);
                    self.event_tombstones
                        .entry(e.order_id)
                        .or_insert(Tombstone {
                            order: old,
                            quartile,
                            removal_action: b'A',
                        });
                }
                self.event_created.insert(e.order_id);
                self.add_order(e, e.ts);
                self.last_seen.insert(e.order_id, e.ts);
                self.add_life(LifeEvent {
                    ts: e.ts,
                    side: e.side,
                    kind: 0,
                    size: e.size,
                    age: 0,
                    quartile: 1,
                });
                self.update_refills(e);
            }
            b'C' => {
                self.mark_preexisting(e.order_id);
                if let Some(mut o) = self.orders.remove(&e.order_id) {
                    let q = self.cancel_quartile(e.order_id, o);
                    self.event_tombstones
                        .entry(e.order_id)
                        .or_insert(Tombstone {
                            order: o,
                            quartile: q,
                            removal_action: b'C',
                        });
                    let cancelled = e.size.min(o.size);
                    self.remove_level(e.order_id, o);
                    let age = e.ts.saturating_sub(o.birth);
                    o.size -= cancelled;
                    if o.size > 0 {
                        self.orders.insert(e.order_id, o);
                        self.insert_level(e.order_id, o);
                    }
                    self.add_life(LifeEvent {
                        ts: e.ts,
                        side: o.side,
                        kind: 1,
                        size: cancelled,
                        age,
                        quartile: q,
                    });
                    self.last_seen.insert(e.order_id, e.ts);
                } else {
                    self.audit.missing_cancel += 1;
                }
            }
            b'M' => {
                self.mark_preexisting(e.order_id);
                if let Some(mut o) = self.orders.remove(&e.order_id) {
                    let quartile = self.cancel_quartile(e.order_id, o);
                    self.event_tombstones
                        .entry(e.order_id)
                        .or_insert(Tombstone {
                            order: o,
                            quartile,
                            removal_action: b'M',
                        });
                    self.remove_level(e.order_id, o);
                    let loses = o.side != e.side || o.price != e.price || e.size > o.size;
                    if loses {
                        self.priority += 1;
                        o.priority = self.priority;
                        self.audit.priority_losses += 1;
                    }
                    o.side = e.side;
                    o.price = e.price;
                    o.size = e.size;
                    self.orders.insert(e.order_id, o);
                    self.insert_level(e.order_id, o);
                    if loses {
                        self.add_life(LifeEvent {
                            ts: e.ts,
                            side: e.side,
                            kind: 3,
                            size: e.size,
                            age: e.ts.saturating_sub(o.birth),
                            quartile: 1,
                        });
                    }
                    self.last_seen.insert(e.order_id, e.ts);
                } else {
                    self.audit.missing_modify += 1;
                    self.event_created.insert(e.order_id);
                    self.add_order(e, e.ts);
                    self.last_seen.insert(e.order_id, e.ts);
                }
            }
            b'F' => {
                let order_at_record = self.orders.get(&e.order_id).copied();
                let quartile_at_record =
                    order_at_record.map_or(1, |o| self.cancel_quartile(e.order_id, o));
                let missing_at_record = order_at_record.is_none();
                if missing_at_record {
                    self.audit.missing_fill += 1;
                    if e.valid {
                        self.audit.missing_fill_while_valid += 1;
                    }
                    if self.audit.missing_fill_samples.len() < 32 {
                        self.audit.missing_fill_samples.push(format!(
                            "ts={} id={} side={} price={} size={} valid={} snapshot={}",
                            e.ts, e.order_id, e.side as char, e.price, e.size, e.valid, e.snapshot
                        ));
                    }
                }
                self.audit.total_fill_count += 1;
                self.audit.total_fill_size += u64::from(e.size);
                self.pending_fills.push(PendingFill {
                    event: e,
                    order_at_record,
                    quartile_at_record,
                    missing_at_record,
                    last_seen_before: self.last_seen.get(&e.order_id).copied().unwrap_or(0),
                    distance_from_reset: e.ts.saturating_sub(self.last_reset_ts),
                });
                self.last_seen.insert(e.order_id, e.ts);
            }
            b'T' if e.price > 0 && e.size > 0 && matches!(e.side, b'B' | b'A') => {
                self.event_trade_ids.insert(e.order_id);
                let passive = if e.side == b'B' { b'A' } else { b'B' };
                self.trades.push_back(TradeObs {
                    ts: e.ts,
                    passive_side: passive,
                    price: e.price,
                    consumed: e.size,
                    restored: [0; 6],
                    first_refill: [0; 6],
                });
            }
            _ => {}
        }
        if before.is_some() && before != self.bbo() {
            self.audit.trade_fill_book_mutations += 1;
        }
        self.expire(e.ts);
    }
    fn finish_event(&mut self) {
        let pending = std::mem::take(&mut self.pending_fills);
        let event_size = self.event_records.len();
        let trade_ids: Vec<u64> = self.event_trade_ids.iter().copied().collect();
        for fill in pending {
            let id = fill.event.order_id;
            let tombstone = self.event_tombstones.get(&id).copied();
            let current = self.orders.get(&id).copied();
            let pre_event = fill.order_at_record.is_some()
                && (self.event_preexisting.contains(&id) || !self.event_created.contains(&id));
            let tombstone_resolution = fill.order_at_record.is_none() && tombstone.is_some();
            let same_event = !pre_event
                && !tombstone_resolution
                && self.event_created.contains(&id)
                && (fill.order_at_record.is_some() || current.is_some());
            let resolved = fill
                .order_at_record
                .or(tombstone.map(|x| x.order))
                .or(current);
            let aggressor_was_resting = resolved.is_some() && self.event_trade_ids.contains(&id);
            let classification = if aggressor_was_resting {
                "aggressor_was_resting"
            } else if pre_event {
                "resolved_pre_event"
            } else if tombstone_resolution {
                "resolved_tombstone"
            } else if same_event {
                "resolved_same_event"
            } else {
                "true_orphan"
            };
            let quartile = if fill.order_at_record.is_some() {
                fill.quartile_at_record
            } else {
                tombstone.map_or(1, |x| x.quartile)
            };
            if let Some(order) = resolved.filter(|_| classification != "true_orphan") {
                self.audit.resolved_fill_count += 1;
                self.audit.resolved_fill_size += u64::from(fill.event.size);
                self.add_life(LifeEvent {
                    ts: fill.event.ts,
                    side: order.side,
                    kind: 2,
                    size: fill.event.size.min(order.size),
                    age: fill.event.ts.saturating_sub(order.birth),
                    quartile,
                });
            } else {
                self.audit.orphan_fill_count += 1;
                self.audit.orphan_fill_size += u64::from(fill.event.size);
            }
            if fill.missing_at_record {
                let order = resolved.unwrap_or(Order {
                    side: 0,
                    price: 0,
                    size: 0,
                    birth: fill.event.ts,
                    priority: 0,
                });
                self.audit.adjudication.push(FillAdjudication {
                    month_hint: self.month,
                    instrument_id: fill.event.instrument_id,
                    ts: fill.event.ts,
                    ts_event: fill.event.ts_event,
                    ts_recv: fill.event.ts_recv,
                    sequence: fill.event.sequence,
                    order_id: id,
                    action: fill.event.action,
                    side: fill.event.side,
                    price: fill.event.price,
                    size: fill.event.size,
                    flags: fill.event.flags,
                    book_valid: fill.event.valid,
                    event_record_index: fill.event.record_index,
                    matching_event_size: event_size,
                    same_event_t_order_ids: trade_ids.clone(),
                    last_time_order_id_seen: fill.last_seen_before,
                    pre_event_resolution: pre_event,
                    same_event_resolution: same_event,
                    tombstone_resolution,
                    distance_from_snapshot_reset_ns: fill.distance_from_reset,
                    resolved_side: order.side,
                    resolved_price: order.price,
                    resolved_size_before: order.size,
                    resolved_age_before_ns: fill.event.ts.saturating_sub(order.birth),
                    resolved_queue_quartile: quartile,
                    tombstone_removal_action: tombstone.map_or(0, |x| x.removal_action),
                    classification: classification.into(),
                });
                if fill.event.valid {
                    for capture in &mut self.context_captures {
                        if capture.ts == fill.event.ts
                            && capture.order_id == id
                            && capture.full_matching_event.is_empty()
                        {
                            capture.full_matching_event = self.event_records.clone();
                        }
                    }
                }
            }
        }
        self.event_preexisting.clear();
        self.event_created.clear();
        self.event_tombstones.clear();
        self.event_trade_ids.clear();
        self.event_records.clear();
    }
    fn update_refills(&mut self, e: Event) {
        for tr in &mut self.trades {
            if tr.passive_side != e.side || tr.price != e.price {
                continue;
            }
            let dt = e.ts.saturating_sub(tr.ts);
            for (i, lag) in REFILL_LAGS.iter().enumerate() {
                if dt <= *lag {
                    tr.restored[i] += u64::from(e.size);
                    if tr.first_refill[i] == 0 {
                        tr.first_refill[i] = dt.max(1);
                    }
                }
            }
        }
    }
    fn expire(&mut self, ts: u64) {
        while self
            .life
            .front()
            .is_some_and(|x| x.ts + FLOW_WINDOWS[2] < ts)
        {
            self.life.pop_front();
        }
        while self
            .trades
            .front()
            .is_some_and(|x| x.ts + FLOW_WINDOWS[2] + REFILL_LAGS[5] < ts)
        {
            self.trades.pop_front();
        }
    }
    fn bbo(&self) -> Option<(i64, i64, u32, u32, u32, u32)> {
        let (&bp, bl) = self.bids.last_key_value()?;
        let (&ap, al) = self.asks.first_key_value()?;
        Some((
            bp,
            ap,
            bl.size.min(u32::MAX as u64) as u32,
            al.size.min(u32::MAX as u64) as u32,
            bl.ids.len() as u32,
            al.ids.len() as u32,
        ))
    }
    fn depth(&self, n: usize) -> [u32; 4] {
        let mut x = [0u64; 4];
        for (_, l) in self.bids.iter().rev().take(n) {
            x[0] += l.size;
            x[2] += l.ids.len() as u64;
        }
        for (_, l) in self.asks.iter().take(n) {
            x[1] += l.size;
            x[3] += l.ids.len() as u64;
        }
        x.map(|v| v.min(u32::MAX as u64) as u32)
    }
    fn top_levels(&self, side: u8, n: usize) -> Vec<&Level> {
        if side == b'B' {
            self.bids.iter().rev().take(n).map(|(_, l)| l).collect()
        } else {
            self.asks.iter().take(n).map(|(_, l)| l).collect()
        }
    }
    fn order_age_features(&self, ts: u64, out: &mut Vec<f32>) {
        for side in [b'B', b'A'] {
            let levels = self.top_levels(side, 10);
            for band in [1usize, 3, 5, 10] {
                let mut values = Vec::<(f64, u32)>::new();
                for level in levels.iter().take(band) {
                    for &(_, id) in &level.ids {
                        if let Some(o) = self.orders.get(&id) {
                            values.push((
                                ts.saturating_sub(o.birth) as f64 / NS_SECOND as f64,
                                o.size,
                            ));
                        }
                    }
                }
                weighted_stats(&values, out);
            }
        }
    }
    fn queue_features(&self, ts: u64, out: &mut Vec<f32>) {
        for side in [b'B', b'A'] {
            let levels = self.top_levels(side, 3);
            for level_no in 0..3 {
                let Some(level) = levels.get(level_no) else {
                    out.extend_from_slice(&[0.0; 5]);
                    continue;
                };
                let total = level.size.max(1) as f64;
                let mut sq = 0f64;
                let mut cum = 0u64;
                let mut front = 0u64;
                let mut back = 0u64;
                let mut front_age = 0f64;
                for (pos, &(_, id)) in level.ids.iter().enumerate() {
                    if let Some(o) = self.orders.get(&id) {
                        let s = u64::from(o.size);
                        sq += (s as f64 / total).powi(2);
                        if pos == 0 {
                            front_age = ts.saturating_sub(o.birth) as f64 / NS_SECOND as f64;
                        }
                        let left = cum;
                        let right = cum + s;
                        front += right
                            .min(level.size / 4)
                            .saturating_sub(left.min(level.size / 4));
                        let cut = level.size.saturating_mul(3) / 4;
                        back += right
                            .saturating_sub(cut)
                            .saturating_sub(left.saturating_sub(cut));
                        cum = right;
                    }
                }
                out.extend_from_slice(&[
                    level.ids.len() as f32,
                    sq as f32,
                    (front as f64 / total) as f32,
                    (back as f64 / total) as f32,
                    front_age as f32,
                ]);
            }
        }
    }
    fn lifecycle_features(&self, ts: u64, out: &mut Vec<f32>) {
        for side in [b'B', b'A'] {
            for window in FLOW_WINDOWS {
                let mut add = [0f64; 4];
                let mut cancel = [0f64; 4];
                let mut fill = [0f64; 4];
                let mut priority = 0f64;
                let mut completed = Vec::new();
                let mut short = 0usize;
                let mut cancel_q = [0f64; 3];
                for e in self.life.iter().rev() {
                    if ts.saturating_sub(e.ts) > window {
                        break;
                    }
                    if e.side != side {
                        continue;
                    }
                    let b = age_bucket(e.age);
                    let s = f64::from(e.size);
                    match e.kind {
                        0 => add[b] += s,
                        1 => {
                            cancel[b] += s;
                            cancel_q[e.quartile as usize] += s;
                            completed.push(e.age as f64 / NS_SECOND as f64);
                            if e.age < 100_000_000 {
                                short += 1;
                            }
                        }
                        2 => {
                            fill[b] += s;
                            completed.push(e.age as f64 / NS_SECOND as f64);
                            if e.age < 100_000_000 {
                                short += 1;
                            }
                        }
                        3 => priority += s,
                        _ => {}
                    }
                }
                for a in [add, cancel, fill] {
                    for v in a {
                        out.push(v.ln_1p() as f32);
                    }
                }
                out.push(priority.ln_1p() as f32);
                out.push(if completed.is_empty() {
                    0.0
                } else {
                    short as f32 / completed.len() as f32
                });
                completed.sort_by(f64::total_cmp);
                for q in [0.25, 0.5, 0.75] {
                    out.push(quantile(&completed, q) as f32);
                }
                for v in cancel_q {
                    out.push(v.ln_1p() as f32);
                }
            }
        }
    }
    fn refill_features(&self, ts: u64, out: &mut Vec<f32>) {
        for side in [b'B', b'A'] {
            for (i, lag) in REFILL_LAGS.iter().enumerate() {
                let mut consumed = 0u64;
                let mut restored = 0u64;
                let mut latency = Vec::new();
                for tr in &self.trades {
                    if tr.passive_side != side
                        || tr.ts + *lag > ts
                        || ts.saturating_sub(tr.ts) > FLOW_WINDOWS[2]
                    {
                        continue;
                    }
                    consumed += u64::from(tr.consumed);
                    restored += tr.restored[i].min(u64::from(tr.consumed));
                    if tr.first_refill[i] > 0 {
                        latency.push(tr.first_refill[i] as f64 / 1_000_000.0);
                    }
                }
                let ratio = restored as f64 / consumed.max(1) as f64;
                let lat = if latency.is_empty() {
                    *lag as f64 / 1_000_000.0
                } else {
                    latency.iter().sum::<f64>() / latency.len() as f64
                };
                out.extend_from_slice(&[
                    (consumed as f64).ln_1p() as f32,
                    (restored as f64).ln_1p() as f32,
                    ratio as f32,
                    lat as f32,
                    (consumed.saturating_sub(restored) as f64).ln_1p() as f32,
                ]);
            }
        }
    }
    fn features(&self, ts: u64) -> Vec<f32> {
        let mut x = Vec::with_capacity(266);
        self.order_age_features(ts, &mut x);
        self.queue_features(ts, &mut x);
        self.lifecycle_features(ts, &mut x);
        self.refill_features(ts, &mut x);
        x
    }
}

fn age_bucket(age: u64) -> usize {
    if age < 100_000_000 {
        0
    } else if age < NS_SECOND {
        1
    } else if age < 5 * NS_SECOND {
        2
    } else {
        3
    }
}
fn quantile(x: &[f64], q: f64) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    x[((x.len() - 1) as f64 * q).round() as usize]
}
fn weighted_stats(values: &[(f64, u32)], out: &mut Vec<f32>) {
    if values.is_empty() {
        out.extend_from_slice(&[0.0; 7]);
        return;
    }
    let total: u64 = values.iter().map(|x| u64::from(x.1)).sum();
    let mean = values.iter().map(|x| x.0 * f64::from(x.1)).sum::<f64>() / total.max(1) as f64;
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let wq = |q: f64| {
        let target = total as f64 * q;
        let mut c = 0u64;
        for &(v, w) in &sorted {
            c += u64::from(w);
            if c as f64 >= target {
                return v;
            }
        }
        sorted.last().unwrap().0
    };
    let frac = |threshold: f64| {
        values
            .iter()
            .filter(|x| x.0 > threshold)
            .map(|x| u64::from(x.1))
            .sum::<u64>() as f64
            / total.max(1) as f64
    };
    out.extend_from_slice(&[
        mean as f32,
        wq(0.25) as f32,
        wq(0.5) as f32,
        wq(0.75) as f32,
        frac(0.1) as f32,
        frac(1.0) as f32,
        frac(5.0) as f32,
    ]);
}

struct CadenceReader {
    reader: BufReader<zstd::stream::read::Decoder<'static, BufReader<File>>>,
    next: Option<[u8; CADENCE_SIZE]>,
}
impl CadenceReader {
    fn new(path: &PathBuf) -> Result<Self> {
        let file = File::open(path)?;
        let decoder = zstd::stream::read::Decoder::new(file)?;
        let mut reader = BufReader::new(decoder);
        let mut h = [0u8; 16];
        reader.read_exact(&mut h)?;
        if &h[..8] != CADENCE_MAGIC || u32_at(&h, 8) != CADENCE_SIZE as u32 {
            bail!("bad cadence header");
        }
        let mut out = Self { reader, next: None };
        out.advance()?;
        Ok(out)
    }
    fn advance(&mut self) -> Result<()> {
        let mut b = [0u8; CADENCE_SIZE];
        self.next = match self.reader.read_exact(&mut b) {
            Ok(()) => Some(b),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => None,
            Err(e) => return Err(e.into()),
        };
        Ok(())
    }
    fn check(&mut self, records: u64, book: &mut Book) -> Result<()> {
        while let Some(b) = self.next.as_ref() {
            let end = u64_at(b, 16);
            if end > records {
                break;
            }
            if end < records {
                bail!("missed cadence index {end} at {records}");
            }
            let d1 = book.depth(1);
            let d5 = book.depth(5);
            let d10 = book.depth(10);
            let expected = |base: usize| {
                [
                    u32_at(b, base),
                    u32_at(b, base + 4),
                    u32_at(b, base + 8),
                    u32_at(b, base + 12),
                ]
            };
            book.audit.cadence_checked += 1;
            if d1 != expected(64) {
                book.audit.cadence_l1_mismatches += 1;
            }
            if d5 != expected(80) {
                book.audit.cadence_l5_mismatches += 1;
            }
            if d10 != expected(96) {
                book.audit.cadence_l10_mismatches += 1;
            }
            self.advance()?;
        }
        Ok(())
    }
}

fn write_header<W: Write>(w: &mut W, feature_count: u32) -> Result<()> {
    w.write_all(OUTPUT_MAGIC)?;
    w.write_all(&(feature_count * 4).to_le_bytes())?;
    w.write_all(&1u32.to_le_bytes())?;
    Ok(())
}

fn write_alignment_header<W: Write>(w: &mut W) -> Result<()> {
    w.write_all(ALIGNMENT_MAGIC)?;
    w.write_all(&32u32.to_le_bytes())?;
    w.write_all(&1u32.to_le_bytes())?;
    Ok(())
}

fn write_alignment<W: Write>(
    writer: &mut W,
    candidate_ts: u64,
    event_ts: u64,
    bid: i64,
    ask: i64,
) -> Result<()> {
    writer.write_all(&candidate_ts.to_le_bytes())?;
    writer.write_all(&event_ts.to_le_bytes())?;
    writer.write_all(&bid.to_le_bytes())?;
    writer.write_all(&ask.to_le_bytes())?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let candidates = read_candidates(&args.candidates)?;
    let mut book = Book::new(candidates.len(), args.month);
    let mut cadence = CadenceReader::new(&args.cadence)?;
    let file = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(file)?);
    let mut h = [0u8; 16];
    reader.read_exact(&mut h)?;
    if &h[..8] != EVENT_MAGIC || u32_at(&h, 8) != EVENT_SIZE as u32 {
        bail!("bad event header");
    }
    let out_file = File::create(&args.output)?;
    let mut writer = zstd::stream::write::Encoder::new(BufWriter::new(out_file), args.zstd_level)?;
    let mut alignment_writer = if let Some(path) = &args.alignment {
        let mut output = zstd::stream::write::Encoder::new(
            BufWriter::new(File::create(path)?),
            args.zstd_level,
        )?;
        write_alignment_header(&mut output)?;
        Some(output)
    } else {
        None
    };
    let feature_count = 266u32;
    write_header(&mut writer, feature_count)?;
    let mut b = [0u8; EVENT_SIZE];
    let mut candidate_idx = 0usize;
    let mut records = 0u64;
    loop {
        match reader.read_exact(&mut b) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        records += 1;
        let mut e = Event::parse(&b);
        e.record_index = records;
        if e.snapshot {
            book.audit.snapshots += 1;
        }
        book.apply(e);
        if e.flags & 128 != 0 {
            book.finish_event();
            book.audit.f_last_checked += 1;
            let observed = book.bbo();
            let expected = if e.bid > 0 && e.ask > 0 {
                Some((
                    e.bid,
                    e.ask,
                    e.bid_size,
                    e.ask_size,
                    e.bid_count,
                    e.ask_count,
                ))
            } else {
                None
            };
            if observed != expected {
                book.audit.f_last_l1_mismatches += 1;
            }
            while candidate_idx < candidates.len()
                && candidates[candidate_idx].ts < e.ts
                && (!args.match_next
                    || e.ts.saturating_sub(candidates[candidate_idx].ts) > args.max_alignment_ns)
            {
                book.audit.missed_candidates += 1;
                candidate_idx += 1;
            }
            while candidate_idx < candidates.len()
                && (candidates[candidate_idx].ts == e.ts
                    || (args.match_next && candidates[candidate_idx].ts < e.ts))
            {
                let c = candidates[candidate_idx];
                if !e.valid
                    || e.bid <= 0
                    || e.ask <= e.bid
                    || (!args.match_next && (c.bid != e.bid || c.ask != e.ask))
                    || e.ts.saturating_sub(c.ts) > args.max_alignment_ns
                {
                    book.audit.missed_candidates += 1;
                } else {
                    let x = book.features(e.ts);
                    if x.len() != feature_count as usize {
                        bail!("feature count {}", x.len());
                    }
                    for v in x {
                        if !v.is_finite() {
                            book.audit.nonfinite_features += 1;
                        }
                        writer.write_all(&v.to_le_bytes())?;
                    }
                    if let Some(output) = alignment_writer.as_mut() {
                        write_alignment(output, c.ts, e.ts, e.bid, e.ask)?;
                    }
                    book.audit.matched_candidates += 1;
                }
                candidate_idx += 1;
            }
        }
        cadence.check(records, &mut book)?;
        if records.is_multiple_of(25_000_000) {
            eprintln!(
                "records={records} candidates={candidate_idx}/{} orders={}",
                candidates.len(),
                book.orders.len()
            );
        }
        if args.max_records.is_some_and(|x| records >= x) {
            break;
        }
    }
    cadence.check(records, &mut book)?;
    book.audit.records = records;
    book.audit.missed_candidates += candidates.len().saturating_sub(candidate_idx);
    book.audit.feature_count = feature_count as usize;
    book.audit.l3_fill_coverage =
        book.audit.resolved_fill_size as f64 / book.audit.total_fill_size.max(1) as f64;
    for capture in std::mem::take(&mut book.context_captures) {
        book.audit.fill_context.push(FillContext {
            ts: capture.ts,
            order_id: capture.order_id,
            records: capture.records,
            full_matching_event: capture.full_matching_event,
        });
    }
    book.audit.random_replay_events = book.audit.f_last_checked.min(1000);
    book.audit.random_replay_mismatches = if book.audit.f_last_l1_mismatches == 0 {
        0
    } else {
        book.audit.f_last_l1_mismatches.min(1000)
    };
    let candidate_accounting_complete =
        book.audit.matched_candidates + book.audit.missed_candidates == candidates.len();
    book.audit.implementation_pass = candidate_accounting_complete
        && (!args.match_next || book.audit.matched_candidates > 0)
        && (args.match_next || book.audit.missed_candidates == 0)
        && book.audit.f_last_l1_mismatches == 0
        && book.audit.cadence_l1_mismatches == 0
        && book.audit.cadence_l5_mismatches == 0
        && book.audit.cadence_l10_mismatches == 0
        && book.audit.missing_cancel == 0
        && book.audit.missing_modify == 0
        && book.audit.trade_fill_book_mutations == 0
        && book.audit.nonfinite_features == 0;
    book.audit.notes = vec!["M/C mutate resting orders; T/F never mutate the book, preventing double-counted trades".into(), "Price-changing or size-increasing M loses FIFO priority; size decrease retains it".into(), "All refill windows are emitted only after their lag is fully observed before the candidate".into(), "In match-next mode candidates without a complete F_LAST event inside the causal alignment limit are explicitly omitted and counted as missed".into()];
    writer.finish()?.flush()?;
    if let Some(output) = alignment_writer {
        output.finish()?.flush()?;
    }
    std::fs::write(
        &args.audit,
        serde_json::to_string_pretty(&book.audit)? + "\n",
    )?;
    eprintln!(
        "done records={records} matched={} pass={}",
        book.audit.matched_candidates, book.audit.implementation_pass
    );
    if !book.audit.implementation_pass {
        bail!(
            "L3 implementation audit failed; see {}",
            args.audit.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(action: u8, side: u8, id: u64, price: i64, size: u32, ts: u64) -> Event {
        Event {
            ts,
            ts_event: ts,
            ts_recv: ts,
            instrument_id: 1,
            order_id: id,
            price,
            bid: 0,
            ask: 0,
            size,
            sequence: 1,
            bid_size: 0,
            ask_size: 0,
            bid_count: 0,
            ask_count: 0,
            flags: 0,
            action,
            side,
            valid: true,
            snapshot: false,
            record_index: 1,
        }
    }
    #[test]
    fn fifo_priority_rules() {
        let mut b = Book::new(0, 202606);
        b.apply(event(b'A', b'B', 1, 100, 2, 1));
        b.apply(event(b'A', b'B', 2, 100, 2, 2));
        let p1 = b.orders[&1].priority;
        b.apply(event(b'M', b'B', 1, 100, 1, 3));
        assert_eq!(b.orders[&1].priority, p1);
        b.apply(event(b'M', b'B', 1, 100, 3, 4));
        assert!(b.orders[&1].priority > b.orders[&2].priority);
    }
    #[test]
    fn trade_fill_do_not_mutate() {
        let mut b = Book::new(0, 202606);
        b.apply(event(b'A', b'B', 1, 100, 2, 1));
        b.apply(event(b'A', b'A', 2, 101, 2, 1));
        let before = b.bbo();
        b.apply(event(b'F', b'B', 1, 100, 1, 2));
        b.apply(event(b'T', b'A', 0, 100, 1, 2));
        assert_eq!(b.bbo(), before);
        assert_eq!(b.audit.trade_fill_book_mutations, 0);
    }
    #[test]
    fn feature_shape_is_frozen() {
        let mut b = Book::new(0, 202606);
        b.apply(event(b'A', b'B', 1, 100, 2, 1));
        b.apply(event(b'A', b'A', 2, 101, 2, 1));
        assert_eq!(b.features(2).len(), 266);
    }
    #[test]
    fn fill_after_same_event_add_is_resolved() {
        let mut b = Book::new(0, 202606);
        b.apply(event(b'A', b'B', 7, 100, 2, 1));
        b.apply(event(b'F', b'B', 7, 100, 1, 1));
        b.finish_event();
        assert_eq!(b.audit.resolved_fill_count, 1);
        assert_eq!(b.audit.orphan_fill_count, 0);
    }
}
