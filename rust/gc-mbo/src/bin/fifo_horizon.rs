use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const ALIGNMENT_MAGIC: &[u8; 8] = b"GCL3A1\0\0";
const OUTPUT_MAGIC: &[u8; 8] = b"GCFIFO1\0";
const EVENT_SIZE: usize = 124;
const ALIGNMENT_SIZE: usize = 32;
const OUTPUT_ROW_SIZE: u32 = 784;
const HORIZONS_NS: [u64; 14] = [
    50_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
    1_000_000_000,
    2_000_000_000,
    5_000_000_000,
    10_000_000_000,
    30_000_000_000,
    60_000_000_000,
    120_000_000_000,
    300_000_000_000,
    600_000_000_000,
    1_800_000_000_000,
];
const LATENCIES_MS: [u32; 6] = [0, 50, 100, 250, 500, 1_000];

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    samples: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    audit: PathBuf,
    #[arg(long, default_value_t = 1_000_000_000)]
    max_book_age_ns: u64,
    #[arg(long, default_value_t = 3)]
    zstd_level: i32,
    #[arg(long)]
    use_sample_maker_levels: bool,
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

#[derive(Clone, Copy, Debug)]
struct Event {
    ts: u64,
    order_id: u64,
    price: i64,
    bid: i64,
    ask: i64,
    instrument_id: u32,
    size: u32,
    sequence: u32,
    flags: u8,
    action: u8,
    side: u8,
    channel_id: u8,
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
            sequence: u32_at(bytes, 88),
            flags: bytes[116],
            action: bytes[117],
            side: bytes[118],
            channel_id: bytes[119],
            valid: bytes[120] == 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    signal_ts: u64,
    maker_bid: i64,
    maker_ask: i64,
}

fn read_samples(path: &PathBuf) -> Result<Vec<Sample>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(file)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != ALIGNMENT_MAGIC
        || u32_at(&header, 8) != ALIGNMENT_SIZE as u32
        || u32_at(&header, 12) != 1
    {
        bail!("bad alignment header");
    }
    let mut samples = Vec::new();
    let mut row = [0u8; ALIGNMENT_SIZE];
    loop {
        match reader.read_exact(&mut row) {
            Ok(()) => samples.push(Sample {
                // The L3 feature vector was emitted after this complete event.
                signal_ts: u64_at(&row, 8),
                maker_bid: i64_at(&row, 16),
                maker_ask: i64_at(&row, 24),
            }),
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
    }
    if samples.windows(2).any(|pair| pair[1].signal_ts < pair[0].signal_ts) {
        bail!("sample timestamps are not sorted");
    }
    Ok(samples)
}

#[derive(Clone, Copy, Debug)]
struct Order {
    side: u8,
    price: i64,
    size: u32,
    priority: u64,
}

#[derive(Default)]
struct Level {
    size: u64,
    ids: BTreeSet<(u64, u64)>,
}

#[derive(Default)]
struct Book {
    orders: HashMap<u64, Order>,
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
    priority: u64,
    instrument_id: Option<u32>,
    valid: bool,
    last_ts: u64,
    duplicate_add: u64,
    missing_cancel: u64,
    missing_modify: u64,
    generation: u32,
}

impl Book {
    fn levels(&self, side: u8) -> &BTreeMap<i64, Level> {
        if side == b'B' { &self.bids } else { &self.asks }
    }

    fn levels_mut(&mut self, side: u8) -> &mut BTreeMap<i64, Level> {
        if side == b'B' { &mut self.bids } else { &mut self.asks }
    }

    fn insert_level(&mut self, id: u64, order: Order) {
        let level = self.levels_mut(order.side).entry(order.price).or_default();
        level.size += u64::from(order.size);
        level.ids.insert((order.priority, id));
    }

    fn remove_level(&mut self, id: u64, order: Order) {
        let levels = self.levels_mut(order.side);
        if let Some(level) = levels.get_mut(&order.price) {
            level.size = level.size.saturating_sub(u64::from(order.size));
            level.ids.remove(&(order.priority, id));
            if level.ids.is_empty() {
                levels.remove(&order.price);
            }
        }
    }

    fn clear(&mut self) {
        self.orders.clear();
        self.bids.clear();
        self.asks.clear();
        self.valid = false;
        self.generation = self.generation.wrapping_add(1);
    }

    fn bbo(&self) -> Option<(i64, i64)> {
        let bid = *self.bids.keys().next_back()?;
        let ask = *self.asks.keys().next()?;
        (self.valid && bid < ask).then_some((bid, ask))
    }

    fn queue(&self, side: u8, price: i64) -> (u64, u32, u64) {
        let Some(level) = self.levels(side).get(&price) else {
            return (0, 0, self.priority);
        };
        (level.size, level.ids.len() as u32, self.priority)
    }

    fn first_priority(&self, side: u8, price: i64) -> Option<u64> {
        self.levels(side)
            .get(&price)
            .and_then(|level| level.ids.first().map(|(priority, _)| *priority))
    }

    fn apply(&mut self, event: Event, tombstones: &mut HashMap<u64, Order>) -> Option<Order> {
        match event.action {
            b'R' => self.clear(),
            b'A' => {
                if let Some(old) = self.orders.remove(&event.order_id) {
                    self.duplicate_add += 1;
                    self.remove_level(event.order_id, old);
                }
                self.priority += 1;
                let order = Order {
                    side: event.side,
                    price: event.price,
                    size: event.size,
                    priority: self.priority,
                };
                self.orders.insert(event.order_id, order);
                self.insert_level(event.order_id, order);
            }
            b'C' => {
                if let Some(mut order) = self.orders.remove(&event.order_id) {
                    tombstones.entry(event.order_id).or_insert(order);
                    self.remove_level(event.order_id, order);
                    order.size = order.size.saturating_sub(event.size.min(order.size));
                    if order.size > 0 {
                        self.orders.insert(event.order_id, order);
                        self.insert_level(event.order_id, order);
                    }
                } else {
                    self.missing_cancel += 1;
                }
            }
            b'M' => {
                if let Some(mut order) = self.orders.remove(&event.order_id) {
                    tombstones.entry(event.order_id).or_insert(order);
                    self.remove_level(event.order_id, order);
                    let loses_priority = order.side != event.side
                        || order.price != event.price
                        || event.size > order.size;
                    if loses_priority {
                        self.priority += 1;
                        order.priority = self.priority;
                    }
                    order.side = event.side;
                    order.price = event.price;
                    order.size = event.size;
                    self.orders.insert(event.order_id, order);
                    self.insert_level(event.order_id, order);
                } else {
                    self.missing_modify += 1;
                    self.priority += 1;
                    let order = Order {
                        side: event.side,
                        price: event.price,
                        size: event.size,
                        priority: self.priority,
                    };
                    self.orders.insert(event.order_id, order);
                    self.insert_level(event.order_id, order);
                }
            }
            b'F' => return self.orders.get(&event.order_id).copied().or_else(|| tombstones.get(&event.order_id).copied()),
            _ => {}
        }
        None
    }
}

#[derive(Clone)]
struct OutputRow {
    sample_index: u32,
    latency_ms: u32,
    signal_ts: u64,
    arrival_ts: u64,
    entry_bid: i64,
    entry_ask: i64,
    bid_price: i64,
    ask_price: i64,
    bid_ahead_qty: u32,
    ask_ahead_qty: u32,
    bid_ahead_orders: u32,
    ask_ahead_orders: u32,
    bid_fill_ts: u64,
    ask_fill_ts: u64,
    invalidation_ts: u64,
    target_valid_mask: u16,
    bid_markout_valid_mask: u16,
    ask_markout_valid_mask: u16,
    entry_valid: u8,
    instrument_id: u32,
    book_generation: u32,
    target_bid: [i64; HORIZONS_NS.len()],
    target_ask: [i64; HORIZONS_NS.len()],
    bid_markout_bid: [i64; HORIZONS_NS.len()],
    bid_markout_ask: [i64; HORIZONS_NS.len()],
    ask_markout_bid: [i64; HORIZONS_NS.len()],
    ask_markout_ask: [i64; HORIZONS_NS.len()],
}

impl OutputRow {
    fn new(sample_index: usize, latency_ms: u32, signal_ts: u64) -> Self {
        Self {
            sample_index: sample_index as u32,
            latency_ms,
            signal_ts,
            arrival_ts: signal_ts + u64::from(latency_ms) * 1_000_000,
            entry_bid: 0,
            entry_ask: 0,
            bid_price: 0,
            ask_price: 0,
            bid_ahead_qty: 0,
            ask_ahead_qty: 0,
            bid_ahead_orders: 0,
            ask_ahead_orders: 0,
            bid_fill_ts: 0,
            ask_fill_ts: 0,
            invalidation_ts: 0,
            target_valid_mask: 0,
            bid_markout_valid_mask: 0,
            ask_markout_valid_mask: 0,
            entry_valid: 0,
            instrument_id: 0,
            book_generation: 0,
            target_bid: [0; HORIZONS_NS.len()],
            target_ask: [0; HORIZONS_NS.len()],
            bid_markout_bid: [0; HORIZONS_NS.len()],
            bid_markout_ask: [0; HORIZONS_NS.len()],
            ask_markout_bid: [0; HORIZONS_NS.len()],
            ask_markout_ask: [0; HORIZONS_NS.len()],
        }
    }

    fn write<W: Write>(&self, writer: &mut W) -> Result<()> {
        writer.write_all(&self.sample_index.to_le_bytes())?;
        writer.write_all(&self.latency_ms.to_le_bytes())?;
        writer.write_all(&self.signal_ts.to_le_bytes())?;
        writer.write_all(&self.arrival_ts.to_le_bytes())?;
        writer.write_all(&self.entry_bid.to_le_bytes())?;
        writer.write_all(&self.entry_ask.to_le_bytes())?;
        writer.write_all(&self.bid_price.to_le_bytes())?;
        writer.write_all(&self.ask_price.to_le_bytes())?;
        writer.write_all(&self.bid_ahead_qty.to_le_bytes())?;
        writer.write_all(&self.ask_ahead_qty.to_le_bytes())?;
        writer.write_all(&self.bid_ahead_orders.to_le_bytes())?;
        writer.write_all(&self.ask_ahead_orders.to_le_bytes())?;
        writer.write_all(&self.bid_fill_ts.to_le_bytes())?;
        writer.write_all(&self.ask_fill_ts.to_le_bytes())?;
        writer.write_all(&self.invalidation_ts.to_le_bytes())?;
        writer.write_all(&self.target_valid_mask.to_le_bytes())?;
        writer.write_all(&self.bid_markout_valid_mask.to_le_bytes())?;
        writer.write_all(&self.ask_markout_valid_mask.to_le_bytes())?;
        writer.write_all(&[self.entry_valid, 0])?;
        writer.write_all(&self.instrument_id.to_le_bytes())?;
        writer.write_all(&self.book_generation.to_le_bytes())?;
        for value in self.target_bid {
            writer.write_all(&value.to_le_bytes())?;
        }
        for value in self.target_ask {
            writer.write_all(&value.to_le_bytes())?;
        }
        for values in [
            self.bid_markout_bid,
            self.bid_markout_ask,
            self.ask_markout_bid,
            self.ask_markout_ask,
        ] {
            for value in values {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Placement {
    row: usize,
    side: u8,
    price: i64,
    boundary_priority: u64,
    expires_ts: u64,
    active: bool,
    front_ready: bool,
}

#[derive(Clone, Copy)]
struct Arrival {
    ts: u64,
    row: usize,
}

#[derive(Clone, Copy)]
struct Target {
    ts: u64,
    row: usize,
    horizon: usize,
}

#[derive(Default, Serialize)]
struct Audit {
    records: u64,
    samples: usize,
    scenario_rows: usize,
    activated_rows: usize,
    stale_or_invalid_entries: usize,
    bid_fills: usize,
    ask_fills: usize,
    resets_or_contract_changes: u64,
    bbo_mismatches: u64,
    duplicate_add: u64,
    missing_cancel: u64,
    missing_modify: u64,
    targeted_bid_skips: usize,
    targeted_ask_skips: usize,
    sequence_regressions: u64,
    sequence_jumps: u64,
    output_row_size: u32,
    implementation_pass: bool,
    notes: Vec<String>,
}

struct Simulator {
    book: Book,
    rows: Vec<OutputRow>,
    arrivals: Vec<Arrival>,
    targets: Vec<Target>,
    markouts: BinaryHeap<Reverse<(u64, usize, u8, usize)>>,
    arrival_cursor: usize,
    target_cursor: usize,
    placements: Vec<Placement>,
    row_placements: Vec<(usize, usize)>,
    active_by_level: HashMap<(u8, i64), Vec<usize>>,
    max_book_age_ns: u64,
    audit: Audit,
    last_sequence: HashMap<(u32, u8), u32>,
    requested_levels: Vec<(i64, i64)>,
    targeted_levels: bool,
}

impl Simulator {
    fn new(samples: &[Sample], max_book_age_ns: u64, targeted_levels: bool) -> Self {
        let mut rows = Vec::with_capacity(samples.len() * LATENCIES_MS.len());
        let mut arrivals = Vec::with_capacity(rows.capacity());
        let mut targets = Vec::with_capacity(rows.capacity() * HORIZONS_NS.len());
        let mut requested_levels = Vec::with_capacity(rows.capacity());
        for (sample_index, sample) in samples.iter().enumerate() {
            for latency_ms in LATENCIES_MS {
                let row_index = rows.len();
                let row = OutputRow::new(sample_index, latency_ms, sample.signal_ts);
                arrivals.push(Arrival { ts: row.arrival_ts, row: row_index });
                for (horizon, offset) in HORIZONS_NS.iter().enumerate() {
                    targets.push(Target {
                        ts: row.arrival_ts + *offset,
                        row: row_index,
                        horizon,
                    });
                }
                rows.push(row);
                requested_levels.push((sample.maker_bid, sample.maker_ask));
            }
        }
        arrivals.sort_by_key(|item| item.ts);
        targets.sort_by_key(|item| item.ts);
        Self {
            book: Book::default(),
            row_placements: vec![(usize::MAX, usize::MAX); rows.len()],
            rows,
            arrivals,
            targets,
            markouts: BinaryHeap::new(),
            arrival_cursor: 0,
            target_cursor: 0,
            placements: Vec::new(),
            active_by_level: HashMap::new(),
            max_book_age_ns,
            audit: Audit::default(),
            last_sequence: HashMap::new(),
            requested_levels,
            targeted_levels,
        }
    }

    fn book_fresh(&self, timestamp: u64) -> bool {
        self.book.bbo().is_some()
            && self.book.last_ts <= timestamp
            && timestamp - self.book.last_ts <= self.max_book_age_ns
    }

    fn activate_one(&mut self, row_index: usize, timestamp: u64) {
        if !self.book_fresh(timestamp) {
            self.audit.stale_or_invalid_entries += 1;
            return;
        }
        let (bid, ask) = self.book.bbo().unwrap();
        let (requested_bid, requested_ask) = self.requested_levels[row_index];
        let bid_price = if self.targeted_levels {
            (requested_bid > 0 && requested_bid == bid).then_some(requested_bid)
        } else {
            Some(bid)
        };
        let ask_price = if self.targeted_levels {
            (requested_ask > 0 && requested_ask == ask).then_some(requested_ask)
        } else {
            Some(ask)
        };
        if self.targeted_levels && requested_bid > 0 && bid_price.is_none() {
            self.audit.targeted_bid_skips += 1;
        }
        if self.targeted_levels && requested_ask > 0 && ask_price.is_none() {
            self.audit.targeted_ask_skips += 1;
        }
        let (bid_qty, bid_orders, bid_boundary) = bid_price
            .map(|price| self.book.queue(b'B', price))
            .unwrap_or((0, 0, 0));
        let (ask_qty, ask_orders, ask_boundary) = ask_price
            .map(|price| self.book.queue(b'A', price))
            .unwrap_or((0, 0, 0));
        let row = &mut self.rows[row_index];
        row.entry_valid = 1;
        row.instrument_id = self.book.instrument_id.unwrap_or_default();
        row.book_generation = self.book.generation;
        row.entry_bid = bid;
        row.entry_ask = ask;
        row.bid_price = bid_price.unwrap_or(0);
        row.ask_price = ask_price.unwrap_or(0);
        row.bid_ahead_qty = bid_qty.min(u64::from(u32::MAX)) as u32;
        row.ask_ahead_qty = ask_qty.min(u64::from(u32::MAX)) as u32;
        row.bid_ahead_orders = bid_orders;
        row.ask_ahead_orders = ask_orders;
        let expires_ts = row.arrival_ts
            + HORIZONS_NS[HORIZONS_NS.len() - 1]
            + u64::from(row.latency_ms) * 1_000_000;

        let bid_id = if let Some(price) = bid_price {
            let id = self.placements.len();
            self.placements.push(Placement {
                row: row_index, side: b'B', price, boundary_priority: bid_boundary,
                expires_ts, active: true, front_ready: false,
            });
            self.active_by_level.entry((b'B', price)).or_default().push(id);
            id
        } else {
            usize::MAX
        };
        let ask_id = if let Some(price) = ask_price {
            let id = self.placements.len();
            self.placements.push(Placement {
                row: row_index, side: b'A', price, boundary_priority: ask_boundary,
                expires_ts, active: true, front_ready: false,
            });
            self.active_by_level.entry((b'A', price)).or_default().push(id);
            id
        } else {
            usize::MAX
        };
        self.row_placements[row_index] = (bid_id, ask_id);
        self.audit.activated_rows += 1;
    }

    fn activate_before(&mut self, timestamp: u64, include_equal: bool) {
        while self.arrival_cursor < self.arrivals.len() {
            let arrival = self.arrivals[self.arrival_cursor];
            if arrival.ts > timestamp || (!include_equal && arrival.ts == timestamp) {
                break;
            }
            self.activate_one(arrival.row, arrival.ts);
            self.arrival_cursor += 1;
        }
    }

    fn emit_target(&mut self, target: Target) {
        let fresh = self.book_fresh(target.ts);
        let bbo = self.book.bbo();
        let row = &mut self.rows[target.row];
        if row.entry_valid == 0
            || target.ts < row.arrival_ts
            || row.invalidation_ts != 0 && row.invalidation_ts <= target.ts
            || self.book.instrument_id != Some(row.instrument_id)
            || self.book.generation != row.book_generation
            || !fresh
        {
            return;
        }
        if let Some((bid, ask)) = bbo {
            row.target_bid[target.horizon] = bid;
            row.target_ask[target.horizon] = ask;
            row.target_valid_mask |= 1u16 << target.horizon;
        }
        if target.horizon == HORIZONS_NS.len() - 1 {
            let (bid_id, ask_id) = self.row_placements[target.row];
            for placement_id in [bid_id, ask_id] {
                if placement_id != usize::MAX {
                    self.placements[placement_id].active = false;
                }
            }
        }
    }

    fn emit_markout(&mut self, timestamp: u64, row_index: usize, side: u8, horizon: usize) {
        let fresh = self.book_fresh(timestamp);
        let bbo = self.book.bbo();
        let row = &mut self.rows[row_index];
        if row.entry_valid == 0
            || row.invalidation_ts != 0 && row.invalidation_ts <= timestamp
            || self.book.instrument_id != Some(row.instrument_id)
            || self.book.generation != row.book_generation
            || !fresh
        {
            return;
        }
        if let Some((bid, ask)) = bbo {
            if side == b'B' {
                row.bid_markout_bid[horizon] = bid;
                row.bid_markout_ask[horizon] = ask;
                row.bid_markout_valid_mask |= 1u16 << horizon;
            } else {
                row.ask_markout_bid[horizon] = bid;
                row.ask_markout_ask[horizon] = ask;
                row.ask_markout_valid_mask |= 1u16 << horizon;
            }
        }
    }

    fn markouts_before(&mut self, timestamp: u64, include_equal: bool) {
        while let Some(Reverse((deadline, row, side, horizon))) = self.markouts.peek().copied() {
            if deadline > timestamp || (!include_equal && deadline == timestamp) {
                break;
            }
            self.markouts.pop();
            self.emit_markout(deadline, row, side, horizon);
        }
    }

    fn targets_before(&mut self, timestamp: u64, include_equal: bool) {
        while self.target_cursor < self.targets.len() {
            let target = self.targets[self.target_cursor];
            if target.ts > timestamp || (!include_equal && target.ts == timestamp) {
                break;
            }
            self.emit_target(target);
            self.target_cursor += 1;
        }
    }

    fn invalidate_active(&mut self, timestamp: u64) {
        for placement in &mut self.placements {
            if placement.active {
                let row = &mut self.rows[placement.row];
                if row.invalidation_ts == 0 {
                    row.invalidation_ts = timestamp;
                }
                placement.active = false;
            }
        }
        self.active_by_level.clear();
        self.audit.resets_or_contract_changes += 1;
    }

    fn fill_level(
        &mut self,
        key: (u8, i64),
        timestamp: u64,
        behind_priorities: &[u64],
        traded: bool,
    ) {
        let Some(ids) = self.active_by_level.remove(&key) else {
            return;
        };
        let mut retained = Vec::with_capacity(ids.len());
        let mut filled = Vec::new();
        for placement_id in ids {
            let placement = &mut self.placements[placement_id];
            if !placement.active || timestamp > placement.expires_ts {
                placement.active = false;
                continue;
            }
            let behind_fill = behind_priorities
                .iter()
                .any(|priority| *priority > placement.boundary_priority);
            let reached_front = traded && placement.front_ready;
            if behind_fill || reached_front {
                let row = &mut self.rows[placement.row];
                if placement.side == b'B' {
                    row.bid_fill_ts = timestamp;
                    self.audit.bid_fills += 1;
                } else {
                    row.ask_fill_ts = timestamp;
                    self.audit.ask_fills += 1;
                }
                filled.push((placement.row, placement.side));
                placement.active = false;
            } else {
                placement.front_ready |= self
                    .book
                    .first_priority(placement.side, placement.price)
                    .is_none_or(|priority| priority > placement.boundary_priority);
                retained.push(placement_id);
            }
        }
        if !retained.is_empty() {
            self.active_by_level.insert(key, retained);
        }
        for (row, side) in filled {
            for (horizon, offset) in HORIZONS_NS.iter().enumerate() {
                self.markouts.push(Reverse((timestamp + *offset, row, side, horizon)));
            }
        }
    }

    fn mark_front_before_trade(&mut self, key: (u8, i64)) {
        let Some(ids) = self.active_by_level.get(&key) else {
            return;
        };
        for placement_id in ids {
            let placement = &mut self.placements[*placement_id];
            if placement.active {
                placement.front_ready |= self
                    .book
                    .first_priority(placement.side, placement.price)
                    .is_none_or(|priority| priority > placement.boundary_priority);
            }
        }
    }

    fn process_group(&mut self, group: &[Event]) {
        if group.is_empty() {
            return;
        }
        let timestamp = group[0].ts;
        self.activate_before(timestamp, false);
        self.targets_before(timestamp, false);
        self.markouts_before(timestamp, false);

        let instrument = group[0].instrument_id;
        if self.book.instrument_id.is_some_and(|current| current != instrument) {
            self.invalidate_active(timestamp);
            self.book.clear();
        }
        self.book.instrument_id = Some(instrument);

        let mut tombstones = HashMap::new();
        let mut behind: HashMap<(u8, i64), Vec<u64>> = HashMap::new();
        let mut traded: HashSet<(u8, i64)> = HashSet::new();
        for event in group {
            if event.action == b'T' && event.price > 0 && event.size > 0 && matches!(event.side, b'B' | b'A') {
                let passive_side = if event.side == b'B' { b'A' } else { b'B' };
                self.mark_front_before_trade((passive_side, event.price));
            }
        }
        for event in group {
            let key = (event.instrument_id, event.channel_id);
            if let Some(previous) = self.last_sequence.insert(key, event.sequence) {
                if event.sequence < previous {
                    self.audit.sequence_regressions += 1;
                } else if event.sequence > previous.saturating_add(1) {
                    self.audit.sequence_jumps += 1;
                }
            }
            if event.action == b'R' {
                self.invalidate_active(timestamp);
            }
            let resolved_fill = self.book.apply(*event, &mut tombstones);
            if event.action == b'F' {
                if let Some(order) = resolved_fill {
                    behind.entry((order.side, order.price)).or_default().push(order.priority);
                }
            } else if event.action == b'T'
                && event.price > 0
                && event.size > 0
                && matches!(event.side, b'B' | b'A')
            {
                let passive_side = if event.side == b'B' { b'A' } else { b'B' };
                traded.insert((passive_side, event.price));
            }
        }
        let last = group.last().unwrap();
        self.book.valid = last.valid;
        self.book.last_ts = timestamp;
        if last.valid && last.bid > 0 && last.ask > last.bid && self.book.bbo() != Some((last.bid, last.ask)) {
            self.audit.bbo_mismatches += 1;
        }

        let mut touched: HashSet<(u8, i64)> = traded.clone();
        touched.extend(behind.keys().copied());
        for key in touched {
            self.fill_level(
                key,
                timestamp,
                behind.get(&key).map(Vec::as_slice).unwrap_or(&[]),
                traded.contains(&key),
            );
        }

        // Equal timestamps are conservatively behind all historical events in
        // the matching event. They cannot claim a fill from that same event.
        self.activate_before(timestamp, true);
        self.targets_before(timestamp, true);
        self.markouts_before(timestamp, true);
    }

    fn finish(mut self, final_ts: u64) -> (Vec<OutputRow>, Audit) {
        self.activate_before(final_ts, true);
        self.targets_before(final_ts, true);
        self.markouts_before(final_ts, true);
        self.audit.duplicate_add = self.book.duplicate_add;
        self.audit.missing_cancel = self.book.missing_cancel;
        self.audit.missing_modify = self.book.missing_modify;
        self.audit.output_row_size = OUTPUT_ROW_SIZE;
        self.audit.implementation_pass = self.audit.bbo_mismatches == 0
            && self.audit.missing_cancel == 0
            && self.audit.missing_modify == 0;
        self.audit.notes = vec![
            "One-lot passive orders enter at the back of the exact reconstructed FIFO level".into(),
            "A conservative fill requires either a historical behind-order fill or a later matching event trade after all ahead priority disappeared".into(),
            "F/T records never mutate the historical book; C/M carry the visible quantity change".into(),
            "Taker targets are measured from exchange arrival; passive markouts are measured from actual fill time".into(),
            "Targets use the last valid event-time BBO at or before the deadline with a one-second staleness limit".into(),
            "Order size is exactly one GC contract, hence partial fills are impossible; cancel race, fees, rebates, and impact are applied downstream".into(),
            "Sequence jumps/regressions are diagnostic only: filtering one instrument destroys channel-sequence continuity".into(),
        ];
        (self.rows, self.audit)
    }
}

fn write_header<W: Write>(writer: &mut W) -> Result<()> {
    writer.write_all(OUTPUT_MAGIC)?;
    writer.write_all(&OUTPUT_ROW_SIZE.to_le_bytes())?;
    writer.write_all(&2u32.to_le_bytes())?;
    writer.write_all(&(HORIZONS_NS.len() as u32).to_le_bytes())?;
    writer.write_all(&(LATENCIES_MS.len() as u32).to_le_bytes())?;
    for value in LATENCIES_MS {
        writer.write_all(&value.to_le_bytes())?;
    }
    for value in HORIZONS_NS {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let samples = read_samples(&args.samples)?;
    let mut simulator = Simulator::new(&samples, args.max_book_age_ns, args.use_sample_maker_levels);
    simulator.audit.samples = samples.len();
    simulator.audit.scenario_rows = simulator.rows.len();

    let file = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(file)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC
        || u32_at(&header, 8) != EVENT_SIZE as u32
        || u32_at(&header, 12) != 1
    {
        bail!("bad event header");
    }

    let mut bytes = [0u8; EVENT_SIZE];
    let mut group = Vec::new();
    let mut records = 0u64;
    let mut final_ts = 0u64;
    loop {
        match reader.read_exact(&mut bytes) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
        records += 1;
        let event = Event::parse(&bytes);
        final_ts = event.ts;
        group.push(event);
        if event.flags & 128 != 0 {
            simulator.process_group(&group);
            group.clear();
        }
        if records.is_multiple_of(25_000_000) {
            eprintln!(
                "records={} arrivals={}/{} targets={}/{}",
                records,
                simulator.arrival_cursor,
                simulator.arrivals.len(),
                simulator.target_cursor,
                simulator.targets.len()
            );
        }
    }
    if !group.is_empty() {
        simulator.process_group(&group);
    }
    simulator.audit.records = records;
    let (rows, audit) = simulator.finish(final_ts);

    let output_file = File::create(&args.output)?;
    let mut writer = zstd::stream::write::Encoder::new(BufWriter::new(output_file), args.zstd_level)?;
    write_header(&mut writer)?;
    for row in &rows {
        row.write(&mut writer)?;
    }
    writer.finish()?.flush()?;
    std::fs::write(&args.audit, serde_json::to_vec_pretty(&audit)?)?;
    eprintln!(
        "done records={} samples={} rows={} activated={} bid_fills={} ask_fills={} pass={}",
        audit.records,
        audit.samples,
        audit.scenario_rows,
        audit.activated_rows,
        audit.bid_fills,
        audit.ask_fills,
        audit.implementation_pass
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(action: u8, side: u8, id: u64, price: i64, size: u32) -> Event {
        Event {
            ts: 1,
            order_id: id,
            price,
            bid: 100,
            ask: 101,
            instrument_id: 1,
            size,
            sequence: 1,
            flags: 128,
            action,
            side,
            channel_id: 0,
            valid: true,
        }
    }

    #[test]
    fn size_decrease_keeps_priority_and_increase_loses_it() {
        let mut book = Book::default();
        let mut tombstones = HashMap::new();
        book.apply(event(b'A', b'B', 1, 100, 5), &mut tombstones);
        let original = book.orders[&1].priority;
        book.apply(event(b'M', b'B', 1, 100, 4), &mut tombstones);
        assert_eq!(book.orders[&1].priority, original);
        book.apply(event(b'M', b'B', 1, 100, 6), &mut tombstones);
        assert!(book.orders[&1].priority > original);
    }

    #[test]
    fn output_row_size_is_frozen() {
        let row = OutputRow::new(0, 50, 1);
        let mut bytes = Vec::new();
        row.write(&mut bytes).unwrap();
        assert_eq!(bytes.len(), OUTPUT_ROW_SIZE as usize);
    }

    #[test]
    fn behind_fill_crosses_synthetic_fifo_position() {
        let samples = [Sample { signal_ts: 1, maker_bid: 0, maker_ask: 0 }];
        let mut simulator = Simulator::new(&samples, 1_000_000_000, false);
        simulator.book.valid = true;
        simulator.book.last_ts = 1;
        simulator.book.apply(event(b'A', b'B', 1, 100, 1), &mut HashMap::new());
        simulator.book.apply(event(b'A', b'A', 2, 101, 1), &mut HashMap::new());
        simulator.activate_one(0, 1);
        let bid_placement = simulator.row_placements[0].0;
        let boundary = simulator.placements[bid_placement].boundary_priority;
        simulator.fill_level((b'B', 100), 2, &[boundary + 1], false);
        assert_eq!(simulator.rows[0].bid_fill_ts, 2);
    }

    #[test]
    fn queue_depletion_trade_does_not_fill_until_later_event() {
        let samples = [Sample { signal_ts: 1, maker_bid: 0, maker_ask: 0 }];
        let mut simulator = Simulator::new(&samples, 1_000_000_000, false);
        simulator.book.valid = true;
        simulator.book.last_ts = 1;
        simulator.book.apply(event(b'A', b'B', 1, 100, 1), &mut HashMap::new());
        simulator.book.apply(event(b'A', b'A', 2, 101, 1), &mut HashMap::new());
        simulator.activate_one(0, 1);
        simulator.book.apply(event(b'C', b'B', 1, 100, 1), &mut HashMap::new());
        simulator.fill_level((b'B', 100), 2, &[], true);
        assert_eq!(simulator.rows[0].bid_fill_ts, 0);
        simulator.fill_level((b'B', 100), 3, &[], true);
        assert_eq!(simulator.rows[0].bid_fill_ts, 3);
    }
}
