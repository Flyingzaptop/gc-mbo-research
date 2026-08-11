mod book;
mod format;

use anyhow::{Context, Result};
use book::Book;
use clap::{Parser, Subcommand};
use dbn::{
    MboMsg,
    decode::{DbnDecoder, DbnMetadata, DecodeRecordRef},
};
use format::{CadenceRow, EventRow, MAGIC_CADENCE, MAGIC_EVENT, write_header};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

const NS_SECOND: u64 = 1_000_000_000;
const NS_DAY: u64 = 86_400 * NS_SECOND;
const UNIX_EPOCH_JULIAN_DAY: i32 = 2_440_588;
const MAX_CADENCE_FILL_SECS: u64 = 300;

#[derive(Parser, Debug)]
#[command(version, about = "GC MBO event-level feature extractor")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Inspect {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },
    Extract {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 3)]
        zstd_level: i32,
        #[arg(long)]
        max_input_records: Option<u64>,
    },
}

#[derive(Debug, Default)]
struct SymbolTable {
    symbols: Vec<String>,
    ids: HashMap<String, u32>,
}

impl SymbolTable {
    fn intern(&mut self, symbol: &str) -> u32 {
        if let Some(id) = self.ids.get(symbol) {
            return *id;
        }
        let id = self.symbols.len() as u32;
        self.symbols.push(symbol.to_owned());
        self.ids.insert(symbol.to_owned(), id);
        id
    }
}

#[derive(Clone, Debug, Serialize)]
struct Selected {
    day: i64,
    date: String,
    symbol: String,
    symbol_code: u64,
    instrument_id: u32,
    source_volume_day: i64,
    previous_volume: u64,
}

fn is_gc_outright(symbol: &str) -> bool {
    let b = symbol.as_bytes();
    b.len() == 4
        && b[0] == b'G'
        && b[1] == b'C'
        && b"FGHJKMNQUVXZ".contains(&b[2])
        && b[3].is_ascii_digit()
}

fn pack_symbol(symbol: &str) -> u64 {
    let mut b = [0_u8; 8];
    let src = symbol.as_bytes();
    b[..src.len().min(8)].copy_from_slice(&src[..src.len().min(8)]);
    u64::from_le_bytes(b)
}

fn civil_from_days(day: i64) -> String {
    // Howard Hinnant's civil calendar conversion, day 0 = 1970-01-01.
    let z = day + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    y += if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

type Available = BTreeMap<i64, HashMap<u32, u32>>;
type Volumes = HashMap<(i64, u32), u64>;

fn scan_contracts(inputs: &[PathBuf]) -> Result<(SymbolTable, Available, Volumes)> {
    let mut symbols = SymbolTable::default();
    let mut available: Available = BTreeMap::new();
    let mut volumes: Volumes = HashMap::new();

    for input in inputs {
        let mut decoder = DbnDecoder::from_zstd_file(input)
            .with_context(|| format!("open {}", input.display()))?;
        let mut iid_to_sid = HashMap::<u32, u32>::new();

        for mapping in &decoder.metadata().mappings {
            if !is_gc_outright(&mapping.raw_symbol) {
                continue;
            }
            let sid = symbols.intern(&mapping.raw_symbol);
            for interval in &mapping.intervals {
                let Ok(iid) = interval.symbol.parse::<u32>() else {
                    continue;
                };
                iid_to_sid.insert(iid, sid);
                let start = i64::from(interval.start_date.to_julian_day() - UNIX_EPOCH_JULIAN_DAY);
                let end = i64::from(interval.end_date.to_julian_day() - UNIX_EPOCH_JULIAN_DAY);
                for day in start..end {
                    available.entry(day).or_default().insert(sid, iid);
                }
            }
        }

        let mut records = 0_u64;
        while let Some(rec) = decoder.decode_record_ref()? {
            records += 1;
            let Some(mbo) = rec.get::<MboMsg>() else {
                continue;
            };
            if mbo.action as u8 != b'T' {
                continue;
            }
            let Some(sid) = iid_to_sid.get(&mbo.hd.instrument_id) else {
                continue;
            };
            let day = (mbo.hd.ts_event / NS_DAY) as i64;
            *volumes.entry((day, *sid)).or_default() += u64::from(mbo.size);
        }
        eprintln!("scan {}: {records} records", input.display());
    }
    Ok((symbols, available, volumes))
}

fn make_schedule(
    symbols: &SymbolTable,
    available: &Available,
    volumes: &Volumes,
) -> BTreeMap<i64, Selected> {
    let mut out = BTreeMap::new();
    let mut latest_ranked: Vec<(u32, u64)> = Vec::new();
    let mut latest_volume_day = 0_i64;

    for (&day, day_available) in available {
        if let Some(&(sid, volume)) = latest_ranked
            .iter()
            .find(|(sid, _)| day_available.contains_key(sid))
        {
            let symbol = symbols.symbols[sid as usize].clone();
            out.insert(
                day,
                Selected {
                    day,
                    date: civil_from_days(day),
                    symbol_code: pack_symbol(&symbol),
                    symbol,
                    instrument_id: day_available[&sid],
                    source_volume_day: latest_volume_day,
                    previous_volume: volume,
                },
            );
        }

        let mut today: Vec<(u32, u64)> = volumes
            .iter()
            .filter_map(|(&(d, sid), &volume)| (d == day && volume > 0).then_some((sid, volume)))
            .collect();
        if !today.is_empty() {
            today.sort_unstable_by_key(|(_, volume)| std::cmp::Reverse(*volume));
            latest_ranked = today;
            latest_volume_day = day;
        }
    }
    out
}

#[derive(Debug, Default)]
struct PacketStats {
    add_bid: u64,
    add_ask: u64,
    cancel_bid: u64,
    cancel_ask: u64,
    modify_bid_delta: i64,
    modify_ask_delta: i64,
    trade_buy: u64,
    trade_sell: u64,
    trade_notional: f64,
    counts: [u32; 6], // A, C, M, T, F, all
}

impl PacketStats {
    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug, Default)]
struct ExtractState {
    selected: Option<Selected>,
    book: Book,
    book_ready: bool,
    current_sec: Option<u64>,
    event_idx: u64,
    session_volume: u64,
    session_notional: f64,
    anomalies: u32,
    packet: PacketStats,
}

impl ExtractState {
    fn select_contract(&mut self, selected: Selected) {
        let changed = self
            .selected
            .as_ref()
            .is_none_or(|current| current.instrument_id != selected.instrument_id);
        self.selected = Some(selected);
        if changed {
            self.book.clear();
            self.book_ready = false;
            self.current_sec = None;
            self.session_volume = 0;
            self.session_notional = 0.0;
            self.packet.clear();
        }
    }

    fn emit_current<W: Write>(&mut self, writer: &mut W) -> Result<()> {
        let (Some(sec), Some(selected), Some((bid_px, ask_px, _, _, _, _))) =
            (self.current_sec, self.selected.as_ref(), self.book.bbo())
        else {
            return Ok(());
        };
        if !self.book_ready || bid_px >= ask_px {
            return Ok(());
        }
        let d1 = self.book.depth(1);
        let d5 = self.book.depth(5);
        let d10 = self.book.depth(10);
        let clamp = |x: u64| x.min(u64::from(u32::MAX)) as u32;
        CadenceRow {
            ts: (sec + 1) * NS_SECOND,
            symbol: selected.symbol_code,
            event_end_idx: self.event_idx,
            bid_px,
            ask_px,
            session_notional: self.session_notional,
            session_volume: self.session_volume,
            instrument_id: selected.instrument_id,
            anomaly_count: self.anomalies,
            depth: [
                clamp(d1.bid_size),
                clamp(d1.ask_size),
                clamp(d1.bid_count),
                clamp(d1.ask_count),
                clamp(d5.bid_size),
                clamp(d5.ask_size),
                clamp(d5.bid_count),
                clamp(d5.ask_count),
                clamp(d10.bid_size),
                clamp(d10.ask_size),
                clamp(d10.bid_count),
                clamp(d10.ask_count),
            ],
            add_bid: self.packet.add_bid,
            add_ask: self.packet.add_ask,
            cancel_bid: self.packet.cancel_bid,
            cancel_ask: self.packet.cancel_ask,
            modify_bid_delta: self.packet.modify_bid_delta,
            modify_ask_delta: self.packet.modify_ask_delta,
            trade_buy: self.packet.trade_buy,
            trade_sell: self.packet.trade_sell,
            trade_notional: self.packet.trade_notional,
            counts: self.packet.counts,
            book_valid: 1,
        }
        .write(writer)
    }

    fn advance_to<W: Write>(&mut self, target_sec: u64, writer: &mut W) -> Result<()> {
        let Some(mut sec) = self.current_sec else {
            self.current_sec = Some(target_sec);
            return Ok(());
        };
        if target_sec <= sec {
            return Ok(());
        }
        if target_sec - sec > MAX_CADENCE_FILL_SECS {
            self.emit_current(writer)?;
            self.packet.clear();
            self.current_sec = Some(target_sec);
            return Ok(());
        }
        while sec < target_sec {
            self.emit_current(writer)?;
            self.packet.clear();
            sec += 1;
            self.current_sec = Some(sec);
        }
        Ok(())
    }
}

fn update_packet(state: &mut ExtractState, mbo: &MboMsg, old_size: u32, new_size: u32, side: u8) {
    if mbo.flags.is_snapshot() {
        return;
    }
    state.packet.counts[5] = state.packet.counts[5].saturating_add(1);
    match mbo.action as u8 {
        b'A' => {
            state.packet.counts[0] = state.packet.counts[0].saturating_add(1);
            if side == b'B' {
                state.packet.add_bid += u64::from(mbo.size)
            } else if side == b'A' {
                state.packet.add_ask += u64::from(mbo.size)
            }
        }
        b'C' => {
            state.packet.counts[1] = state.packet.counts[1].saturating_add(1);
            let qty = u64::from(old_size.saturating_sub(new_size));
            if side == b'B' {
                state.packet.cancel_bid += qty
            } else if side == b'A' {
                state.packet.cancel_ask += qty
            }
        }
        b'M' => {
            state.packet.counts[2] = state.packet.counts[2].saturating_add(1);
            let delta = i64::from(new_size) - i64::from(old_size);
            if side == b'B' {
                state.packet.modify_bid_delta += delta
            } else if side == b'A' {
                state.packet.modify_ask_delta += delta
            }
        }
        b'T' => {
            state.packet.counts[3] = state.packet.counts[3].saturating_add(1);
            if side == b'B' {
                state.packet.trade_buy += u64::from(mbo.size);
                state.packet.trade_notional += mbo.price as f64 * f64::from(mbo.size);
            } else if side == b'A' {
                state.packet.trade_sell += u64::from(mbo.size);
                state.packet.trade_notional += mbo.price as f64 * f64::from(mbo.size);
            }
            let notional = mbo.price as f64 * f64::from(mbo.size);
            state.session_volume += u64::from(mbo.size);
            state.session_notional += notional;
        }
        b'F' => state.packet.counts[4] = state.packet.counts[4].saturating_add(1),
        _ => {}
    }
}

fn extract_file(
    input: &Path,
    output_dir: &Path,
    schedule: &BTreeMap<i64, Selected>,
    zstd_level: i32,
    max_input_records: Option<u64>,
) -> Result<()> {
    let name = input
        .file_name()
        .context("input has no filename")?
        .to_string_lossy();
    let event_path = output_dir.join(format!("{name}.events.bin.zst"));
    let cadence_path = output_dir.join(format!("{name}.cadence.bin.zst"));
    let event_file = BufWriter::new(File::create(&event_path)?);
    let cadence_file = BufWriter::new(File::create(&cadence_path)?);
    let mut event_writer = zstd::stream::write::Encoder::new(event_file, zstd_level)?;
    let mut cadence_writer = zstd::stream::write::Encoder::new(cadence_file, zstd_level)?;
    write_header(&mut event_writer, MAGIC_EVENT, format::EVENT_ROW_SIZE)?;
    write_header(&mut cadence_writer, MAGIC_CADENCE, format::CADENCE_ROW_SIZE)?;

    let mut decoder = DbnDecoder::from_zstd_file(input)?;
    let mut state = ExtractState::default();
    let mut current_day: Option<i64> = None;
    let mut last_timeline_ts = 0_u64;
    let mut input_records = 0_u64;

    while let Some(rec) = decoder.decode_record_ref()? {
        input_records += 1;
        if max_input_records.is_some_and(|max| input_records > max) {
            break;
        }
        let Some(mbo) = rec.get::<MboMsg>() else {
            continue;
        };
        let raw_effective = if mbo.flags.is_snapshot() {
            mbo.ts_recv
        } else {
            mbo.hd.ts_event
        };
        let effective = raw_effective.max(last_timeline_ts);
        last_timeline_ts = effective;
        let day = (effective / NS_DAY) as i64;
        if current_day != Some(day) {
            if let Some(old_day) = current_day {
                state.advance_to(((old_day + 1) as u64) * 86_400, &mut cadence_writer)?;
            }
            current_day = Some(day);
            if let Some(selected) = schedule.get(&day) {
                state.select_contract(selected.clone());
            } else {
                state.selected = None;
                state.book.clear();
                state.book_ready = false;
            }
        }
        let Some((selected_iid, selected_symbol_code)) = state
            .selected
            .as_ref()
            .map(|selected| (selected.instrument_id, selected.symbol_code))
        else {
            continue;
        };
        if mbo.hd.instrument_id != selected_iid {
            continue;
        }

        state.advance_to(effective / NS_SECOND, &mut cadence_writer)?;

        if mbo.flags.is_maybe_bad_book() {
            state.book_ready = false;
            state.anomalies = state.anomalies.saturating_add(1);
        }
        let action = mbo.action as u8;
        let side = mbo.side as u8;
        if action == b'R' {
            state.book_ready = false;
            state.session_volume = 0;
            state.session_notional = 0.0;
        }
        let applied = state
            .book
            .apply(action, side, mbo.order_id, mbo.price, mbo.size);
        if applied.anomaly {
            state.anomalies = state.anomalies.saturating_add(1);
        }
        update_packet(
            &mut state,
            mbo,
            applied.old_size,
            applied.new_size,
            if applied.side == 0 {
                side
            } else {
                applied.side
            },
        );
        if mbo.flags.is_last()
            && !mbo.flags.is_maybe_bad_book()
            && (mbo.flags.is_snapshot() || state.book_ready || action == b'R')
        {
            state.book_ready = true;
        }

        let (bid_px, ask_px, bid_size, ask_size, bid_count, ask_count) =
            state.book.bbo().unwrap_or_default();
        let bbo_valid = state.book_ready && bid_px < ask_px;
        EventRow {
            effective_ts: effective,
            ts_event: mbo.hd.ts_event,
            ts_recv: mbo.ts_recv,
            symbol: selected_symbol_code,
            order_id: mbo.order_id,
            price: mbo.price,
            bid_px,
            ask_px,
            session_notional: state.session_notional,
            session_volume: state.session_volume,
            instrument_id: mbo.hd.instrument_id,
            size: mbo.size,
            sequence: mbo.sequence,
            ts_in_delta: mbo.ts_in_delta,
            bid_size,
            ask_size,
            bid_count,
            ask_count,
            anomaly_count: state.anomalies,
            flags: mbo.flags.raw(),
            action,
            side,
            channel_id: mbo.channel_id,
            book_valid: u8::from(bbo_valid),
            is_snapshot: u8::from(mbo.flags.is_snapshot()),
        }
        .write(&mut event_writer)?;
        state.event_idx += 1;
    }
    state.emit_current(&mut cadence_writer)?;
    event_writer.finish()?.flush()?;
    cadence_writer.finish()?.flush()?;
    eprintln!(
        "extract {}: input={input_records}, selected={}, events={}, cadence={}",
        input.display(),
        state
            .selected
            .as_ref()
            .map_or("none", |x| x.symbol.as_str()),
        state.event_idx,
        cadence_path.display(),
    );
    Ok(())
}

fn inspect(inputs: &[PathBuf]) -> Result<()> {
    for input in inputs {
        let decoder = DbnDecoder::from_zstd_file(input)?;
        let outright = decoder
            .metadata()
            .mappings
            .iter()
            .filter(|m| is_gc_outright(&m.raw_symbol))
            .count();
        println!(
            "{}: schema={:?}, outright={outright}, mappings={}",
            input.display(),
            decoder.metadata().schema,
            decoder.metadata().mappings.len()
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        Command::Inspect { mut inputs } => {
            inputs.sort();
            inspect(&inputs)
        }
        Command::Extract {
            mut inputs,
            output_dir,
            zstd_level,
            max_input_records,
        } => {
            inputs.sort();
            fs::create_dir_all(&output_dir)?;
            eprintln!("pass 1/2: active-contract volume scan");
            let (symbols, available, volumes) = scan_contracts(&inputs)?;
            let schedule = make_schedule(&symbols, &available, &volumes);
            fs::write(
                output_dir.join("contract_schedule.json"),
                serde_json::to_vec_pretty(&schedule.values().collect::<Vec<_>>())?,
            )?;
            eprintln!("schedule: {} UTC days", schedule.len());
            eprintln!("pass 2/2: event-level extraction");
            for input in inputs {
                extract_file(
                    &input,
                    &output_dir,
                    &schedule,
                    zstd_level,
                    max_input_records,
                )?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected(day: i64, instrument_id: u32) -> Selected {
        Selected {
            day,
            date: civil_from_days(day),
            symbol: "GCZ5".to_owned(),
            symbol_code: pack_symbol("GCZ5"),
            instrument_id,
            source_volume_day: day - 1,
            previous_volume: 1,
        }
    }

    #[test]
    fn contract_selection_preserves_same_book_and_clears_on_roll() {
        let mut state = ExtractState::default();
        state.select_contract(selected(1, 10));
        state.book.apply(b'A', b'B', 1, 3_000, 5);
        state.book.apply(b'A', b'A', 2, 3_001, 6);
        state.book_ready = true;
        state.session_volume = 7;

        state.select_contract(selected(2, 10));
        assert!(state.book.bbo().is_some());
        assert_eq!(state.session_volume, 7);

        state.select_contract(selected(3, 11));
        assert!(state.book.bbo().is_none());
        assert!(!state.book_ready);
        assert_eq!(state.session_volume, 0);
    }

    #[test]
    fn cadence_row_is_timestamped_after_its_event_packet() {
        let mut state = ExtractState::default();
        state.select_contract(selected(1, 10));
        state.book.apply(b'A', b'B', 1, 3_000, 5);
        state.book.apply(b'A', b'A', 2, 3_001, 6);
        state.book_ready = true;
        state.current_sec = Some(42);
        state.event_idx = 17;

        let mut bytes = Vec::new();
        state.emit_current(&mut bytes).unwrap();
        assert_eq!(bytes.len(), format::CADENCE_ROW_SIZE as usize);
        let ts = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let event_end_idx = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        assert_eq!(ts, 43 * NS_SECOND);
        assert_eq!(event_end_idx, 17);
    }
}
