use anyhow::{Context, Result, bail};
use clap::Parser;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const EVENT_SIZE: usize = 124;
const PRICE_SCALE: f64 = 1_000_000_000.0;
const MULTIPLIER: f64 = 100.0;
const ROUND_TRIP_COST: f64 = 5.0;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    ledger: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    curve: Option<PathBuf>,
    #[arg(long, default_value_t = 5_000)]
    curve_interval_ms: u64,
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

#[derive(Clone)]
struct Trade {
    group_id: String,
    fill_ts: u64,
    exit_ts: u64,
    side: i8,
    entry_raw: i64,
    expected_net: f64,
    completed: bool,
}

fn read_ledger(path: &PathBuf) -> Result<Vec<Trade>> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    let header = lines.next().context("empty ledger")??;
    let columns: Vec<&str> = header.split(',').collect();
    let col = |name: &str| columns.iter().position(|item| *item == name).with_context(|| format!("missing {name}"));
    let group_i = col("group_id")?;
    let fill_i = col("fill_ts")?;
    let exit_i = col("exit_ts")?;
    let side_i = col("side")?;
    let entry_i = col("entry_raw")?;
    let net_i = col("net_usd")?;
    let mut output = Vec::new();
    for line in lines {
        let fields: Vec<String> = line?.split(',').map(str::to_owned).collect();
        output.push(Trade {
            group_id: fields[group_i].clone(),
            fill_ts: fields[fill_i].parse()?,
            exit_ts: fields[exit_i].parse()?,
            side: fields[side_i].parse()?,
            entry_raw: fields[entry_i].parse()?,
            expected_net: fields[net_i].parse()?,
            completed: false,
        });
    }
    output.sort_by_key(|trade| trade.fill_ts);
    Ok(output)
}

#[derive(Default)]
struct Portfolio {
    realized: f64,
    peak_mtm: f64,
    max_drawdown: f64,
    observations: u64,
    trades: u64,
    arithmetic_mismatches: u64,
    max_abs_exit_error: f64,
    last_curve_ts: u64,
}

impl Portfolio {
    fn mark(&mut self, equity: f64) {
        self.observations += 1;
        self.max_drawdown = self.max_drawdown.min(equity - self.peak_mtm);
        self.peak_mtm = self.peak_mtm.max(equity);
    }

    fn close(&mut self, expected_net: f64, observed_net: f64) {
        let error = (expected_net - observed_net).abs();
        self.max_abs_exit_error = self.max_abs_exit_error.max(error);
        if error > 1e-6 {
            self.arithmetic_mismatches += 1;
        }
        self.realized += expected_net;
        self.trades += 1;
        self.mark(self.realized);
    }
}

fn gross(side: i8, entry: i64, bid: i64, ask: i64) -> f64 {
    let exit = if side > 0 { bid } else { ask };
    let delta = if side > 0 { exit - entry } else { entry - exit };
    delta as f64 / PRICE_SCALE * MULTIPLIER
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut trades = read_ledger(&args.ledger)?;
    let mut last_exit: HashMap<String, u64> = HashMap::new();
    for trade in &trades {
        if trade.fill_ts < *last_exit.get(&trade.group_id).unwrap_or(&0) {
            bail!("overlapping trades in {}", trade.group_id);
        }
        last_exit.insert(trade.group_id.clone(), trade.exit_ts);
    }
    let mut portfolios: HashMap<String, Portfolio> = HashMap::new();
    let mut cursor = 0usize;
    let mut active: Vec<usize> = Vec::new();
    let mut last_valid_bbo: Option<(i64, i64)> = None;
    let curve_interval_ns = args.curve_interval_ms * 1_000_000;
    let mut curve_writer = if let Some(path) = &args.curve {
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(writer, "group_id,ts,mtm_equity_usd,realized_equity_usd,active,event")?;
        Some(writer)
    } else {
        None
    };

    let input = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(input)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC || u32_at(&header, 8) != EVENT_SIZE as u32 {
        bail!("bad event header");
    }
    let mut bytes = [0u8; EVENT_SIZE];
    let mut group: Vec<[u8; EVENT_SIZE]> = Vec::new();
    loop {
        match reader.read_exact(&mut bytes) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
        group.push(bytes);
        if bytes[116] & 128 == 0 {
            continue;
        }
        let timestamp = u64_at(&group[0], 0);
        if let Some((last_bid, last_ask)) = last_valid_bbo {
            active.retain(|index| {
                let trade = &mut trades[*index];
                if trade.exit_ts < timestamp {
                    let observed_net = gross(trade.side, trade.entry_raw, last_bid, last_ask) - ROUND_TRIP_COST;
                    let portfolio = portfolios.get_mut(&trade.group_id).unwrap();
                    portfolio.close(trade.expected_net, observed_net);
                    if let Some(writer) = curve_writer.as_mut() {
                        writeln!(writer, "{},{},{:.10},{:.10},0,exit", trade.group_id, trade.exit_ts, portfolio.realized, portfolio.realized).expect("write curve");
                    }
                    trade.completed = true;
                    false
                } else {
                    true
                }
            });
        }
        while cursor < trades.len() && trades[cursor].fill_ts <= timestamp {
            active.push(cursor);
            portfolios.entry(trades[cursor].group_id.clone()).or_default();
            cursor += 1;
        }
        let last = group.last().unwrap();
        let bid = i64_at(last, 48);
        let ask = i64_at(last, 56);
        let valid = last[120] == 1 && bid > 0 && ask > bid;
        if valid {
            last_valid_bbo = Some((bid, ask));
            active.retain(|index| {
                let trade = &mut trades[*index];
                if timestamp < trade.fill_ts {
                    return true;
                }
                let observed_net = gross(trade.side, trade.entry_raw, bid, ask) - ROUND_TRIP_COST;
                let portfolio = portfolios.get_mut(&trade.group_id).unwrap();
                let equity = portfolio.realized + observed_net;
                portfolio.mark(equity);
                if curve_writer.is_some()
                    && (portfolio.last_curve_ts == 0 || timestamp.saturating_sub(portfolio.last_curve_ts) >= curve_interval_ns)
                {
                    if let Some(writer) = curve_writer.as_mut() {
                        writeln!(writer, "{},{},{:.10},{:.10},1,mark", trade.group_id, timestamp, equity, portfolio.realized).expect("write curve");
                    }
                    portfolio.last_curve_ts = timestamp;
                }
                if timestamp >= trade.exit_ts {
                    portfolio.close(trade.expected_net, observed_net);
                    if let Some(writer) = curve_writer.as_mut() {
                        writeln!(writer, "{},{},{:.10},{:.10},0,exit", trade.group_id, trade.exit_ts, portfolio.realized, portfolio.realized).expect("write curve");
                    }
                    trade.completed = true;
                    false
                } else {
                    true
                }
            });
        }
        group.clear();
    }

    let incomplete = trades.iter().filter(|trade| !trade.completed).count();
    let mut writer = BufWriter::new(File::create(&args.output)?);
    writeln!(writer, "group_id,trades,ending_realized_usd,mtm_peak_usd,mtm_max_drawdown_usd,observations,arithmetic_mismatches,max_abs_exit_error_usd,incomplete_total")?;
    let mut groups: Vec<_> = portfolios.into_iter().collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    for (group_id, state) in groups {
        writeln!(
            writer,
            "{},{},{:.10},{:.10},{:.10},{},{},{:.10},{}",
            group_id,
            state.trades,
            state.realized,
            state.peak_mtm,
            state.max_drawdown,
            state.observations,
            state.arithmetic_mismatches,
            state.max_abs_exit_error,
            incomplete,
        )?;
    }
    writer.flush()?;
    if let Some(writer) = curve_writer.as_mut() {
        writer.flush()?;
    }
    if incomplete > 0 {
        bail!("{incomplete} trades did not reach exit");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_to_market_drawdown_tracks_intratrade_path() {
        let mut state = Portfolio::default();
        state.mark(-5.0);
        state.mark(100.0);
        state.mark(-50.0);
        state.close(20.0, 20.0);
        assert_eq!(state.peak_mtm, 100.0);
        assert_eq!(state.max_drawdown, -150.0);
        assert_eq!(state.realized, 20.0);
        assert_eq!(state.arithmetic_mismatches, 0);
    }
}
