use anyhow::{Context, Result, bail};
use clap::Parser;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const EVENT_SIZE: usize = 124;
const PRICE_SCALE: f64 = 1_000_000_000.0;
const MULTIPLIER: f64 = 100.0;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    blotter: PathBuf,
    #[arg(long)]
    output: PathBuf,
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
    row_id: usize,
    fill_ts: u64,
    exit_ts: u64,
    side: i8,
    entry_raw: i64,
    mfe: f64,
    mae: f64,
    observations: u64,
    completed: bool,
}

fn read_blotter(path: &PathBuf) -> Result<Vec<Trade>> {
    let file = File::open(path)?;
    let mut lines = BufReader::new(file).lines();
    let header = lines.next().context("empty blotter")??;
    let columns: Vec<&str> = header.split(',').collect();
    let index = |name: &str| columns.iter().position(|column| *column == name).with_context(|| format!("missing {name}"));
    let fill_index = index("fill_ts")?;
    let exit_index = index("exit_ts")?;
    let side_index = index("side")?;
    let entry_index = index("entry_price")?;
    let mut trades = Vec::new();
    for (row_id, line) in lines.enumerate() {
        let line = line?;
        let fields: Vec<&str> = line.split(',').collect();
        let fill_ts = fields[fill_index].parse()?;
        let exit_ts = fields[exit_index].parse()?;
        let side = if fields[side_index] == "long" { 1 } else { -1 };
        let entry_raw = (fields[entry_index].parse::<f64>()? * PRICE_SCALE).round() as i64;
        trades.push(Trade { row_id, fill_ts, exit_ts, side, entry_raw, mfe: 0.0, mae: 0.0, observations: 0, completed: false });
    }
    trades.sort_by_key(|trade| trade.fill_ts);
    Ok(trades)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut trades = read_blotter(&args.blotter)?;
    let input = File::open(&args.input).with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(input)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC || u32_at(&header, 8) != EVENT_SIZE as u32 {
        bail!("bad event header");
    }
    let mut bytes = [0u8; EVENT_SIZE];
    let mut group = Vec::new();
    let mut cursor = 0usize;
    let mut active: Vec<usize> = Vec::new();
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
        while cursor < trades.len() && trades[cursor].fill_ts <= timestamp {
            active.push(cursor);
            cursor += 1;
        }
        let last = group.last().unwrap();
        let bid = i64_at(last, 48);
        let ask = i64_at(last, 56);
        let valid = last[120] == 1 && bid > 0 && ask > bid;
        active.retain(|index| {
            let trade = &mut trades[*index];
            if timestamp > trade.exit_ts {
                trade.completed = true;
                return false;
            }
            if valid && timestamp >= trade.fill_ts {
                let pnl = if trade.side > 0 {
                    (bid - trade.entry_raw) as f64 / PRICE_SCALE * MULTIPLIER
                } else {
                    (trade.entry_raw - ask) as f64 / PRICE_SCALE * MULTIPLIER
                };
                trade.mfe = trade.mfe.max(pnl);
                trade.mae = trade.mae.min(pnl);
                trade.observations += 1;
            }
            true
        });
        group.clear();
    }
    let output = File::create(&args.output)?;
    let mut writer = BufWriter::new(output);
    writeln!(writer, "row_id,exact_mfe_usd,exact_mae_usd,observations,completed")?;
    trades.sort_by_key(|trade| trade.row_id);
    for trade in trades {
        writeln!(writer, "{},{:.10},{:.10},{},{}", trade.row_id, trade.mfe, trade.mae, trade.observations, trade.completed as u8)?;
    }
    writer.flush()?;
    Ok(())
}

