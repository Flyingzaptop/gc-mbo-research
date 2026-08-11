use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Serialize;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

const EVENT_MAGIC: &[u8; 8] = b"GCMBOE1\0";
const CANDIDATE_MAGIC: &[u8; 8] = b"GCSIXC1\0";
const ALIGNMENT_MAGIC: &[u8; 8] = b"GCL3A1\0\0";
const EVENT_SIZE: usize = 124;
const CANDIDATE_SIZE: usize = 76;
const ALIGNMENT_SIZE: u32 = 32;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    candidates: PathBuf,
    #[arg(long)]
    alignment: PathBuf,
    #[arg(long)]
    audit: PathBuf,
    #[arg(long, default_value_t = 5_000_000_000)]
    max_age_ns: u64,
    #[arg(long, default_value_t = 3)]
    zstd_level: i32,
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
struct Candidate {
    ts: u64,
}

fn read_candidates(path: &PathBuf) -> Result<Vec<Candidate>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(file)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != CANDIDATE_MAGIC
        || u32_at(&header, 8) != CANDIDATE_SIZE as u32
        || u32_at(&header, 12) != 1
    {
        bail!("bad candidate header");
    }
    let mut output = Vec::new();
    let mut bytes = [0u8; CANDIDATE_SIZE];
    loop {
        match reader.read_exact(&mut bytes) {
            Ok(()) => output.push(Candidate {
                ts: u64_at(&bytes, 0),
            }),
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
    }
    if output.windows(2).any(|pair| pair[1].ts < pair[0].ts) {
        bail!("candidates are not timestamp-sorted");
    }
    Ok(output)
}

#[derive(Clone, Copy, Debug)]
struct Bbo {
    ts: u64,
    bid: i64,
    ask: i64,
}

fn write_alignment_header<W: Write>(writer: &mut W) -> Result<()> {
    writer.write_all(ALIGNMENT_MAGIC)?;
    writer.write_all(&ALIGNMENT_SIZE.to_le_bytes())?;
    writer.write_all(&1u32.to_le_bytes())?;
    Ok(())
}

fn write_alignment<W: Write>(
    writer: &mut W,
    candidate_ts: u64,
    bbo: Bbo,
) -> Result<()> {
    writer.write_all(&candidate_ts.to_le_bytes())?;
    writer.write_all(&bbo.ts.to_le_bytes())?;
    writer.write_all(&bbo.bid.to_le_bytes())?;
    writer.write_all(&bbo.ask.to_le_bytes())?;
    Ok(())
}

#[derive(Default, Serialize)]
struct Audit {
    records: u64,
    candidates: usize,
    matched: usize,
    missed_no_valid_book: usize,
    missed_stale_book: usize,
    maximum_age_ns: u64,
    mean_age_ns: f64,
    pass: bool,
    notes: Vec<String>,
}

fn emit_before<W: Write>(
    candidates: &[Candidate],
    cursor: &mut usize,
    boundary_ts: u64,
    last_bbo: Option<Bbo>,
    max_age_ns: u64,
    writer: &mut W,
    audit: &mut Audit,
) -> Result<()> {
    while *cursor < candidates.len() && candidates[*cursor].ts < boundary_ts {
        let candidate = candidates[*cursor];
        match last_bbo {
            Some(bbo) if bbo.ts <= candidate.ts => {
                let age = candidate.ts - bbo.ts;
                if age <= max_age_ns {
                    write_alignment(writer, candidate.ts, bbo)?;
                    audit.matched += 1;
                    audit.maximum_age_ns = audit.maximum_age_ns.max(age);
                    audit.mean_age_ns += age as f64;
                } else {
                    audit.missed_stale_book += 1;
                }
            }
            _ => audit.missed_no_valid_book += 1,
        }
        *cursor += 1;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let candidates = read_candidates(&args.candidates)?;
    let event_file = File::open(&args.input)
        .with_context(|| format!("open {}", args.input.display()))?;
    let mut reader = BufReader::new(zstd::stream::read::Decoder::new(event_file)?);
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != EVENT_MAGIC
        || u32_at(&header, 8) != EVENT_SIZE as u32
        || u32_at(&header, 12) != 1
    {
        bail!("bad event header");
    }

    let alignment_file = File::create(&args.alignment)?;
    let mut writer = zstd::stream::write::Encoder::new(
        BufWriter::new(alignment_file),
        args.zstd_level,
    )?;
    write_alignment_header(&mut writer)?;

    let mut audit = Audit {
        candidates: candidates.len(),
        notes: vec![
            "BBO is the final valid reconstructed state at or before candidate_ts".into(),
            "candidate_ts already includes the configured decision latency".into(),
            "No future event or future quote is used for execution".into(),
        ],
        ..Audit::default()
    };
    let mut cursor = 0usize;
    let mut last_bbo: Option<Bbo> = None;
    let mut group_ts: Option<u64> = None;
    let mut group_bbo: Option<Bbo> = None;
    let mut bytes = [0u8; EVENT_SIZE];

    loop {
        match reader.read_exact(&mut bytes) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error.into()),
        }
        audit.records += 1;
        let ts = u64_at(&bytes, 0);
        if group_ts.is_some_and(|current| ts < current) {
            bail!("event timestamps are not sorted");
        }
        if group_ts.is_some_and(|current| ts > current) {
            last_bbo = group_bbo;
            emit_before(
                &candidates,
                &mut cursor,
                ts,
                last_bbo,
                args.max_age_ns,
                &mut writer,
                &mut audit,
            )?;
        }
        group_ts = Some(ts);
        let bid = i64_at(&bytes, 48);
        let ask = i64_at(&bytes, 56);
        group_bbo = if bytes[120] == 1 && bid > 0 && ask > bid {
            Some(Bbo { ts, bid, ask })
        } else {
            None
        };

        if audit.records.is_multiple_of(25_000_000) {
            eprintln!(
                "records={} candidates={}/{}",
                audit.records, cursor, candidates.len()
            );
        }
    }

    if group_ts.is_some() {
        last_bbo = group_bbo;
    }
    emit_before(
        &candidates,
        &mut cursor,
        u64::MAX,
        last_bbo,
        args.max_age_ns,
        &mut writer,
        &mut audit,
    )?;
    writer.finish()?.flush()?;
    if audit.matched > 0 {
        audit.mean_age_ns /= audit.matched as f64;
    }
    audit.pass = audit.matched == audit.candidates;
    std::fs::write(&args.audit, serde_json::to_vec_pretty(&audit)?)?;
    eprintln!(
        "done records={} matched={}/{} pass={}",
        audit.records, audit.matched, audit.candidates, audit.pass
    );
    Ok(())
}
