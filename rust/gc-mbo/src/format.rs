use anyhow::{Result, bail};
use std::io::Write;

pub const MAGIC_EVENT: &[u8; 8] = b"GCMBOE1\0";
pub const MAGIC_CADENCE: &[u8; 8] = b"GCMBOC1\0";
pub const EVENT_ROW_SIZE: u32 = 124;
pub const CADENCE_ROW_SIZE: u32 = 216;

fn push_u64(buf: &mut Vec<u8>, x: u64) {
    buf.extend_from_slice(&x.to_le_bytes());
}
fn push_i64(buf: &mut Vec<u8>, x: i64) {
    buf.extend_from_slice(&x.to_le_bytes());
}
fn push_u32(buf: &mut Vec<u8>, x: u32) {
    buf.extend_from_slice(&x.to_le_bytes());
}
fn push_i32(buf: &mut Vec<u8>, x: i32) {
    buf.extend_from_slice(&x.to_le_bytes());
}
fn push_f64(buf: &mut Vec<u8>, x: f64) {
    buf.extend_from_slice(&x.to_le_bytes());
}

pub fn write_header<W: Write>(writer: &mut W, magic: &[u8; 8], row_size: u32) -> Result<()> {
    writer.write_all(magic)?;
    writer.write_all(&row_size.to_le_bytes())?;
    writer.write_all(&1_u32.to_le_bytes())?;
    Ok(())
}

#[derive(Debug, Default)]
pub struct EventRow {
    pub effective_ts: u64,
    pub ts_event: u64,
    pub ts_recv: u64,
    pub symbol: u64,
    pub order_id: u64,
    pub price: i64,
    pub bid_px: i64,
    pub ask_px: i64,
    pub session_notional: f64,
    pub session_volume: u64,
    pub instrument_id: u32,
    pub size: u32,
    pub sequence: u32,
    pub ts_in_delta: i32,
    pub bid_size: u32,
    pub ask_size: u32,
    pub bid_count: u32,
    pub ask_count: u32,
    pub anomaly_count: u32,
    pub flags: u8,
    pub action: u8,
    pub side: u8,
    pub channel_id: u8,
    pub book_valid: u8,
    pub is_snapshot: u8,
}

impl EventRow {
    pub fn write<W: Write>(&self, writer: &mut W) -> Result<()> {
        let mut b = Vec::with_capacity(EVENT_ROW_SIZE as usize);
        for x in [
            self.effective_ts,
            self.ts_event,
            self.ts_recv,
            self.symbol,
            self.order_id,
        ] {
            push_u64(&mut b, x);
        }
        for x in [self.price, self.bid_px, self.ask_px] {
            push_i64(&mut b, x);
        }
        push_f64(&mut b, self.session_notional);
        push_u64(&mut b, self.session_volume);
        for x in [self.instrument_id, self.size, self.sequence] {
            push_u32(&mut b, x);
        }
        push_i32(&mut b, self.ts_in_delta);
        for x in [
            self.bid_size,
            self.ask_size,
            self.bid_count,
            self.ask_count,
            self.anomaly_count,
        ] {
            push_u32(&mut b, x);
        }
        b.extend_from_slice(&[
            self.flags,
            self.action,
            self.side,
            self.channel_id,
            self.book_valid,
            self.is_snapshot,
            0,
            0,
        ]);
        if b.len() != EVENT_ROW_SIZE as usize {
            bail!("event row size {} != {}", b.len(), EVENT_ROW_SIZE);
        }
        writer.write_all(&b)?;
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct CadenceRow {
    pub ts: u64,
    pub symbol: u64,
    pub event_end_idx: u64,
    pub bid_px: i64,
    pub ask_px: i64,
    pub session_notional: f64,
    pub session_volume: u64,
    pub instrument_id: u32,
    pub anomaly_count: u32,
    pub depth: [u32; 12],
    pub add_bid: u64,
    pub add_ask: u64,
    pub cancel_bid: u64,
    pub cancel_ask: u64,
    pub modify_bid_delta: i64,
    pub modify_ask_delta: i64,
    pub trade_buy: u64,
    pub trade_sell: u64,
    pub trade_notional: f64,
    pub counts: [u32; 6],
    pub book_valid: u8,
}

impl CadenceRow {
    pub fn write<W: Write>(&self, writer: &mut W) -> Result<()> {
        let mut b = Vec::with_capacity(CADENCE_ROW_SIZE as usize);
        for x in [self.ts, self.symbol, self.event_end_idx] {
            push_u64(&mut b, x);
        }
        for x in [self.bid_px, self.ask_px] {
            push_i64(&mut b, x);
        }
        push_f64(&mut b, self.session_notional);
        push_u64(&mut b, self.session_volume);
        for x in [self.instrument_id, self.anomaly_count] {
            push_u32(&mut b, x);
        }
        for x in self.depth {
            push_u32(&mut b, x);
        }
        for x in [self.add_bid, self.add_ask, self.cancel_bid, self.cancel_ask] {
            push_u64(&mut b, x);
        }
        for x in [self.modify_bid_delta, self.modify_ask_delta] {
            push_i64(&mut b, x);
        }
        for x in [self.trade_buy, self.trade_sell] {
            push_u64(&mut b, x);
        }
        push_f64(&mut b, self.trade_notional);
        for x in self.counts {
            push_u32(&mut b, x);
        }
        b.extend_from_slice(&[self.book_valid, 0, 0, 0, 0, 0, 0, 0]);
        if b.len() != CADENCE_ROW_SIZE as usize {
            bail!("cadence row size {} != {}", b.len(), CADENCE_ROW_SIZE);
        }
        writer.write_all(&b)?;
        Ok(())
    }
}
