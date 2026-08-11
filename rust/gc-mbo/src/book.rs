use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug)]
pub struct Order {
    pub side: u8,
    pub price: i64,
    pub size: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Level {
    size: u64,
    count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ApplyResult {
    pub side: u8,
    pub old_size: u32,
    pub new_size: u32,
    pub anomaly: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DepthMetrics {
    pub bid_size: u64,
    pub ask_size: u64,
    pub bid_count: u64,
    pub ask_count: u64,
}

#[derive(Debug, Default)]
pub struct Book {
    orders: HashMap<u64, Order>,
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
}

impl Book {
    pub fn clear(&mut self) {
        self.orders.clear();
        self.bids.clear();
        self.asks.clear();
    }

    fn levels_mut(&mut self, side: u8) -> &mut BTreeMap<i64, Level> {
        if side == b'B' {
            &mut self.bids
        } else {
            &mut self.asks
        }
    }

    fn add_level(&mut self, side: u8, price: i64, size: u32) {
        let level = self.levels_mut(side).entry(price).or_default();
        level.size += u64::from(size);
        level.count += 1;
    }

    fn remove_level(&mut self, side: u8, price: i64, size: u32, remove_order: bool) -> bool {
        let levels = self.levels_mut(side);
        let Some(level) = levels.get_mut(&price) else {
            return false;
        };
        let ok = level.size >= u64::from(size) && (!remove_order || level.count > 0);
        level.size = level.size.saturating_sub(u64::from(size));
        if remove_order {
            level.count = level.count.saturating_sub(1);
        }
        if level.size == 0 || level.count == 0 {
            levels.remove(&price);
        }
        ok
    }

    pub fn apply(
        &mut self,
        action: u8,
        side: u8,
        order_id: u64,
        price: i64,
        size: u32,
    ) -> ApplyResult {
        match action {
            b'R' => {
                self.clear();
                ApplyResult::default()
            }
            b'A' => {
                let mut anomaly = false;
                if let Some(old) = self.orders.remove(&order_id) {
                    anomaly = true;
                    self.remove_level(old.side, old.price, old.size, true);
                }
                self.orders.insert(order_id, Order { side, price, size });
                self.add_level(side, price, size);
                ApplyResult {
                    side,
                    old_size: 0,
                    new_size: size,
                    anomaly,
                }
            }
            b'C' => {
                let Some(mut old) = self.orders.remove(&order_id) else {
                    return ApplyResult {
                        side,
                        anomaly: true,
                        ..Default::default()
                    };
                };
                let cancelled = size.min(old.size);
                let anomaly = size > old.size
                    || !self.remove_level(old.side, old.price, cancelled, cancelled == old.size);
                let old_size = old.size;
                old.size -= cancelled;
                if old.size > 0 {
                    self.orders.insert(order_id, old);
                }
                ApplyResult {
                    side: old.side,
                    old_size,
                    new_size: old.size,
                    anomaly,
                }
            }
            b'M' => {
                let Some(old) = self.orders.remove(&order_id) else {
                    self.orders.insert(order_id, Order { side, price, size });
                    self.add_level(side, price, size);
                    return ApplyResult {
                        side,
                        old_size: 0,
                        new_size: size,
                        anomaly: false,
                    };
                };
                let anomaly =
                    old.side != side || !self.remove_level(old.side, old.price, old.size, true);
                self.orders.insert(order_id, Order { side, price, size });
                self.add_level(side, price, size);
                ApplyResult {
                    side,
                    old_size: old.size,
                    new_size: size,
                    anomaly,
                }
            }
            _ => ApplyResult::default(),
        }
    }

    pub fn bbo(&self) -> Option<(i64, i64, u32, u32, u32, u32)> {
        let (&bid_px, bid) = self.bids.last_key_value()?;
        let (&ask_px, ask) = self.asks.first_key_value()?;
        Some((
            bid_px,
            ask_px,
            bid.size.min(u64::from(u32::MAX)) as u32,
            ask.size.min(u64::from(u32::MAX)) as u32,
            bid.count,
            ask.count,
        ))
    }

    pub fn depth(&self, n: usize) -> DepthMetrics {
        let mut out = DepthMetrics::default();
        for (_, level) in self.bids.iter().rev().take(n) {
            out.bid_size += level.size;
            out.bid_count += u64::from(level.count);
        }
        for (_, level) in self.asks.iter().take(n) {
            out.ask_size += level.size;
            out.ask_count += u64::from(level.count);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_modify_cancel_and_bbo() {
        let mut book = Book::default();
        book.apply(b'A', b'B', 1, 100, 3);
        book.apply(b'A', b'B', 2, 100, 2);
        book.apply(b'A', b'A', 3, 101, 4);
        assert_eq!(book.bbo(), Some((100, 101, 5, 4, 2, 1)));
        book.apply(b'M', b'B', 1, 99, 1);
        assert_eq!(book.bbo(), Some((100, 101, 2, 4, 1, 1)));
        book.apply(b'C', b'B', 2, 100, 2);
        assert_eq!(book.bbo(), Some((99, 101, 1, 4, 1, 1)));
    }

    #[test]
    fn trade_and_fill_messages_do_not_mutate_resting_book() {
        let mut book = Book::default();
        book.apply(b'A', b'B', 1, 100, 5);
        book.apply(b'A', b'A', 2, 101, 4);
        let before = book.bbo();
        book.apply(b'T', b'B', 0, 101, 2);
        book.apply(b'F', b'A', 2, 101, 2);
        assert_eq!(book.bbo(), before);
    }
}
