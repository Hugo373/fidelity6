//! Diagnostic history of title-to-shadow refreshes for one live host copy.

use std::sync::OnceLock;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_COPY_POPULATION").is_some_and(|v| v == "1"))
}

/// Sorted, disjoint, non-touching byte intervals. A watched page's epoch
/// cannot substitute for this: a partial or unwatched refresh may copy
/// its bytes while leaving the epoch at zero.
#[derive(Default)]
pub(super) struct Coverage(Vec<(usize, usize)>);

impl Coverage {
    pub(super) fn add(&mut self, from: usize, to: usize) -> usize {
        if from >= to {
            return 0;
        }
        let first = self.0.partition_point(|&(_, end)| end < from);
        let end = self.0.partition_point(|&(start, _)| start <= to);
        if first == end {
            self.0.insert(first, (from, to));
            return to - from;
        }
        let overlap: usize = self.0[first..end].iter()
            .map(|&(a, b)| to.min(b).saturating_sub(from.max(a))).sum();
        self.0[first] = (from.min(self.0[first].0), to.max(self.0[end - 1].1));
        drop(self.0.drain(first + 1..end));
        to - from - overlap
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Population {
    pub(super) fallback: Copies,
    pub(super) watched: Copies,
}

impl Population {
    pub(crate) fn merge(&mut self, other: Self) {
        self.fallback.merge(other.fallback);
        self.watched.merge(other.watched);
    }

    pub(super) fn first_bytes(&self) -> usize {
        self.fallback.first_bytes + self.watched.first_bytes
    }
}

/// Time spent on each route, including failed attempts. Bytes are credited
/// only to the route that left them in the destination; sparse bytes include
/// zero-filled holes. Partial direct attempts are not separately credited.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mapped {
    pub(crate) direct_ns: u64,
    pub(crate) direct_calls: usize,
    pub(crate) direct_success: usize,
    pub(crate) direct_bytes: usize,
    pub(crate) kernel_ns: u64,
    pub(crate) kernel_calls: usize,
    pub(crate) kernel_failed: usize,
    pub(crate) kernel_failed_ns: u64,
    pub(crate) kernel_bytes: usize,
    pub(crate) sparse_ns: u64,
    pub(crate) sparse_calls: usize,
    pub(crate) sparse_bytes: usize,
    pub(crate) sparse_zero_bytes: usize,
    pub(crate) sparse_reads: u64,
    pub(crate) sparse_reads_failed: u64,
    pub(crate) sparse_queries: u64,
    pub(crate) sparse_owned_hits: u64,
    pub(crate) sparse_owned_bytes: usize,
    pub(crate) sparse_owned_checks: u64,
    pub(crate) sparse_owned_wrong: u64,
}

impl Mapped {
    fn merge(&mut self, other: Self) {
        self.direct_ns += other.direct_ns;
        self.direct_calls += other.direct_calls;
        self.direct_success += other.direct_success;
        self.direct_bytes += other.direct_bytes;
        self.kernel_ns += other.kernel_ns;
        self.kernel_calls += other.kernel_calls;
        self.kernel_failed += other.kernel_failed;
        self.kernel_failed_ns += other.kernel_failed_ns;
        self.kernel_bytes += other.kernel_bytes;
        self.sparse_ns += other.sparse_ns;
        self.sparse_calls += other.sparse_calls;
        self.sparse_bytes += other.sparse_bytes;
        self.sparse_zero_bytes += other.sparse_zero_bytes;
        self.sparse_reads += other.sparse_reads;
        self.sparse_reads_failed += other.sparse_reads_failed;
        self.sparse_queries += other.sparse_queries;
        self.sparse_owned_hits += other.sparse_owned_hits;
        self.sparse_owned_bytes += other.sparse_owned_bytes;
        self.sparse_owned_checks += other.sparse_owned_checks;
        self.sparse_owned_wrong += other.sparse_owned_wrong;
    }
}

impl Population {
    pub(crate) fn first_routes(&self) -> Mapped {
        let mut all = self.fallback.first_routes;
        all.merge(self.watched.first_routes);
        all
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Copies {
    first_bytes: usize,
    repeat_bytes: usize,
    first_calls: usize,
    repeat_calls: usize,
    mixed_calls: usize,
    first_ns: u64,
    repeat_ns: u64,
    mixed_ns: u64,
    first_routes: Mapped,
}

impl Copies {
    pub(super) fn record(&mut self, bytes: usize, first: usize, ns: u64) {
        self.first_bytes += first;
        self.repeat_bytes += bytes - first;
        match first {
            0 => { self.repeat_calls += 1; self.repeat_ns += ns; }
            n if n == bytes => { self.first_calls += 1; self.first_ns += ns; }
            _ => { self.mixed_calls += 1; self.mixed_ns += ns; }
        }
    }

    pub(super) fn record_first_routes(&mut self, routes: Mapped) {
        self.first_routes.merge(routes);
    }

    fn merge(&mut self, other: Self) {
        self.first_bytes += other.first_bytes;
        self.repeat_bytes += other.repeat_bytes;
        self.first_calls += other.first_calls;
        self.repeat_calls += other.repeat_calls;
        self.mixed_calls += other.mixed_calls;
        self.first_ns += other.first_ns;
        self.repeat_ns += other.repeat_ns;
        self.mixed_ns += other.mixed_ns;
        self.first_routes.merge(other.first_routes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn population_counts_partial_overlaps_and_gaps_per_live_copy() {
        let mut first = Coverage::default();
        let mut replacement = Coverage::default();
        assert_eq!(first.add(7, 12), 5);
        assert_eq!(first.add(15, 17), 2);
        assert_eq!(first.add(11, 15), 3);
        assert_eq!(first.add(7, 17), 0);
        assert_eq!(first.add(5, 18), 3);
        assert_eq!(replacement.add(5, 18), 13, "a replacement shadow has no copy history");
    }
}
