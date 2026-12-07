//! Gate-6-promoted Fidelity baseline environment defaults for `victory run`.
//!
//! Applied before runtime threads or switch caches initialize unless
//! `--no-preset` or `VICTORY_PRESET=none` is set. Explicit environment
//! variables set by the user always take precedence.

/// Promoted Fidelity baseline defaults `(key, value)`.
pub const FIDELITY_DEFAULTS: &[(&str, &str)] = &[
    ("VICTORY_BVH_BUILDER", "1"),
    ("VICTORY_BVH_COPY", "skip"),
    ("VICTORY_HEAP_SYNC_CACHE", "1"),
    ("VICTORY_HEAP_BUFFERS_SKIP_SAME", "1"),
    ("VICTORY_HEAP_SYNC_THREADS", "4"),
    ("VICTORY_HEAP_SYNC_BESIDE", "1"),
    ("VICTORY_HEAP_SYNC_NEED", "1"),
    ("VICTORY_HEAP_SYNC_LEAN", "1"),
    ("VICTORY_FENCE_SENT", "1"),
    ("VICTORY_BACK_JOIN", "256"),
    ("VICTORY_MEMORY_REFRESH", "touched"),
    ("VICTORY_MEMORY_NAMED_WRITES", "0"),
    ("VICTORY_MEMORY_PAGE_MARKS", "1"),
    ("VICTORY_WIDE_MERGE", "0"),
    ("VICTORY_REFRESH_STAMP", "0"),
    ("VICTORY_ASYNC_PRESENT", "1"),
    ("VICTORY_HEAP_SYNC_TABLES", "0"),
    ("VICTORY_SPREAD", "1"),
    ("VICTORY_SNAPSHOT_POOL_MB", "256"),
    ("VICTORY_ASYNC_SUBMIT", "1"),
    ("VICTORY_QUEUE2", "1"),
    ("VICTORY_SEND_OWN", "0"),
    ("VICTORY_RELAY_COPY", "0"),
    ("VICTORY_SUBMIT_SPLIT", "0"),
    ("VICTORY_INDIRECT_WINDOW", "1"),
    ("VICTORY_TEXTURE_NO_WAIT", "1"),
    ("VICTORY_COPY_PLAIN", "1"),
    ("VICTORY_JOIN_PARTS", "1"),
    ("VICTORY_BACK_OWN_VIEW", "1"),
    ("VICTORY_INDIRECT_GATHER", "1"),
    ("VICTORY_INDIRECT_BATCH", "1"),
    ("VICTORY_CARD_REHASH_RUNS", "1"),
    ("VICTORY_SECTION_MB", "2"),
    ("VICTORY_CARD_BUFFERS_MB", "2048"),
    ("VICTORY_CARD_BUFFERS_MIN_KB", "64"),
    ("VICTORY_CARD_WINDOWS_MB", "0"),
    ("VICTORY_NO_WATCHDOG", "1"),
    ("VICTORY_HEAP_PASS_BESIDE", "1"),
    ("VICTORY_HEAP_PASS_SPREAD", "1"),
    ("VICTORY_FENCE_SENT_PUT_UP_RUNS", "4096"),
    ("VICTORY_MERGE_RUNS", "4096"),
    ("VICTORY_DENSE_PAGE_WHOLE", "1"),
    ("VICTORY_DENSE_PAGE_PATCH", "1"),
    ("VICTORY_GUARD_SUMMARY", "1"),
    ("VICTORY_GUARD_ABSENT_KNOWN", "forever"),
    ("VICTORY_GUARD_VIEWS_BATCH", "1"),
    ("VICTORY_SPARSE_KNOWN", "1"),
    ("VICTORY_FILL_LATCH_PIECE", "1"),
    ("VICTORY_HEAP_PASS_ONE_LOOK", "1"),
    ("VICTORY_HEAP_PASS_DUE", "1"),
    ("VICTORY_SPARSE_PROBE", "1"),
    ("VICTORY_TEXTURE_BACK", "1"),
    ("VICTORY_TEXTURE_BACK_LEAN", "1"),
    ("VICTORY_REAPER", "1"),
    ("VICTORY_TABLE_BOUND", "1"),
    ("VICTORY_TABLES_LEFT", "1"),
    ("VICTORY_SUBMIT_LANES", "1"),
    ("VICTORY_LOG_BESIDE", "1"),
    ("VICTORY_FRONT_WIDE", "1"),
    ("VICTORY_UNDER_WIDE", "1"),
    ("VICTORY_CARD_SYNC_BATCH", "1"),
    ("VICTORY_MADE_READ", "1"),
    ("VICTORY_MADE_PIECES", "1"),
    ("VICTORY_JOURNAL_READ", "1"),
    ("VICTORY_WIDE_FIRST", "1"),
    ("VICTORY_DYNAMIC_SPLIT", "1"),
    ("VICTORY_DYNAMIC_WAIT", "1"),
    ("VICTORY_WINDOW_RUNS", "1"),
    ("VICTORY_WINDOW_REACH_KB", "2560"),
    ("VICTORY_REFRESH_FRONT", "1"),
    ("VICTORY_LIGHT_REFRESH", "1"),
    ("VICTORY_HEAP_KEPT_SPLIT", "1"),
    ("VICTORY_FILLS_PLAIN", "1"),
    ("VICTORY_TEXTURE_PASS_CHUNK", "1"),
    ("VICTORY_HEAP_NOTE_KIND", "1"),
    ("VICTORY_MIRROR_TRY", "2"),
    ("VICTORY_SYNC_FINE", "1"),
    ("VICTORY_CCD_PLACE", "1"),
    ("VICTORY_BUFFERS_STRIPES", "1"),
    ("VICTORY_SPANS_QUICK", "1"),
    ("VICTORY_FACE_D16", "1"),
    ("VICTORY_COMPOSITE_GRADE_EDGE", "1"),
    ("VICTORY_PACKED_LEVELS", "all"),
    ("VICTORY_PARTIAL_MIP_CLAMP", "1"),
    ("VICTORY_WATER_TILE_SLOTS", "1"),
    ("VICTORY_NO_WAIT_FALLBACK", "1"),
    ("VICTORY_DS_HOLD", "1"),
    ("VICTORY_PAGE_WRITES", "all"),
    ("VICTORY_BCPACK_FIXES", "1"),
    ("VICTORY_RECHECK_PARTLY", "1"),
    ("VICTORY_HEAP_RECHECK_MIPS", "1"),
    ("VICTORY_HEAP_RECHECK_EVERY", "960"),
    ("VICTORY_TEXTURE_EXACT", "1"),
    ("VICTORY_SHAPE_BLANK", "1"),
    ("VICTORY_POOL_RETRY", "1"),
    ("VICTORY_RECORD_STABLE", "1"),
    ("VICTORY_BAKE_SYNC", "1"),
    ("VICTORY_BAKE_FRESH", "1"),
    ("VICTORY_POOL_PIN", "1"),
    ("VICTORY_FAIR_DUE", "1"),
    ("VICTORY_ALIAS_NOTICES", "1"),
    ("VICTORY_ALIAS_COPY_AFTER_CPU", "1"),
    ("VICTORY_SPARSE_OWNED_HOLES", "1"),
    ("VICTORY_VIEW_KNOWN", "1"),
    ("VICTORY_ENTRY_TRIM", "1"),
    ("VICTORY_ENTRY_TRIM_RAM_MB", "4096"),
    ("VICTORY_TEXTURES_IN_PC_FLOOR_MB", "2560"),
    ("VICTORY_SWEEP_AGE_PART", "1"),
    ("VICTORY_RECORD_FAST_CORES", "1"),
    ("VICTORY_WAVE_PAIRS_FP32", "non-ieee-rne-ftz"),
    ("VICTORY_MERGE_RUNS_INLINE", "1"),
    ("VICTORY_PRESENT_PROBE", "1"),
];

/// Populates unset environment variables from [`FIDELITY_DEFAULTS`].
///
/// # Safety
/// Must be called while the process is single-threaded so no concurrent thread
/// reads or mutates the OS environment block.
pub unsafe fn apply_fidelity_defaults() {
    for &(key, val) in FIDELITY_DEFAULTS {
        if std::env::var_os(key).is_none() {
            // SAFETY: caller guarantees the process is single-threaded with no
            // concurrent environment readers or writers.
            unsafe { std::env::set_var(key, val) };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::FIDELITY_DEFAULTS;

    #[test]
    fn defaults_are_unique_and_contain_no_per_shader_hash_lists() {
        let mut seen = HashSet::with_capacity(FIDELITY_DEFAULTS.len());
        for &(key, val) in FIDELITY_DEFAULTS {
            assert!(key.starts_with("VICTORY_"), "unexpected key {key}");
            assert!(!val.is_empty(), "empty value for {key}");
            assert!(seen.insert(key), "duplicate preset key {key}");
            assert_ne!(key, "VICTORY_WAVE_PAIRS_ONLY");
            assert_ne!(key, "VICTORY_STORE_DROP");
        }
    }
}
