//! Tests of the decoration bake's verify (`crate::texbake`).

use std::collections::{HashMap, HashSet};

use super::*;

/// A record of `memory` as a detiling would have taken it.
fn record_of(memory: &[u8]) -> Record {
    let at = memory.as_ptr() as u64;
    let len = memory.len() as u64;
    let (hash, _) = crate::texexact::memory_hash(at, len);
    Record::new(at, len, hash, 10, false, 71, 64, 64)
}

fn mapped_always(_: u64, _: u64) -> bool {
    true
}

fn mapped_never(_: u64, _: u64) -> bool {
    false
}

/// The verify's mismatch path: memory the same as what was detiled is left
/// alone; memory changed since has its slots due and its range read again;
/// memory all zeros now is told apart and left alone (part E's rule);
/// memory not mapped is left out. On this thread and on the wide threads
/// alike, in the items' order.
#[test]
fn the_verify_makes_changed_textures_due_and_leaves_the_rest() {
    let same: Vec<u8> = (0..0x2_0000usize).map(|i| (i * 13 + 1) as u8).collect();
    let mut changed: Vec<u8> = (0..0x1_8000usize).map(|i| (i * 7 + 3) as u8).collect();
    let mut zeroed: Vec<u8> = (0..0x1_0000usize).map(|i| (i % 251 + 1) as u8).collect();
    let items = vec![
        Item { resource: 1, rec: record_of(&same), slots: vec![10], candidate: true },
        Item { resource: 2, rec: record_of(&changed), slots: vec![20, 21], candidate: false },
        Item { resource: 3, rec: record_of(&zeroed), slots: vec![30], candidate: false },
    ];
    // Written after the detiling: a byte through "another view".
    changed[0x1_0000] ^= 0x5a;
    zeroed.fill(0);
    for jobs in [1, 4] {
        let (found, bytes) = hash_items(&items, jobs, crate::texexact::memory_hash, mapped_always);
        assert_eq!(found, [Found::Same, Found::Differs, Found::Zeros], "jobs {jobs}");
        assert_eq!(bytes, 0x2_0000 + 0x1_8000 + 0x1_0000);
        let (slots, ranges) = mismatches(&items, &found);
        assert_eq!(slots, [20, 21]);
        assert_eq!(ranges, [(items[1].rec.at, items[1].rec.at + 0x1_8000)]);
    }
    let (found, bytes) = hash_items(&items, 1, crate::texexact::memory_hash, mapped_never);
    assert_eq!(found, [Found::Unmapped; 3]);
    assert_eq!(bytes, 0);
    assert_eq!(mismatches(&items, &found), (vec![], vec![]));
    drop((same, changed, zeroed));
}

/// The verdict alone: the hash decides, zeros only tell a difference apart.
#[test]
fn the_verdict_goes_by_the_hash() {
    let rec = Record::new(0x1000, 0x1000, 0xabc, 1, false, 0, 1, 1);
    assert_eq!(verdict(&rec, 0xabc, false), Found::Same);
    assert_eq!(verdict(&rec, 0xabc, true), Found::Same);
    assert_eq!(verdict(&rec, 0xabd, false), Found::Differs);
    assert_eq!(verdict(&rec, 0xabd, true), Found::Zeros);
}

/// Ranges joined where they overlap or touch, and the overlap asked of
/// them.
#[test]
fn ranges_join_and_answer_overlaps() {
    let j = joined(vec![(0x30, 0x40), (0x10, 0x20), (0x20, 0x28), (0x50, 0x50), (0x35, 0x60)]);
    assert_eq!(j, [(0x10, 0x28), (0x30, 0x60)]);
    assert!(touches(&j, 0x27, 0x29));
    assert!(!touches(&j, 0x28, 0x30));
    assert!(touches(&j, 0x00, 0x11));
    assert!(!touches(&j, 0x60, 0x70));
    assert!(!touches(&[], 0, 100));
}

/// A later bake draw of the frame verifies a candidate, a record not found
/// the same this frame (new, changed since, or differing), and one under an
/// event since; not one found the same and left alone since.
#[test]
fn later_bake_draws_verify_what_changed() {
    let rec = Record::new(0x10_0000, 0x1_0000, 0x77, 5, false, 0, 1, 1);
    let item = |resource: usize, candidate: bool| Item { resource, rec, slots: vec![], candidate };
    let mut same = HashMap::new();
    same.insert(1, (5, 0x77));
    same.insert(2, (4, 0x77));
    let open: HashSet<usize> = [3].into_iter().collect();
    let none: Vec<(u64, u64)> = Vec::new();
    assert!(!wanted_again(&item(1, false), &same, &open, &none), "the same, nothing since");
    assert!(wanted_again(&item(1, true), &same, &open, &none), "a candidate");
    assert!(wanted_again(&item(2, false), &same, &open, &none), "detiled again since");
    assert!(wanted_again(&item(3, false), &same, &open, &none), "differing earlier");
    assert!(wanted_again(&item(4, false), &same, &open, &none), "new");
    assert!(wanted_again(&item(1, false), &same, &open, &[(0x10_8000, 0x10_9000)]), "an event under it");
    assert!(!wanted_again(&item(1, false), &same, &open, &[(0x11_0000, 0x12_0000)]), "an event next to it");
}
