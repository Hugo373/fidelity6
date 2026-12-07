//! VIcky (`VICTORY_BAKE_SOURCES=1`, `crate::texbake`; off by default): the
//! decoration bake draw's candidate sources, found by a heuristic scan.
//!
//! The bake's pixel shaders (`BAKE_PIXEL_SHADERS`) name no texture in a
//! table: they pick their sources by index, from numbers in the draw's small
//! buffers and constants. Every 32-bit word of those that names a texture
//! view in the view heap counts as a candidate source: the words of every
//! small buffer (2 KiB or less) or constant view the pipeline's stages read
//! through tables, of the root constants, and of the first 512 bytes of
//! each root view. A word that is a small number by chance and names a texture
//! counts too: the candidates are a superset, said as such ("of N candidate
//! sources, D differ"). The diagnostics' slot listing (`VICTORY_LIST_SLOTS`,
//! `State::slot_words`) reads the same words, through [`slot_candidates`].

use victory_shader::{ResourceType, RootType};

use super::{Root, State};
use crate::descriptor::View;
use crate::pipeline::host::HostPipeline;

/// The most bytes of one buffer read for words.
const SMALL: u64 = 2048;
/// The bytes of a root view read for words.
const ROOT_VIEW: u64 = 512;

/// Of `words`, those that are not 0 and that `names` takes as naming a
/// texture view: (the word's place, the slot). Pure, for testing.
pub(super) fn slot_candidates(words: &[u32], names: impl Fn(u32) -> bool) -> Vec<(usize, u32)> {
    words.iter().enumerate().filter(|&(_, &w)| w != 0 && names(w)).map(|(i, &w)| (i, w)).collect()
}

/// Title memory `[address, address + len)` (at most [`SMALL`] bytes) as
/// little-endian words; none if it cannot be read.
pub(super) fn words_at(address: u64, len: u64) -> Option<Vec<u32>> {
    let mut bytes = vec![0u8; (len.min(SMALL) as usize) & !3];
    if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
        return None;
    }
    Some(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect())
}

/// Whether slot `index` of `heap` holds a texture view.
fn names_texture(heap: &crate::descriptor::Heap, index: u32) -> bool {
    heap.handle(index).and_then(crate::descriptor::view).as_ref().is_some_and(crate::descriptor::host::is_texture_view)
}

impl State {
    /// The candidate source slots of a bake draw of pipeline `p` (see the
    /// module's note), each once, in `heap`.
    pub(super) fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        let roots = self.roots_ref(false);
        let mut slots: Vec<u32> = Vec::new();
        let mut take = |words: Option<Vec<u32>>| {
            if let Some(words) = words {
                slots.extend(slot_candidates(&words, |w| names_texture(heap, w)).into_iter().map(|(_, s)| s));
            }
        };
        for stage in &p.stages {
            let t = stage.translated();
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let range = match &view {
                    View::Constant(address, size) => Some((*address, u64::from(*size))),
                    other => crate::descriptor::host::buffer_range(other),
                };
                if let Some((address, len)) = range
                    && len <= SMALL
                {
                    take(words_at(address, len));
                }
            }
        }
        for root in roots {
            match root {
                Root::Constants(words) => take(Some(words.to_vec())),
                // (Its buffer's length is not known here: the first 512
                // bytes, as the slot listing reads.)
                Root::View(address) if *address != 0 => take(words_at(*address, ROOT_VIEW)),
                _ => {}
            }
        }
        slots.sort_unstable();
        slots.dedup();
        slots
    }
}

#[cfg(test)]
mod tests {
    use super::slot_candidates;

    /// The words that name a texture view are the candidates, with their
    /// place; zeros never are.
    #[test]
    fn words_naming_texture_views_are_candidates() {
        let words = [0, 5, 7, 0x8000_0000, 5, 12];
        let names = |w: u32| matches!(w, 0 | 5 | 12);
        assert_eq!(slot_candidates(&words, names), [(1, 5), (4, 5), (5, 12)]);
        assert!(slot_candidates(&[], names).is_empty());
    }
}
