//! VIcky (`VICTORY_PACKED_LEVELS`, `VICTORY_PARTIAL_MIP_CLAMP`,
//! `crate::miplevels`): host slots made again when the first level their
//! texture may show changed, beyond the spans of placed textures.
//!
//! The spans hold only the slots shaders pick by index (a slot a table read
//! lately is left out of them), so a table read in place kept the view it
//! was made with: from levels its texture no longer holds, or past levels
//! that have arrived since. `crate::miplevels` remembers the host slots the
//! heap's own making made a texture's views in (`miplevels::Making::slot`,
//! set in `make_slot`), and when a filling of the texture's staging buffer
//! changes its first level shown, they are made again here, at the next
//! texture pass, from the record each holds now, if that record still
//! shows the texture. A table a draw makes afresh is made for every list,
//! from the judgement of that moment, and needs nothing of this.

use super::{HostHeap, make};
use crate::descriptor::view_at;

impl HostHeap {
    /// The host slots of this heap whose texture's first level shown
    /// changed (`crate::miplevels::slots_due`), made again from their
    /// records if they still show that texture. Returns how many were.
    pub(crate) fn mip_slots_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        let due = crate::miplevels::slots_due(std::ptr::from_ref(self) as usize);
        if due.is_empty() {
            return 0;
        }
        let made = self.made_alone();
        let (mut remade, mut other) = (0u64, 0u64);
        for (host, start) in due {
            let Some(key) = made.key_of(host).filter(|&key| key != 0) else {
                other += 1;
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                other += 1;
                continue;
            };
            // The slot shows something else by now (made from another
            // record, or a pool slot given to another title slot).
            if !crate::miplevels::shows(&view, start) {
                other += 1;
                continue;
            }
            let _making = crate::miplevels::Making::slot(std::ptr::from_ref(self) as usize, host);
            if let Some(kept) = make(&view, self.cpu(host)) {
                self.keep(host, kept);
                remade += 1;
            }
        }
        crate::miplevels::remade(remade, other);
        remade as usize
    }
}
