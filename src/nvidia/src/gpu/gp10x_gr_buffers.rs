//! Pascal GR attribute allocation arithmetic shared with context programming.

#[macro_export]
macro_rules! gp104_firmware_file {
    ($name:literal) => {
        concat!("nvidia/gp104/", $name, ".bin\0").as_bytes()
    };
}

// GP104 graphics context parameters from Nouveau ctxgp104.c and gp104.c.
#[derive(Clone, Copy)]
pub struct ChipGr {
    pub gpc_nr: u32,      // func->gpc_nr (max GPCs; layout stride of 0x405ba0 table)
    pub tpc_nr: u32,      // func->tpc_nr (max TPCs per GPC; stride of 0x4041c4 mask)
    pub ppc_nr: usize,    // func->ppc_nr (max PPCs per GPC)
    pub alpha: u32,       // grctx->alpha_nr
    pub alpha_max: u32,   // grctx->alpha_nr_max
    pub beta: u32,        // grctx->attrib_nr
    pub gfxp: u32,        // grctx->gfxp_nr
    pub token_limit: u32, // grctx->bundle_token_limit
}

pub const GP104_GR: ChipGr = ChipGr {
    gpc_nr: 6,
    tpc_nr: 5,
    ppc_nr: 3,
    alpha: 0x800,
    alpha_max: 0xc00,
    beta: 0x320,
    gfxp: 0xba8,
    token_limit: 0x900,
};
pub const BUNDLE_BYTES: u32 = 0x3000;
pub const PAGEPOOL_BYTES: u32 = 0x20000;
pub const PAGE_BYTES: usize = 0x1000;
pub const LEAF_BYTES: usize = 0x200000;

pub const fn attribute_bytes(
    alpha_max: u32,
    gfxp: u32,
    gpcs: u32,
    ppcs: u32,
    tpcs: u32,
    ppc_tpc_max: u32,
) -> u32 {
    let records = alpha_max * tpcs + gpcs * gfxp * ppcs * ppc_tpc_max;
    (records * 32).next_multiple_of(128)
}

pub const fn golden_bytes(attributes: u32) -> usize {
    ((BUNDLE_BYTES + PAGEPOOL_BYTES + attributes) as usize).next_multiple_of(PAGE_BYTES)
}

pub const fn instance_bytes(mapped_bytes: usize, virtual_base: u64) -> usize {
    let offset = (virtual_base % LEAF_BYTES as u64) as usize;
    (5 + (offset + mapped_bytes).div_ceil(LEAF_BYTES)) * PAGE_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximum_accepted_topology_fits_derived_page_tables() {
        let capacity = golden_bytes(attribute_bytes(0xc00, 0xba8, 6, 3, 30, 5));
        assert_eq!(capacity, 0xb26000);
        for gpcs in 1..=6 {
            for tpcs in gpcs..=gpcs * 5 {
                for ppc_tpc_max in 1..=5 {
                    assert!(
                        golden_bytes(attribute_bytes(0xc00, 0xba8, gpcs, 3, tpcs, ppc_tpc_max))
                            <= capacity
                    );
                }
            }
        }
        let mapped = 0x80000 + 0x2c0000 + 2 * PAGE_BYTES + capacity;
        assert_eq!(instance_bytes(mapped, 0x2000000), 13 * PAGE_BYTES);
        assert!(mapped <= 8 * LEAF_BYTES);
        assert!(mapped > 7 * LEAF_BYTES);
        assert_eq!(instance_bytes(LEAF_BYTES, 0x1000), 7 * PAGE_BYTES);
    }
}
