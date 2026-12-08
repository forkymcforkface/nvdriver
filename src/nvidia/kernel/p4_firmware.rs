//! Tesla P4 signed-client image and its same-device framebuffer reservations.
use crate::{
    acr_bringup::initialize_composed, firmware_pack::LoadedPack, gpu::LockedGpuRegisters,
    nvdec_bringup::Storage,
};
use core::{mem, slice};
use nv_rs_core::{
    gpu::{
        acr_load,
        firmware_unpack::Workspace,
        nvdec_hs_run as falcon,
        wpr_blob::{self, Gp104Regions, ImageBuffer},
    },
    mmu::placement,
};

pub(crate) struct WprInputs(wpr_blob::Inputs);

/// The Falcon owns the class array allocated by StateLoad until StateUnload.
pub(crate) struct FalconClassWords {
    storage: Storage,
    words: usize,
}

impl FalconClassWords {
    pub(crate) fn allocate(words: usize) -> Option<Self> {
        let bytes = words.checked_mul(mem::size_of::<u32>())?;
        let storage = Storage::zeroed(bytes).filter(|storage| storage.aligned_for::<u32>())?;
        Some(Self { storage, words })
    }
}

impl AsRef<[u32]> for FalconClassWords {
    fn as_ref(&self) -> &[u32] {
        // StateLoad allocated this many zero-initialized, aligned words.
        unsafe { slice::from_raw_parts(self.storage.pointer.cast::<u32>().as_ptr(), self.words) }
    }
}

impl AsMut<[u32]> for FalconClassWords {
    fn as_mut(&mut self) -> &mut [u32] {
        // The owning allocation remains exclusive for this mutable borrow.
        unsafe { slice::from_raw_parts_mut(self.storage.pointer.cast::<u32>().as_ptr(), self.words) }
    }
}

impl WprInputs {
    /// Called with the posted GPU's register lock, before staging its signed clients.
    pub(crate) fn read(io: &mut LockedGpuRegisters) -> Result<Self, i32> {
        const HWCFG: u32 = 0x108;
        Ok(Self(wpr_blob::Inputs {
            // stage_gp104 supplies the address from the primary allocation.
            region_base: 0,
            pmu_debug_word: io.read(falcon::REG_10AC08)?,
            nvdec_select_word: Some(io.read(falcon::REG_21644)?),
            pmu_hwcfg: io.read(acr_load::PMU_BASE + HWCFG)?,
            sec2_hwcfg: io.read(acr_load::SEC2_BASE + HWCFG)?,
        }))
    }
}

struct CpuImage(Option<Storage>);
impl ImageBuffer for CpuImage {
    fn storage(&mut self, bytes: usize) -> Option<&mut [u8]> {
        let block = self.0.insert(Storage::zeroed(bytes)?);
        // This slice exclusively borrows the new allocation for the requested length.
        Some(unsafe { slice::from_raw_parts_mut(block.pointer.cast::<u8>().as_ptr(), bytes) })
    }
}

/// Kept with the owning internal heap until both framebuffer reservations retire.
pub(crate) struct Staged {
    image: Storage,
    description: Storage,
    pub(crate) inputs: wpr_blob::Inputs,
    pub(crate) regions: Gp104Regions,
}

impl Staged {
    /// On failure the original heap and all previously placed objects remain owned.
    #[inline(never)]
    pub(crate) fn new<const N: usize>(
        pack: &LoadedPack,
        heap: &mut placement::InternalHeap<N>,
        inputs: WprInputs,
    ) -> Result<Self, i32> {
        let pack = pack.pack().map_err(|err| err.errno())?;
        let inputs = inputs.0;
        let size = wpr_blob::Firmware::Gp104
            .scratch_bytes(&pack, inputs.nvdec_select_word.ok_or(-22)?)
            .map_err(|_| -22)?;
        let scratch = Storage::zeroed(size).ok_or(-12)?;
        let workspace = Storage::zeroed(mem::size_of::<Workspace>())
            .filter(|storage| storage.aligned_for::<Workspace>())
            .ok_or(-12)?;
        let description = Storage::zeroed(mem::size_of::<wpr_blob::Composed>())
            .filter(|storage| storage.aligned_for::<wpr_blob::Composed>())
            .ok_or(-12)?;
        let mut image = CpuImage(None);
        // Each allocation is exclusively owned here. Zeroed storage is a valid decoder
        // workspace. Initialize the description before lending it to the image writer.
        let result = unsafe {
            let desc = description.pointer.cast::<wpr_blob::Composed>().as_ptr();
            initialize_composed(desc);
            wpr_blob::stage_gp104(
                heap,
                &pack,
                &inputs,
                &mut *workspace.pointer.cast::<Workspace>().as_ptr(),
                slice::from_raw_parts_mut(scratch.pointer.cast::<u8>().as_ptr(), size),
                &mut image,
                &mut *desc,
            )
        };
        let regions = result.map_err(|err| match err {
            wpr_blob::Error::Output if image.0.is_none() => -12,
            wpr_blob::Error::Placement(_) => -28,
            _ => -22,
        })?;
        Ok(Self {
            // Successful composition wrote the complete CPU image.
            image: image.0.unwrap(),
            description,
            inputs: wpr_blob::Inputs {
                region_base: regions.primary.address,
                ..inputs
            },
            regions,
        })
    }

    pub(crate) fn description(&self) -> &wpr_blob::Composed {
        unsafe {
            self.description
                .pointer
                .cast::<wpr_blob::Composed>()
                .as_ref()
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        let length = self.description().total_bytes as usize;
        unsafe { slice::from_raw_parts(self.image.pointer.cast::<u8>().as_ptr(), length) }
    }
}
