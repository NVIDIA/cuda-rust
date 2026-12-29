# Virtual Memory Management and Peer Access

`DeviceBuffer<T>` allocates physical pages, maps a virtual address, and sets permissions in one call. When you need finer control (growing buffers without copying, aliasing one physical allocation across multiple virtual ranges, or sharing physical GPU pages directly across NVLink / PCIe), `cuda_core::vmm` and `cuda_core::peer` expose CUDA's Virtual Memory Management and Peer-to-Peer (P2P) APIs as RAII handles.

:::{seealso}
Full runnable multi-GPU tests live in [`cuda-core/tests/vmm_p2p.rs`](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-core/tests/vmm_p2p.rs) alongside [`cuda-core/src/vmm.rs`](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-core/src/vmm.rs) and [`cuda-core/src/peer.rs`](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-core/src/peer.rs).
:::

```{figure} images/vmm-and-p2p.svg
:align: center
:width: 100%

Left: the four-step VMM allocation lifecycle and reverse drop order. Right: mapping one physical allocation on GPU 0 into independent virtual reservations on GPU 0 and GPU 1.
```

---

## 1. Directional Peer Access (cuda_core::peer)

Two GPUs in the same host cannot always access each other's memory directly, and P2P permissions are **directional**. Always query `can_access_peer` first:

```rust
use cuda_core::{CudaContext, DriverError, peer};

fn setup_bidirectional_p2p() -> Result<(), DriverError> {
    let ctx0 = CudaContext::new(0)?;
    let ctx1 = CudaContext::new(1)?;

    if !peer::can_access_peer(&ctx0, &ctx1)? {
        return Ok(()); // Fall back to pinned-host staging
    }

    peer::enable_peer_access(&ctx0, &ctx1)?; // GPU 0 -> GPU 1
    peer::enable_peer_access(&ctx1, &ctx0)?; // GPU 1 -> GPU 0

    // Synchronize all peer streams/contexts before disabling:
    ctx0.synchronize()?;
    ctx1.synchronize()?;
    peer::disable_peer_access(&ctx0, &ctx1)?;
    peer::disable_peer_access(&ctx1, &ctx0)?;
    Ok(())
}
```

Enabling already-enabled access or disabling already-disabled access is a safe no-op.

---

## 2. Single-GPU VMM Lifecycle (cuda_core::vmm)

All VMM sizes must be rounded up to the device's hardware allocation granularity (often 2 MiB, never assume 4 KiB), and a mapped range stays inaccessible until `vmm::set_access` grants device permissions:

```rust
use cuda_core::{CudaContext, DriverError, memory, vmm};

fn vmm_roundtrip() -> Result<(), DriverError> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    // 1. Align requested size to hardware granularity
    let gran = vmm::allocation_granularity(ctx.cu_device())?;
    let size = vmm::align_size(4096, gran);

    // 2. Allocate physical pages, reserve VA space, map, and grant access
    let physical = vmm::PhysicalAllocation::new(ctx.cu_device(), size)?;
    let reservation = vmm::VirtualReservation::new(size, 0)?;
    let mapping = vmm::Mapping::new(reservation.base(), size, &physical, 0)?;
    vmm::set_access(reservation.base(), size, &[ctx.cu_device()])?;

    let input: Vec<u8> = (0..64).collect();
    let mut output = vec![0u8; 64];
    unsafe {
        memory::memcpy_htod_async(reservation.base(), input.as_ptr(), 64, stream.cu_stream())?;
        memory::memcpy_dtoh_async(output.as_mut_ptr(), reservation.base(), 64, stream.cu_stream())?;
    }
    ctx.synchronize()?;
    assert_eq!(input, output);

    // 3. Synchronize first, then drop in reverse dependency order:
    drop(mapping);
    drop(reservation);
    drop(physical);
    Ok(())
}
```

---

## 3. Sharing One Physical Allocation Across Two GPUs

One `PhysicalAllocation` on GPU 0 can back separate `VirtualReservation` + `Mapping` pairs for GPU 0 and GPU 1:

```rust
// Physical pages allocated once on GPU 0:
let physical = vmm::PhysicalAllocation::new(ctx0.cu_device(), size)?;

let res0 = vmm::VirtualReservation::new(size, 0)?;
let map0 = vmm::Mapping::new(res0.base(), size, &physical, 0)?;
vmm::set_access(res0.base(), size, &[ctx0.cu_device(), ctx1.cu_device()])?;

let res1 = vmm::VirtualReservation::new(size, 0)?;
let map1 = vmm::Mapping::new(res1.base(), size, &physical, 0)?;
vmm::set_access(res1.base(), size, &[ctx0.cu_device(), ctx1.cu_device()])?;
```

### Three rules to remember

1. **Virtual addresses need not match**: `VirtualReservation::new(size, 0)` lets the driver pick any free VA range, so `res0.base()` and `res1.base()` can have different numerical addresses even though they point to the same physical HBM pages. Always pass the `base()` belonging to the accessing GPU's mapping.
2. **Never wrap a VMM `CUdeviceptr` in an owning `DeviceBuffer`**: `DeviceBuffer` calls `cuMemFree` on drop, whereas VMM addresses must release via `cuMemUnmap` (`Mapping`), `cuMemAddressFree` (`VirtualReservation`), and `cuMemRelease` (`PhysicalAllocation`).
3. **Teardown order is caller-enforced**: `Mapping` does not lifetime-borrow `PhysicalAllocation` or `VirtualReservation`. Always synchronize every participating context, drop all `Mapping`s first, then `VirtualReservation`s, and `PhysicalAllocation` last.

---

## API Summary

| API                                             | Drop / Effect                                      |
|:------------------------------------------------|:---------------------------------------------------|
| `vmm::allocation_granularity(device)`           | Queries required byte multiple for VMM sizes       |
| `vmm::align_size(size, granularity)`            | Rounds `size` up to `granularity`                  |
| `PhysicalAllocation::new(device, size)`         | `cuMemCreate` (`cuMemRelease` on drop)             |
| `VirtualReservation::new(size, alignment)`      | `cuMemAddressReserve` (`cuMemAddressFree` on drop) |
| `Mapping::new(va, size, &physical, offset)`     | `cuMemMap` (`cuMemUnmap` on drop)                  |
| `vmm::set_access(va, size, devices)`            | Grants read/write page permissions to `devices`    |
| `peer::{can_access,enable,disable}_peer_access` | Queries, enables, or disables directional P2P      |
