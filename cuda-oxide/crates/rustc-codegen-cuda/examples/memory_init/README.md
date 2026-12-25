# Memory Initialization (`ptr::write_bytes`, `mem::zeroed`, `MaybeUninit::zeroed`, `<[T]>::fill`)

End-to-end GPU regression test for issue #1752 covering device-side lowering of
`core::intrinsics::write_bytes` (`mir.memset` -> `llvm.memset.p<dst>.i<bits>`).

## Coverage

- `core::ptr::write_bytes`: zero and non-zero byte fills (`0x5A`), element-count
  scaling across `u8`, `u32`, `u64`, and `#[repr(C)]` structs, guard-byte
  preservation, zero-sized pointees (`()`, `[u32; 0]`, empty marker struct), and
  `SharedArray` (`addrspace(3)`) destination fills.
- `core::mem::zeroed`: scalars, `[u32; 8]`, `#[repr(C)]` structs with `bool` and
  padding, and `Option<u32>`.
- `core::mem::MaybeUninit::zeroed`: scalars, arrays, structs, and
  `MaybeUninit<NonZeroU32>::zeroed()` overwritten before `assume_init`.
- `<[T]>::fill`: `[u8]`, `[i8]`, `[bool]`, and `[u32]` with zero, uniform-byte
  (`0x5A5A_5A5A`), and non-uniform (`0x1234_5678`) patterns.

## Usage

```bash
cargo oxide run memory_init
cargo oxide run --emit-nvvm-ir --arch=sm_86 memory_init
```
