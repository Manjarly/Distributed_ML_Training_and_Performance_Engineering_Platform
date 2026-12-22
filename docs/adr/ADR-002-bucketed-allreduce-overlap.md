# ADR-002: Reverse-Order Gradient Bucketing & Backward-Hook AllReduce Overlap

**Status:** Accepted

## Context
Naive DDP launches one synchronous `dist.all_reduce` per parameter tensor after `loss.backward()` completes. This incurs `O(num_params)` collective launch latencies (hundreds of small messages) and leaves the interconnect completely idle during the entire backward pass.

## Decision
Implement `BucketedOverlapDDP` (`training_platform/distributed/ddp.py`):
1. Deduplicate tied weights and group parameters in **reverse registration order** (matching autograd backward completion order) into contiguous flat buffers capped by `bucket_cap_mb`.
2. Register `register_post_accumulate_grad_hook` on each parameter. When the last parameter in a bucket completes backward, fire `dist.all_reduce(buf, async_op=True)` immediately so communication overlaps with earlier layers' backward compute.
3. In `sync_gradients()`, await only the remaining in-flight handles and scatter averaged gradients back to `.grad`.

## Trade-offs
- **Bucket size tuning:** Too small → high collective launch overhead; too large → late first-bucket launch reduces overlap with backward compute.
- **Memory overhead:** Flat bucket buffers temporarily duplicate one bucket's worth of gradients (`bucket_cap_mb`), which is negligible relative to activation memory.
