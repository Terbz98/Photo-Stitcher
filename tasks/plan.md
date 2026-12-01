# Implementation Plan: P1 panorama stitcher (M3-M5)

## Overview
M1-M2 are done (133 tests). Remaining: multi-image stitching, pyramid blend, live capture, evaluation.

## Architecture decisions
- Multi-image: estimate pairwise homographies between neighbours, compose to the centre image,
  one shared canvas. No bundle adjustment (out of scope; error accumulation is measured instead).
- Pyramid blend: Gaussian/Laplacian pyramids built with the reflect-padded separable filter;
  mask pyramid from the feather weights (binary seam at equal weight).
- `compose` generalizes from 2 images to a list; the 2-image call stays valid.
- Live capture is a separate script that saves frames to data/<set>/ and then calls the file pipeline.

## Dependency order
Task 1 (N-image compose) -> Task 2 (chain estimation) -> Task 4 (CLI for N images)
Task 3 (pyramid blend) depends on Task 1 only. Task 5 (capture) depends on Task 4.
Task 6 (evaluation) depends on 2, 3. Tasks 1 and 3 touch blend/compose: do them in sequence.

## Risks
| Risk | Mitigation |
|---|---|
| Error accumulates over a chain | Centre reference; measure on synthetic chains; limit to 4 images |
| Pyramid needs dimensions divisible by 2^levels | Pad canvas with reflect, crop after |
| No real photos | Synthetic chains now; real sets when a camera/phone is available |
| Canvas grows too large with perspective | 16 MP guard already raises a clean error |

## Parallelization
Task 3 can go to a subagent once Task 1 is merged. Task 6 after 2 and 3.
