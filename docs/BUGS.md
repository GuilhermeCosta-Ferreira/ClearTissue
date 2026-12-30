# Known bugs in the pipeline

Found on 2026-12-30 while making the paper figures. Nothing here has been fixed yet. Each bug was checked on the saved data; where a fix was tried, it was on a copy, outside the repo.

| # | Bug | What it affects | How bad | Re-run needed after the fix |
|---|---|---|---|---|
| 1 | Each cell is counted about 3 times | Region and spinal level tables | High | Only the analysis (fix B) |
| 2 | Straightening shortens the bends | Cord length, cells, atlas position | High | Pipelines 1 and 2, and new crop numbers |
| 3 | The cell mask uses the wrong circle | Cells, mostly in `01GT-Virus` | High for the ground truth, low for the others | Pipeline 2 from the mask step |
| 4 | Registration copies cells | Cell counts, differently per cord | Medium | Registration |
| 5 | Fixed code can be skipped by the step reuse | Any re-run after a fix | High when fixing the others | None |
| 6 | Three cords were registered with old code | 193R, 210B, 212B | Medium | Registration of those three |
| 7 | Five small ones | Rare cases or the rotation window | Low | See below |

## 1. Each cell is counted about 3 times

**What happens.** A cell is one small square (voxel) with the value 1. The rotate step turns the image and blends neighbouring voxels, as you would for a photo. One cell becomes a small smudge over 3 or 4 voxels, with values such as 0.4, 0.3 and 0.3. The tables then count every voxel above 0, so that one cell counts as 3 or 4.

**Proof.** In 212B, 264,237 cells were detected, but the saved region table says 587,592. The rotate step multiplies the number of cell voxels by 2.9 to 3.5 depending on the cord, so the error does not cancel out when you compare cords. 120Rest was rotated by exactly 180°, where no blending is needed, and is not inflated at all.

**Where.** `domain_model/transformations/utils/rotate.py:185` (`order=1` is also used for the cells), `domain_model/analysis/region_overlap.py:153` and `domain_model/analysis/spinal_level.py:167` (both count voxels above 0).

**Suggested fix.** Do both:

- **A. Do not blend cells.** Give `rotate_volume_xy` an `order` argument and have `RotateSample` pass `order=0` for the cells. Tested on 211B: 180,908 cells before the rotation, 180,865 after.
- **B. Add up the values instead of counting voxels.** The smudge still adds up to 1, so this corrects the tables without re-running the pipeline. Tested on 211B: the table total goes from 500,627 to 157,949. The rest of the 261,121 detected cells were cropped away, lost in bug 2 or lie outside the atlas. Fix B also counts two cells in the same voxel as two; today they count as one.

```python
# region_overlap.py, _direct_cell_counts
counts = np.bincount(
    annotation.ravel(), weights=cells.data.ravel(), minlength=n_labels
)
# and round instead of cutting off the decimals:
return {label: round(float(c)) for label, c in enumerate(counts) if c}
```

`spinal_level.py` needs the same change: add up the cell values in each level instead of counting voxels.

## 2. Straightening shortens the bends

**What happens.** To straighten the cord, the code takes one cut for each slice of the original image. Where the cord runs diagonally, moving one slice forward in the image means moving further than one slice along the cord. The cuts are then too far apart, and the cells between two cuts are lost. It is like measuring a winding road by its distance on the map.

**Proof.** The real length, measured along the centreline between the crop points, is 7% to 40% longer than the straightened cord (median 19%). The worst is 195B: about 28 mm in reality, 20 mm after straightening. In 8 of the 10 cords compared, the share of cells lost at this step matches the missing length. In 211B, 21% of the cells between the crop points are lost.

**Why it matters.** Bent parts are squeezed and straight parts are not, so spinal levels can land in the wrong place on the atlas. Any length in mm measured after this step is too short, including the scale bars and the "position along the cord" axes of the paper figures.

**Where.** `domain_model/transformations/utils/stretch.py:24`, the loop with one cut per original slice.

**Suggested fix.** Place the cuts at equal distances along the centreline:

```python
# stretch.py, stretch_tissue, before the loop
steps = np.linalg.norm(spinal_direction, axis=1)
distance = np.concatenate(([0.0], np.cumsum(steps[1:])))
even = np.arange(0.0, distance[-1], 1.0)
centers = np.column_stack([np.interp(even, distance, c) for c in spinal_centers.T])
directions = np.column_stack([np.interp(even, distance, d) for d in spinal_direction.T])
# then loop over centers and directions, with len(even) slices in the output
```

Tested on 211B, between the crop points: 229,289 cells detected, 180,753 kept today, 225,078 kept with even cuts.

**Decide before fixing.** The cords get longer, so every `start_slice` and `end_slice` has to be chosen again. Six cords (79E, 81E, 193R, 210B, 211B and 212B) also become longer than the atlas (31.3 mm), and the atlas matching stops with an error when the cord is longer than the atlas. You would need to either scale each cord to the atlas length or let the ends stick out.

## 3. The cell mask uses the wrong circle

**What happens.** The mask step draws a circle around the tissue and erases what is outside. For the cells it draws a second circle, fitted to the cells themselves. When the cells sit in one small cluster, that circle is small and off to one side, and real cells inside the cord are erased.

**Proof.** In `01GT-Virus`, 42 of 153 cells are erased (28%), and all of them are inside the tissue circle. Almost none were in the labelled cluster at L3–L4 (47.9 to 46.8 cells), but elsewhere 39% were erased. The labelling therefore looks more specific than it is. The share of L3–L4 cells inside lamina 9 is 68%, and 66% in the worst case. In the other cords, the step removes 0% to 5% of the cells.

**Where.** `domain_model/transformations/CylindricalMaskSample.py:24` and `utils/noise.py:20`.

**Suggested fix.** Build the circle once, from the tissue, and use it for both. `clear_external_points` can return the mask instead of the margin:

```python
# CylindricalMaskSample.apply
masked_tissue, mask = clear_external_points(batch.tissue)
masked_cells = batch.cells.copy_with(
    data=np.where(mask[None, :, :], batch.cells.data, 0)
)
```

Tested on `01GT-Virus`: the tissue circle keeps all 153 cells.

## 4. Registration copies cells

**What happens.** Each slice is stretched or shrunk to fit its atlas slice. When a small slice is enlarged, the voxels are repeated to fill the space, and a cell sitting in one of them is repeated too. When a slice is shrunk, some cells disappear.

**Proof.** The number of cells is multiplied by 0.98 to 1.68 at this step, depending on the cord (1.68 in 198B). Cords smaller than the atlas gain the most.

**Where.** `domain_model/transformations/utils/inverse_tissue_mapped_registration.py:76`, where the cells are warped as an image. `inverse_mapped_registration.py` works the same way.

**Suggested fix.** Not tested yet.

- **Simple:** after warping a slice, multiply its cells so that the total is the same as before the warp. Counts are then right per slice, and close to right per region.
- **Best:** keep the cells as a list of coordinates through the whole pipeline and move the coordinates. This would also remove bug 1, but it is a bigger change.

## 5. Fixed code can be skipped by the step reuse

**What happens.** To save time, a step is skipped if it was already run with the same input, settings and code. "Same code" only looks at the step's own class, not at the helper files in `utils/`, and most of the bugs above are in helper files. If you fix only a helper and re-run, the pipeline can silently reuse the old, wrong result.

**Where.** `service/hash/transformation.py:17`.

**Suggested fix.** Increase `SERIALIZATION_VERSION` every time a helper changes, which makes every step run again. A longer-term fix is to include the helper files in the check.

## 6. Three cords were registered with old code

**What happens.** 193R, 210B and 212B were registered on 2 October. The fix of 6 October (`25c352c`) now forces the whole cord to fit inside the atlas. In these three, the cord starts before the atlas does, so its first 73, 17 and 38 slices were thrown away. The current code would place all three at the first atlas slice.

**Suggested fix.** Run the registration again for these three, ideally after fixing bug 2, because that changes the atlas position.

## 7. Small ones

These were found by reading the code. None of them was seen to change the saved results.

- **The slice slider in the rotation window stops too early** (`utils/rotate.py:130`). It uses the image height (about 130) as its maximum instead of the number of slices (about 1000), so you can only check the angle near the neck. Fix: `valmax=volume.shape[0] - 1`.
- **Choosing exactly -1° in the rotation window crashes** (`utils/rotate.py`). The code uses -1 to mean "not chosen yet". Fix: use `None` for that.
- **When a registration is retried, the worse attempt is kept** (`utils/inverse_tissue_mapped_registration.py:83`, and the same loop in `inverse_mapped_registration.py`, `mapped_registration.py` and `register.py`). A lower score is better here, but the code keeps the highest. It only matters when the first attempt fails, which did not happen in the 3 slices I tried. Fix: start `best_metric` at `float("inf")`, use `min`, and keep an attempt when its score is `<=` the best.
- **An empty slice would shift the untwist of the cells** (`utils/untwist.py:77`). Skipped slices are not recorded, so every later slice of cells would get its neighbour's rotation. None of the 9 cords I checked has an empty slice. Fix: store the result together with its slice number.
- **Loading once and running twice would scale the cells twice** (`utils/scale_points.py:25`). The raw cell coordinates are changed in place. `run.py` loads the data fresh each time, so it is safe today. Fix: start with `points = points.copy()`.

## Not bugs, but worth writing in the methods

The atlas position is picked by hand from a list of candidates. In three cords the one used is not the top-scoring one: `01GT-Virus` (second, 0.7 mm away), 32E (second) and 189R (fourth). The scores are very close, but a reviewer may ask how the choice was made.

## Suggested order

1. Bug 1, fix B. It corrects the tables today, without re-running the pipeline.
2. Bug 5, so the next fixes really take effect.
3. Bugs 1A, 3 and 4 in the code.
4. Bug 2, after deciding what to do with cords longer than the atlas.
5. Re-run everything once: pipeline 1, new crop numbers, then pipeline 2. This also solves bug 6.
