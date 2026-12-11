# Triangulation without known correspondence: `triangulate_unsorted` (branch `triangulate-unsorted`)

`Camerasystem.triangulate_nopointcorr` triangulates detections whose order differs between cameras. This branch
puts it and the approach of the multitrackpy LED tracker into one method:

```python
cs.triangulate_unsorted(AB, offsets=None, linedist_thres=0.2, method='all_pairs', return_info=False, ...)
```

 * `method='all_pairs'` (default): the approach of multitrackpy, described below.
 * `method='main_camera'`: the code of `triangulate_nopointcorr`, moved without changes to what it computes.
 * `triangulate_nopointcorr(AB, offsets, linedist_thres, discard_ambiguities, max_points)` still exists, with
   its arguments and results, and calls `method='main_camera'` (its `max_points` is `max_main_points` there).
   The first version of multitrackpy and its MATLAB-compatible method reproduce reference results with it, so
   they need no change. Checked: 1800 calls on random scenes with 2, 4 and 6 cameras and four settings return
   exactly the same arrays as before the change.
 * Both methods take `offsets=None` and `return_info=True` (index of the image coordinate of each camera per
   point, and the rms distance of the lines from the point).

The docstring of the method has the two procedures and a table of their differences. The names in the tables
below, "nopointcorr" and "unsorted", are `method='main_camera'` and `method='all_pairs'`.

## What limits `triangulate_nopointcorr`

Read from the code (`camerasystem.py`):

1. **One main camera.** The camera with the most detections (up to `max_points`) defines the points. A point that
   this camera does not see is never found, even if all other cameras see it. Clutter in a camera makes it the
   main camera.
2. **`max_points`.** Cameras with more detections cannot be main camera; if all have more, the result is empty.
3. **Matches only against the main camera.** Whether the lines of the other cameras also meet each other is not
   checked. For each main line, every other camera contributes its closest line below the threshold.
4. **The line distance is not a distance.** `helper.get_line_dist` is `|(e1 x e2) . (r1 - r2)|` without dividing
   by `|e1 x e2|`, i.e. the distance times the sine of the angle between the lines. `linedist_thres` therefore
   is wider for cameras that look in similar directions (the case in which correspondence is most ambiguous).
5. **No check that the point is in front of the cameras**, and no check of the result: the intersection of all
   collected lines is returned however far the lines are from it.
6. A Python loop over all pairs of lines.

## `triangulate_unsorted`

`helper.triangulate_bundles` (works on camera positions and line directions; the method of `Camerasystem` wraps
it):

1. Every pair of cameras proposes points: pairs of lines that pass closer than `linedist_thres` (true distance)
   in front of both cameras. One closed form expression per pair of cameras, no loop over lines.
2. Proposals closer than `cluster_dist` are the same point (connected components). A point seen by k cameras
   collects k (k - 1) / 2 proposals.
3. Each point is intersected from the lines of all its cameras; lines further than `linedist_thres` from the
   result are dropped and the point is computed again.
4. Points are sorted by the number of cameras, then by residual. With `exclusive=True` (default) each detection
   is used for one point only, best points first. This is what removes ghost points (lines of two different
   points that happen to pass each other): they are supported by fewer cameras than the real points they
   borrow lines from.

Options: `min_cams`, `max_points` (best ones are kept, not a precondition), `return_info=True` returns the
detection index per camera and the rms line distance for each point - i.e. the correspondence, which
`triangulate_nopointcorr` computes but does not return. Input may be a list of `(M_i, 2)` arrays or one array
with NaN rows. `offsets=None` is allowed.

## Comparison

Synthetic: cameras on a ring looking at the centre (distance about 83, focal length 1400 px), 8 points of an LED
head stage (extent about 5, i.e. dense points), random orientation and position, 0.15 px noise, detections
randomly missing per camera, uniformly distributed clutter detections, 300 frames per row,
`linedist_thres=0.2`. "Found": points seen by at least two cameras that are in the result within 0.1.
"False": returned points that are no true point. `triangulate_nopointcorr` was run with `max_points=30` so that
the limit does not apply.

| Scenario | Method | Found | False per frame | ms per frame |
|---|---|---|---|---|
| 4 cams, nothing missing, no clutter | nopointcorr | 97.5 % | 0.19 | 2.8 |
| | unsorted | 99.7 % | 0.01 | 3.3 |
| 4 cams, 10 % missing, 1 clutter per cam | nopointcorr | 95.3 % | 0.23 | 3.0 |
| | unsorted | 99.0 % | 0.04 | 2.9 |
| | unsorted, `min_cams=3` | 92.7 % | 0.02 | 2.0 |
| 4 cams, 25 % missing, 3 clutter per cam | nopointcorr | 80.9 % | 0.68 | 3.5 |
| | unsorted | 97.6 % | 0.39 | 2.5 |
| | unsorted, `min_cams=3` | 77.4 % | 0.04 | 1.7 |
| same, two objects (16 points) | nopointcorr | 75.3 % | 1.42 | 8.7 |
| | unsorted | 97.0 % | 0.53 | 5.1 |
| 2 cams, 10 % missing, 1 clutter per cam | nopointcorr | 88.5 % | 0.11 | 1.1 |
| | unsorted | 95.9 % | 0.25 | 1.1 |
| 6 cams, 10 % missing, 1 clutter per cam | nopointcorr | 95.0 % | 0.40 | 4.9 |
| | unsorted | 97.6 % | 0.24 | 5.7 |

Reading:

 * More points are found in every scenario, most clearly when detections are missing (the main camera
   limitation), and there are fewer false points with three or more cameras.
 * With two cameras there is no third view to reject a ghost; the new method returns more of both (more
   points, more false ones). `exclusive` is the only protection there.
 * `min_cams=3` is the setting for few false points; it gives up the points seen by two cameras only.
 * `exclusive=False` is not usable for dense points (17 to 50 false points per frame in these scenarios); it is
   kept for callers that want all hypotheses.
 * Run time is about the same. The remaining Python loop is over points, not over pairs of lines.

Not tested: real data, cameras with mirrors, more than 6 cameras, very many detections (the proposals are
clustered through a full distance matrix, which is quadratic in their number).

## Suggestions

 * Use `triangulate_unsorted` with its default in new code. The name `triangulate_nopointcorr` gives a
   `DeprecationWarning` that names the equivalent call; its users (multitrackpy `v1` and `methods/legacy.py`)
   can switch to
   `triangulate_unsorted(..., method='main_camera', max_main_points=...)` once a calibcamlib with this method
   is released. Other users were not searched for.
 * **Dependency:** `helper.triangulate_bundles` uses `bbo.geometry.closest_points_between_line_pairs` (closest
   approach of two lines, broadcasting over any number of pairs), which is new on the branch
   `geometry-extensions` of bbo. This branch therefore needs that one; `calibcamlib.helper` cannot be imported
   with a bbo that does not have the function. The required bbo version in `pyproject.toml` (`bbo-bbo>=0.5.0`)
   has to be raised to the release that contains it.
 * `helper.intersect` was a copy of `bbo.geometry.intersect` and is now imported from there
   (`calibcamlib.helper.intersect` still works). Compared before the change: identical results for one set of
   lines and for stacks of sets (also with NaN lines, parallel lines, 2d, float32), same run time. The function
   of bbo additionally accepts integer directions in stacks, where the copy raised. For stacks of line sets
   this again needs the bbo branch: the function of bbo `main` raises there with numpy 2.
 * multitrackpy's own triangulation for building the LED model (`modelbuilder.triangulate_clean`) is stricter
   on purpose (a point is dropped if any of its lines has a second partner) and additionally uses blob areas;
   it stays there.

Tests: `python test/test_camerasystem.py` (`test_triangulate_unsorted`). Note that `python -m unittest discover`
does not work in this repository, because the directory `test` hides behind the `test` package of the standard
library.
