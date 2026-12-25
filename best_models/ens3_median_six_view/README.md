# Best six-view model: ens3 + median multi-light fusion (76.82% AU-PRO@5%, public Can)

Same ens3 single-view ensemble as [`../ens3_single_view`](../ens3_single_view)
(74.01% per photo), with the six aligned captures of each scene fused by
**per-pixel median across lights** instead of the mean used previously.

**Score: 76.82% AU-PRO @ 5% pixel FPR** (vs 75.69% mean fusion, 69.36% for the
project champion's six-view result).

## Why median

A true Can defect is darker than its surround in all six lights (14/16 regions
in the public split), while specular/reflection false alarms appear in only a
minority of views. The per-pixel median across lights suppresses minority-view
hotspots while keeping persistent defects; trimmed mean (74.40% on ens1 maps)
and 2nd-smallest (73.67%) were also tested (`sixview.py`), median won on both
ens1 maps (74.61% vs 74.24% mean) and ens3 maps (76.82% vs 75.69%).

## How to reproduce

From the repository root, after building the ens3 maps
(see `../ens3_single_view/README.md`):

```sh
python -m breakthrough.sixview2     # median/mean/trimmed fusion + sharpen probe on ens3_maps.npz
```

`sixview.py` holds the fusion operators; `sixview2.py` applies them to the
ens3 ensemble maps. Scores: `results_sixview.json` (ens1 maps),
`results_sixview2.json` (ens3 maps) in this folder.

Note: this is the multi-view protocol (all aligned photos of a part available
at prediction time), reported separately from the single-image number above.
