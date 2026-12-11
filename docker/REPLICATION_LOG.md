---
venue: ICRA
year: 2018
repo: nqanh__affordance-net
url: https://github.com/nqanh/affordance-net
commit: 8db1b3f
paper: "AffordanceNet: An End-to-End Deep Learning Approach for Object Affordance Detection"
languages: Python 2, C++/CUDA (bundled Caffe fork)
ros: none (optional ROS Indigo camera demo not replicated)
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/Makefile.config, docker/patch_numpy.sh, docker/pyshim/Image.py, docker/prepare_iitaff.py, docker/eval_iitaff.py, docker/run_demo.sh
base_image: nvidia/cuda:11.8.0-devel-ubuntu18.04
gpu_required: yes (training ~11 GB VRAM; CPU-only inference possible but slow)
data: downloaded raw IIT-AFF dataset (5.4 GB zip, 6.3 GB without depth) and VGG16 ImageNet weights (py-faster-rcnn imagenet_models.tgz, 1 GB)
demo: evaluates the newest trained snapshot on 300 IIT-AFF test images with the weighted F-measure and prints [demo] RESULT
run_command: "docker build -t osrr/nqanh__affordance-net:demo . && docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo bash docker/run_demo.sh prep && ... run_demo.sh train 7000 5250 && docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo"
result: partial
result_detail: "authors' pretrained model and pre-formatted data are offline; retrained from ImageNet VGG16 with the authors' Caffe code for 7000 iters (3.5% of the 200k schedule, 3.8 h): IIT-AFF test F_beta^w 44.05 (all 2651 images) vs 73.35 in the paper; display/hit/contain/engine 65-77, cut/pound ~0"
fixes: Caffe fork built unmodified for sm_86 with CUDA 11.8 and cuDNN off; numpy>=1.12 float-index casts in lib/ (image copy); "import Image" shim; IIT-AFF converted to VOC + .sm masks ourselves; clip_gradients 100 added (authors' solver diverged at iter ~50); test max_per_image 100 -> 20 in eval to avoid OOM
image_size: 7.8 GB
build_minutes: 6
work_minutes: 110
date: "2026-12-11"
---

## Summary

The earlier classic-round run skipped this repository for neural-network work (`skipped_nn`). This rerun
on the training machine builds the authors' bundled Caffe fork for an Ampere GPU and trains AffordanceNet
with the authors' own training code (`tools/train_net.py`, their prototxts and config) on IIT-AFF. The
released model `AffordanceNet_200K.caffemodel` and the authors' pre-formatted training archive can no
longer be downloaded: both Google Drive links require sign-in and both OneDrive links return 404. So the
released model could not be evaluated, and the data had to be rebuilt from the raw IIT-AFF dataset, which
is still downloadable. Training used a reduced schedule: 7000 iterations (3.5% of the paper's 200k), about
3.8 h on the RTX 3080 Laptop GPU. On the full IIT-AFF test split (2651 images) the average F_beta^w is
**44.05, against 73.35 in the paper**. The pipeline works end to end, and several affordances are already
close to the paper (display 76.7 vs 77.8, hit 75.3 vs 70.8). The fine-grained small-part affordances (cut,
pound, support) are still near 0-20 after this short schedule. Result: `partial`, because the paper's
headline number was not reached within the training budget and the released model is unavailable.

## Repository

HEAD 8db1b3f (upstream unchanged). `caffe-affordance-net/` is a py-faster-rcnn-style Caffe fork with
ROIAlignment and Python layers. `lib/` holds the dataset reader (`pascal_voc.py`, hard-coded for IIT-AFF
with numeric image names), mask-target generation (`rpn/proposal_target_layer.py`, which reads `.sm`
pickles), and test code (`fast_rcnn/test.py:im_detect2`). `models/pascal_voc/VGG16/faster_rcnn_end2end/`
contains the train/test prototxt and the solver (lr 0.001, step at 150k, iter_size 2).
`experiments/scripts/faster_rcnn_end2end.sh` is the training entry point (200k iterations). The interactive
`tools/demo_img.py` and the ROS `tools/demo_asus.py` need the released model. There is no evaluation
(F_beta^w) code in the repo.

## Steps

1. **Downloads.** gdown on both Google Drive IDs (old `0Bx3...` IDs) fails with "Cannot retrieve the public
   link"; curl is redirected to accounts.google.com sign-in. Both SharePoint/OneDrive mirrors return
   `404 FILE NOT FOUND`. The IIT-AFF site (sites.google.com/site/iitaffdataset) links a working Drive file,
   `IIT_Affordances_2017.zip` (5.4 GB), with rgb/, affordances_labels/ (per-pixel txt), object_labels/,
   deep/, train_and_val.txt (6184), val.txt, and test.txt (2651), which is the paper's 70/30 split.
   The VGG16 ImageNet init (`VGG16.v2.caffemodel`) still comes from py-faster-rcnn's Dropbox
   `imagenet_models.tgz`.
2. **Caffe for Ampere.** The image is `nvidia/cuda:11.8.0-devel-ubuntu18.04`, with Python 2.7, OpenCV 3.2,
   Boost and protobuf 3.0 from apt. `docker/Makefile.config` sets `CUDA_ARCH` to sm_86 only,
   `USE_CUDNN := 0` (the fork's cuDNN wrappers predate cuDNN 8), OpenBLAS and `WITH_PYTHON_LAYER`. The fork
   built with **no source patches** (`make all pycaffe`, 50 s). In `lib/setup.py` (image copy) nvcc moves
   from `-arch=sm_35` to sm_86 for gpu_nms. The test net instantiates on the GPU.
3. **Data conversion** (`docker/prepare_iitaff.py`, 15 min). Images are renamed to integers (the reader
   does `int(index)`). VOC XMLs are written with class names, and boxes are clipped to the image so that the
   flipped-roidb assertion holds. For every training object, a uint8 affordance map restricted to its box
   is pickled as `<id>_<k>_segmask.sm`, the format of `utils/convert_instance_png_to_sm.py`. Output:
   8835 images, **14642 objects** (matches the paper).
4. **Training errors, then fixes:**
   - `TypeError: slice indices must be integers` in `_get_bbox_regression_labels`, then
     `'numpy.float64' object cannot be interpreted as an index` in the mask-target loop. This is the code's
     numpy<1.12 assumption. `docker/patch_numpy.sh` casts `fg_rois_per_image`, `start = 4*cls`, and the
     ROI/GT pixel coordinates to int, in the image copy only.
   - With the authors' solver unchanged, the loss diverged deterministically (RNG_SEED 3): at iteration 60,
     rpn_loss_bbox went from 0.1 to 3.0 and loss_cls from 1.05 to 2.9, then
     `overflow encountered in exp` followed by `Floating point exception (core dumped)`. Clipping at a
     global L2 norm of 20 scaled almost every step (normal norms are 60-100). Clipping at 100
     (`clip_gradients: 100` appended to the solver) only cuts the spikes, and training was stable after that.
5. **Reduced schedule.** About 1.6-1.95 s/iteration (iter_size 2, no cuDNN, GPU at 100%, 10.9 GB VRAM). The
   schedule was 7000 iterations with the LR step at 5250 (same 3:1 ratio as the paper's 150k/50k),
   snapshots every 2000. Wall time was 3 h 47 min (01:11-04:58 UTC). The displayed loss went from 16.9 to
   about 2.3-3.5 in the last 1000 iterations.
6. **Evaluation** (`docker/eval_iitaff.py`). This is a Python port of Margolin's `WFb.m` (7x7 Gaussian with
   sigma 5, distance-based weights, beta=1). Sanity check: a perfect mask scores 1.0, an empty one 0.0, and
   a 5-px dilated one 0.59. Inference follows paper Sec. III-D and `demo_img.py`: keep boxes with score
   >= 0.9, or the single best box if none passes; take the argmax affordance; resize to the box; paste, with
   "contain" lowest priority. The per-class mean is taken over test images whose ground truth contains the
   class, then averaged. The first full run aborted with `Check failed: error == cudaSuccess (2 vs. 0) out
   of memory`, because `test.prototxt` sends up to 100 detections with score > 0.05 through the 244x244 mask
   branch, and an undertrained model gives many such boxes. The eval uses a temporary copy with
   `max_per_image: 20`. This leaves the metric unchanged, since only boxes >= 0.9 (or the single best) are
   used. It also runs in 200-image shards, one process each.

## Result

Full IIT-AFF test split, final snapshot `vgg16_faster_rcnn_iter_7000.caffemodel`:

```
[eval] images: 2651   model: shards
aff          ours    paper      n
contain     65.23    79.61   1140
cut          0.02    75.68    348
display     76.66    77.81    551
engine      64.84    77.50    340
grasp       36.41    68.48   1615
hit         75.31    70.75    352
pound        0.03    69.57    420
support     19.95    69.81    353
w-grasp     58.02    70.98    572
Average     44.05    73.35
[eval] F_beta^w average = 44.05 (paper 73.35)
```

Default demo (first 300 test images):

```
[eval] F_beta^w average = 42.47 (paper 73.35)
[demo] RESULT: PASS (F_beta^w 42.47, threshold 35)
```

The demo threshold (35) only checks that a trained model was produced and evaluated (an untrained net
scores 0). It does not claim the paper's number.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/nqanh__affordance-net.git
cd nqanh__affordance-net
docker build -t osrr/nqanh__affordance-net:demo .
# <data>/IIT_Affordances_2017/  from https://sites.google.com/site/iitaffdataset/ (IIT_Affordances_2017.zip; deep/ not needed)
# <data>/imagenet_models/VGG16.v2.caffemodel  from py-faster-rcnn's imagenet_models.tgz
#   (https://dl.dropbox.com/s/gstw7122padlf0l/imagenet_models.tgz)
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo bash docker/run_demo.sh prep
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo bash docker/run_demo.sh train 7000 5250
#   (paper schedule: train 200000 150000; CLIP=0 for the authors' solver unchanged)
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo bash docker/run_demo.sh eval \
  /data/output/faster_rcnn_end2end/voc_2012_train/vgg16_faster_rcnn_iter_7000.caffemodel 0
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo      # 300-image demo, PASS/FAIL
```

## Limitations / notes

- The released `AffordanceNet_200K.caffemodel` is no longer downloadable (Drive needs sign-in; OneDrive
  404s), so the paper's number could not be checked with the authors' weights. The authors' VOC-formatted
  archive (data/cache, imagenet_models, VOCdevkit2012) is gone too. Our conversion follows their documented
  `.sm` format, but small differences from their masks are possible.
- The schedule is reduced to 3.5% of the paper's iterations (7000 vs 200k; about 2.3 epochs vs 65). The full
  schedule would take about 4.5 days on this laptop GPU without cuDNN. The 44.05 vs 73.35 gap is mostly
  undertraining: the coarse affordances (display, hit, contain, engine, w-grasp) are already within 1-15
  points of the paper, while thin parts (cut, pound) are still never predicted.
- Deviations from the authors' setup: `clip_gradients: 100` (without it, training diverges at about
  iteration 50 with seed 3); cuDNN disabled; numpy int casts; test-time `max_per_image` 20 (no effect on
  the metric). The paper's README notes that the released architecture differs slightly from the paper.
- UMD was not run. The ROS/Asus camera demo was not attempted (hardware).
- GPU: RTX 3080 Laptop, 16 GB. The authors' batch settings (1 image, iter_size 2) fit (10.9 GB), so nothing
  was shrunk.
