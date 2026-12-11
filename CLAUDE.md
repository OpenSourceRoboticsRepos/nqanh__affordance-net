# CLAUDE.md

AffordanceNet (Do, Nguyen, Reid, ICRA 2018): an end-to-end CNN (VGG16 Faster R-CNN with RoIAlign plus a
deconvolutional affordance branch producing 244x244 multi-class masks) that detects objects and segments
their affordances. Trained and evaluated on IIT-AFF (10 object classes, 9 affordances).

## Layout

- `caffe-affordance-net/`: bundled Caffe fork (py-faster-rcnn style; ROIAlignment, smooth L1, Python layers).
- `lib/`: Python code (datasets/pascal_voc.py reads IIT-AFF in VOC layout; rpn/proposal_target_layer.py
  builds mask targets from `.sm` pickles in `data/cache/GTsegmask_VOC_2012_train/`; fast_rcnn/test.py
  `im_detect2` returns boxes, scores and masks).
- `models/pascal_voc/VGG16/faster_rcnn_end2end/`: train/test prototxt and solver (200k iters, LR step 150k).
- `tools/`: `train_net.py`, `demo_img.py` (interactive, cv2.imshow), `demo_asus.py` (ROS camera demo).
- `experiments/scripts/faster_rcnn_end2end.sh`: the authors' training entry point.

## Build (native)

Caffe with Python layers (`make -j8 && make pycaffe` in caffe-affordance-net), then `make` in `lib/`.
Python 2.7, numpy < 1.12 era code.

## Docker (OSRR replication)

- `Dockerfile`: nvidia/cuda:11.8.0-devel-ubuntu18.04, Python 2.7; builds the Caffe fork unmodified with
  `docker/Makefile.config` (sm_86, cuDNN off, OpenBLAS); `docker/patch_numpy.sh` casts float indices to
  int in the image copy of `lib/` (numpy 1.13); `docker/pyshim/Image.py` provides `import Image`.
- `docker/prepare_iitaff.py`: raw IIT-AFF -> VOC layout + `.sm` masks (the authors' pre-formatted archive
  and pretrained model links are dead). train = train_and_val.txt (6184), test = test.txt (2651).
- `docker/eval_iitaff.py`: weighted F-measure (Margolin WFb port) per affordance on the test split, using
  the paper's inference protocol (score > 0.9 else best box; contain lowest priority).
- `docker/run_demo.sh {prep | train ITERS [STEP] | eval MODEL [N] | demo}`.

```
docker build -t osrr/nqanh__affordance-net:demo .
# <data> holds IIT_Affordances_2017/ and imagenet_models/VGG16.v2.caffemodel
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo bash docker/run_demo.sh prep
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo bash docker/run_demo.sh train 7000 5250
docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo   # eval newest snapshot, PASS/FAIL
```

Training uses ~11 GB VRAM and runs ~1.5 s/iteration (iter_size 2) on an RTX 3080 Laptop without cuDNN.
