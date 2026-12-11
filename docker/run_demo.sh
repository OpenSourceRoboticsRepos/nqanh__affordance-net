#!/bin/bash
# OSRR replication driver for AffordanceNet (run inside the image, /data mounted).
#   run_demo.sh prep                 raw IIT-AFF (/data/IIT_Affordances_2017) -> /data/affnet (VOC + .sm)
#   run_demo.sh train ITERS [STEP]   train VGG16 AffordanceNet from /data/imagenet_models/VGG16.v2.caffemodel
#                                    (paper: 200000 iters, LR step at 150000); snapshots every 2000 iters
#                                    in /data/output/faster_rcnn_end2end/voc_2012_train/; CLIP=20 adds
#                                    clip_gradients (0 = authors' solver unchanged)
#   run_demo.sh eval MODEL [N]       F_beta^w on the IIT-AFF test split (first N images; 0 = all 2651)
#   run_demo.sh                      default demo: eval the newest snapshot (or $MODEL) on 300 test images,
#                                    PASS if average F_beta^w >= TH (default 35: well above an untrained net,
#                                    0; the paper's fully trained model reaches 73.35)
set -e
cd /opt/affordance-net
mkdir -p /data/output
ln -sfn /data/affnet data
ln -sfn /data/output output
mkdir -p /data/affnet/imagenet_models
[ -e /data/affnet/imagenet_models/VGG16.v2.caffemodel ] || ln -sfn /data/imagenet_models/VGG16.v2.caffemodel /data/affnet/imagenet_models/VGG16.v2.caffemodel
mode=${1:-demo}
case $mode in
  prep)
    python docker/prepare_iitaff.py /data/IIT_Affordances_2017 /data/affnet ;;
  train)
    ITERS=${2:-20000}; STEP=${3:-$((ITERS * 3 / 4))}
    sed "s/^stepsize: .*/stepsize: ${STEP}/" models/pascal_voc/VGG16/faster_rcnn_end2end/solver.prototxt > /tmp/solver.prototxt
    sed -i 's#^train_net: .*#train_net: "/opt/affordance-net/models/pascal_voc/VGG16/faster_rcnn_end2end/train.prototxt"#' /tmp/solver.prototxt
    # OSRR: with the authors' solver the loss diverges at ~iteration 50 here (rpn_loss_bbox 0.1 -> 3,
    # then NaN and a floating point exception); global L2 gradient clipping stabilises it.
    CLIP=${CLIP:-20}; [ "$CLIP" != 0 ] && echo "clip_gradients: $CLIP" >> /tmp/solver.prototxt
    cat /tmp/solver.prototxt
    export PYTHONUNBUFFERED=1
    python tools/train_net.py --gpu 0 --solver /tmp/solver.prototxt \
      --weights data/imagenet_models/VGG16.v2.caffemodel --imdb voc_2012_train --iters "$ITERS" \
      --cfg experiments/cfgs/faster_rcnn_end2end.yml --set TRAIN.SNAPSHOT_ITERS 2000 ;;
  eval)
    # one process per 200-image shard: a single long Caffe process runs out of GPU memory here
    N=${3:-0}; [ "$N" = 0 ] && N=2651; SH=${SHARD:-200}; rm -f /tmp/shard_*.npy; files=""
    for s in $(seq 0 $SH $((N - 1))); do
      n=$(( N - s < SH ? N - s : SH ))
      python docker/eval_iitaff.py --model "$2" --start $s --limit $n --dump /tmp/shard_$s.npy 2>&1 | grep '^\[eval\] F_beta' | sed "s/^/[shard $s] /"
      files="$files /tmp/shard_$s.npy"
    done
    python docker/eval_iitaff.py --model "$2" --aggregate $files --out /tmp/fbw.txt ;;
  demo)
    MODEL=${MODEL:-$(ls -t /data/output/faster_rcnn_end2end/voc_2012_train/*.caffemodel 2>/dev/null | head -1)}
    if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then echo "[demo] no model: train first (run_demo.sh train N) or set MODEL"; echo "[demo] RESULT: FAIL"; exit 1; fi
    python docker/eval_iitaff.py --model "$MODEL" --limit "${N:-300}" --out /tmp/fbw.txt
    TH=${TH:-35}
    python -c "import sys; v=float(open('/tmp/fbw.txt').read()); print('[demo] RESULT: %s (F_beta^w %.2f, threshold $TH)' % ('PASS' if v >= $TH else 'FAIL', v)); sys.exit(0 if v >= $TH else 1)" ;;
esac
