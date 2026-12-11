#!/bin/bash
# OSRR replication: py-faster-rcnn code was written for numpy < 1.12, which accepted float
# slice indices / sizes. Ubuntu 18.04 ships numpy 1.13, so cast those values to int.
# Applied to the copy inside the image only (upstream files untouched).
set -e
cd /opt/affordance-net/lib
for f in rpn/proposal_target_layer.py roi_data_layer/minibatch.py; do
  sed -i 's/fg_rois_per_image = np.round(cfg.TRAIN.FG_FRACTION \* rois_per_image)/fg_rois_per_image = int(np.round(cfg.TRAIN.FG_FRACTION * rois_per_image))/' $f
  sed -i 's/start = 4 \* cls$/start = int(4 * cls)/' $f
  grep -q "int(np.round(cfg.TRAIN.FG_FRACTION" $f
  grep -q "start = int(4 \* cls)" $f
done
# mask targets: ROI / GT-box pixel coordinates are numpy floats used as array shapes and slices
f=rpn/proposal_target_layer.py
sed -i 's/^\( *\)y2t = np.min((im_height - 1, np.max((0, y2t))))$/&\n\1x1, y1, x2, y2, x1t, y1t, x2t, y2t, w, h = [int(v) for v in (x1, y1, x2, y2, x1t, y1t, x2t, y2t, w, h)]/' $f
grep -q "for v in (x1, y1, x2, y2, x1t" $f
