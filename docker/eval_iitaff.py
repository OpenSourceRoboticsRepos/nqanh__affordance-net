#!/usr/bin/env python
# OSRR replication: evaluate an AffordanceNet caffemodel on the IIT-AFF test split with the
# weighted F-measure (F_beta^w, Margolin et al. CVPR 2014), as in Table I of the paper.
# Inference follows tools/demo_img.py and Sec. III-D of the paper: boxes with score > 0.9
# (else the single best box), argmax over affordance classes in the 244x244 mask, resize to
# the box, paste into the image; "contain" has the lowest priority on overlaps.
# Per affordance class: mean F_beta^w over test images whose ground truth contains the class.

import argparse, os, sys, time
import numpy as np
import cv2
from scipy import ndimage
import caffe
from fast_rcnn.config import cfg
from fast_rcnn.test import im_detect2

AFF = ['contain', 'cut', 'display', 'engine', 'grasp', 'hit', 'pound', 'support', 'w-grasp']
PAPER = [79.61, 75.68, 77.81, 77.50, 68.48, 70.75, 69.57, 69.81, 70.98]
CONTAIN = 1


def wfb(fg, gt, beta2=1.0):
    """Weighted F-beta measure; port of Margolin's WFb.m. fg in [0,1] float, gt bool."""
    fg = fg.astype(np.float64)
    gt = gt.astype(bool)
    if not gt.any():
        return None
    E = np.abs(fg - gt.astype(np.float64))
    dst, idx = ndimage.distance_transform_edt(~gt, return_indices=True)
    Et = E.copy()
    ng = ~gt
    Et[ng] = Et[idx[0][ng], idx[1][ng]]
    ax = np.arange(7) - 3
    g = np.exp(-(ax ** 2) / (2.0 * 5 ** 2))
    K = np.outer(g, g); K /= K.sum()
    EA = ndimage.correlate(Et, K, mode='constant', cval=0.0)
    MIN_E_EA = E.copy()
    sel = gt & (EA < E)
    MIN_E_EA[sel] = EA[sel]
    B = np.ones(gt.shape)
    B[ng] = 2.0 - np.exp(np.log(0.5) / 5.0 * dst[ng])
    Ew = MIN_E_EA * B
    eps = np.finfo(float).eps
    TPw = gt.sum() - Ew[gt].sum()
    FPw = Ew[ng].sum()
    R = 1.0 - Ew[gt].mean()
    P = TPw / (eps + TPw + FPw)
    return (1 + beta2) * R * P / (eps + R + beta2 * P)


def predict_label_map(net, im, thresh=0.9):
    H, W = im.shape[:2]
    out = np.zeros((H, W), np.uint8)
    rois_final, rois_class_score, rois_class_ind, masks, scores, boxes = im_detect2(net, im)
    if rois_final.shape[0] == 0:
        return out, 0
    inds = np.where(rois_class_score[:, -1] >= thresh)[0]
    if len(inds) == 0:
        if np.max(rois_class_score) < 0.001:
            return out, 0
        inds = [int(np.argmax(rois_class_score))]
    for i in inds:
        x1, y1, x2, y2 = [int(round(v)) for v in rois_final[i, 1:5]]
        x1 = min(W - 1, max(0, x1)); x2 = min(W - 1, max(0, x2))
        y1 = min(H - 1, max(0, y1)); y2 = min(H - 1, max(0, y2))
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        m = np.argmax(masks[i], axis=0)
        ids = np.unique(m); ids.sort()
        r = np.zeros_like(m)
        for c, v in enumerate(ids):
            r[m == v] = c
        rz = cv2.resize(r.astype('float'), (w, h), interpolation=cv2.INTER_LINEAR)
        # vectorised convert_mask_to_original_ids_manual (good_range = 0.005)
        lab = np.zeros(rz.shape, np.uint8)
        for c in range(1, len(ids)):
            lab[np.abs(rz - c) < 0.005] = ids[c]
        # demo loops leave the last row/column at 0
        lab[-1, :] = 0; lab[:, -1] = 0
        region = out[y1:y2, x1:x2]
        put = (lab > 0) & ((region == 0) | (region == CONTAIN))
        region[put] = lab[put]
    return out, len(inds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--prototxt', default='/opt/affordance-net/models/pascal_voc/VGG16/faster_rcnn_end2end/test.prototxt')
    ap.add_argument('--iit', default='/data/IIT_Affordances_2017')
    ap.add_argument('--split', default='test.txt')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--max-per-image', type=int, default=20,
                    help='cap on detections sent to the 244x244 mask branch (test.prototxt: 100). Only boxes with\n'
                         'score > 0.9 (or the single best) are used, so 20 does not change the metric but avoids OOM')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--dump', default='', help='save per-image scores (.npy) of this shard')
    ap.add_argument('--aggregate', nargs='*', default=None, help='combine --dump files and print the table')
    a = ap.parse_args()
    if a.aggregate is not None:
        rows = np.concatenate([np.load(f) for f in a.aggregate])
        report([[v for v in rows[:, c] if not np.isnan(v)] for c in range(9)], len(rows), 'shards', a.out)
        return
    cfg.TEST.HAS_RPN = True
    if a.cpu:
        caffe.set_mode_cpu(); cfg.USE_GPU_NMS = False
    else:
        caffe.set_mode_gpu(); caffe.set_device(0); cfg.GPU_ID = 0
    proto = a.prototxt
    if a.max_per_image != 100:
        txt = open(a.prototxt).read().replace("'max_per_image': 100", "'max_per_image': %d" % a.max_per_image)
        proto = '/tmp/test_max%d.prototxt' % a.max_per_image
        open(proto, 'w').write(txt)
    net = caffe.Net(proto, a.model, caffe.TEST)
    names = [l.strip().split()[0] for l in open(os.path.join(a.iit, a.split)) if l.strip()]
    names = [os.path.splitext(os.path.basename(n))[0] for n in names]
    names = names[a.start:]
    if a.limit:
        names = names[:a.limit]
    rows = np.full((len(names), 9), np.nan)
    scores = [[] for _ in AFF]
    t0 = time.time()
    for k, n in enumerate(names):
        im = cv2.imread(os.path.join(a.iit, 'rgb', n + '.jpg'))
        gt = np.loadtxt(os.path.join(a.iit, 'affordances_labels', n + '.txt')).astype(np.int32)
        pred, nobj = predict_label_map(net, im)
        for c in range(1, 10):
            s = wfb((pred == c).astype(np.float64), gt == c)
            if s is not None:
                scores[c - 1].append(s)
                rows[k, c - 1] = s
        if (k + 1) % 200 == 0:
            print('[eval] %d/%d images, %.2f s/img' % (k + 1, len(names), (time.time() - t0) / (k + 1)))
            sys.stdout.flush()
    if a.dump:
        np.save(a.dump, rows)
    report(scores, len(names), a.model, a.out)


def report(scores, nimg, model, out):
    print('[eval] images: %d   model: %s' % (nimg, model))
    print('%-8s %8s %8s %6s' % ('aff', 'ours', 'paper', 'n'))
    means = []
    for c, nm in enumerate(AFF):
        m = 100.0 * np.mean(scores[c]) if scores[c] else float('nan')
        means.append(m)
        print('%-8s %8.2f %8.2f %6d' % (nm, m, PAPER[c], len(scores[c])))
    avg = np.nanmean(means)
    print('%-8s %8.2f %8.2f' % ('Average', avg, np.mean(PAPER)))
    print('[eval] F_beta^w average = %.2f (paper 73.35)' % avg)
    if out:
        with open(out, 'w') as f:
            f.write('%.4f\n' % avg)


if __name__ == '__main__':
    main()
