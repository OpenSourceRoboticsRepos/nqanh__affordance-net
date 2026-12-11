#!/usr/bin/env python
# OSRR replication: convert the raw IIT-AFF dataset into the Pascal-VOC + .sm layout that
# AffordanceNet's training code expects (the authors' pre-formatted archive is no longer online).
#   <out>/VOCdevkit2012/VOC2012/{JPEGImages,Annotations,ImageSets/Main/{train,val}.txt}
#   <out>/cache/GTsegmask_VOC_2012_train/<id>_<k>_segmask.sm   (k = object index from 1)
# Images are renamed to integers (lib/datasets/pascal_voc.py requires numeric names).
# Each .sm is a pickled uint8 HxW affordance map (0 = background, 1..9 = affordances, as in
# utils/convert_instance_png_to_sm.py) restricted to the object's box.
# train = train_and_val.txt (70%), val = test.txt (30%): the paper's standard split.
import os, sys, cPickle
import numpy as np
import cv2

CLS = ['bowl', 'tvm', 'pan', 'hammer', 'knife', 'cup', 'drill', 'racket', 'spatula', 'bottle']
src, out = sys.argv[1], sys.argv[2]
voc = os.path.join(out, 'VOCdevkit2012', 'VOC2012')
for d in ['JPEGImages', 'Annotations', 'ImageSets/Main']:
    if not os.path.isdir(os.path.join(voc, d)):
        os.makedirs(os.path.join(voc, d))
smdir = os.path.join(out, 'cache', 'GTsegmask_VOC_2012_train')
if not os.path.isdir(smdir):
    os.makedirs(smdir)

def names(f):
    return [os.path.splitext(l.strip())[0] for l in open(os.path.join(src, f)) if l.strip()]

splits = {'train': names('train_and_val.txt'), 'val': names('test.txt')}
mapping = open(os.path.join(out, 'id_map.txt'), 'w')
nid = 0
nobj = 0
for split in ['train', 'val']:
    ids = []
    for n in splits[split]:
        nid += 1
        i = str(nid)
        im = cv2.imread(os.path.join(src, 'rgb', n + '.jpg'))
        H, W = im.shape[:2]
        dst = os.path.join(voc, 'JPEGImages', i + '.jpg')
        if not os.path.exists(dst):
            os.link(os.path.join(src, 'rgb', n + '.jpg'), dst)
        objs = np.loadtxt(os.path.join(src, 'object_labels', n + '.txt'), ndmin=2).astype(int)
        xml = ['<annotation><filename>%s.jpg</filename><size><width>%d</width><height>%d</height><depth>3</depth></size>' % (i, W, H)]
        aff = None
        if split == 'train':
            aff = np.loadtxt(os.path.join(src, 'affordances_labels', n + '.txt')).astype(np.uint8)
            assert aff.shape == (H, W), (n, aff.shape, H, W)
        for k, (c, x1, y1, x2, y2) in enumerate(objs):
            x1 = min(max(x1, 0), W - 1); x2 = min(max(x2, 0), W - 1)
            y1 = min(max(y1, 0), H - 1); y2 = min(max(y2, 0), H - 1)
            xml.append('<object><name>%s</name><difficult>0</difficult><bndbox><xmin>%d</xmin><ymin>%d</ymin><xmax>%d</xmax><ymax>%d</ymax></bndbox></object>' % (CLS[c], x1, y1, x2, y2))
            if aff is not None:
                m = np.zeros_like(aff)
                m[y1:y2 + 1, x1:x2 + 1] = aff[y1:y2 + 1, x1:x2 + 1]
                with open(os.path.join(smdir, '%s_%d_segmask.sm' % (i, k + 1)), 'wb') as f:
                    cPickle.dump(m, f, cPickle.HIGHEST_PROTOCOL)
            nobj += 1
        xml.append('</annotation>')
        open(os.path.join(voc, 'Annotations', i + '.xml'), 'w').write(''.join(xml))
        mapping.write('%s %s %s\n' % (i, n, split))
        ids.append(i)
        if nid % 500 == 0:
            print('[prep] %d images' % nid); sys.stdout.flush()
    open(os.path.join(voc, 'ImageSets', 'Main', split + '.txt'), 'w').write('\n'.join(ids) + '\n')
print('[prep] done: %d images, %d objects (train %d, val/test %d)' % (nid, nobj, len(splits['train']), len(splits['val'])))
