# AffordanceNet (ICRA 2018) - OSRR replication image.
# Builds the bundled Caffe fork (caffe-affordance-net, py-faster-rcnn based, Python 2) for an
# Ampere GPU: CUDA 11.8, sm_86, cuDNN disabled. Python 2.7 from Ubuntu 18.04.
#
# Build:  docker build -t osrr/nqanh__affordance-net:demo .
# Demo:   docker run --rm --gpus all -v <data>:/data osrr/nqanh__affordance-net:demo
#   <data> must contain IIT_Affordances_2017/ (raw IIT-AFF, from https://sites.google.com/site/iitaffdataset/)
#   and VGG16 ImageNet weights; see docker/README in CLAUDE.md. The demo trains (short schedule) or
#   evaluates a model and prints "[demo] RESULT: PASS|FAIL".
FROM nvidia/cuda:11.8.0-devel-ubuntu18.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential git wget ca-certificates \
      libprotobuf-dev protobuf-compiler libgoogle-glog-dev libgflags-dev \
      libhdf5-serial-dev libleveldb-dev libsnappy-dev liblmdb-dev libopencv-dev \
      libopenblas-dev libboost-all-dev \
      python-dev python-pip python-numpy python-scipy python-opencv python-yaml \
      python-matplotlib python-skimage python-protobuf python-pil cython python-setuptools \
      python-h5py python-six python-tk \
    && rm -rf /var/lib/apt/lists/*
RUN pip install easydict==1.9
COPY . /opt/affordance-net
WORKDIR /opt/affordance-net
RUN cp docker/Makefile.config caffe-affordance-net/Makefile.config \
 && cd caffe-affordance-net && make -j"$(nproc)" all pycaffe 2>&1 | tail -20 \
 && test -f python/caffe/_caffe.so
# Cython / GPU NMS modules: retarget nvcc from sm_35 to sm_86 (copy patched inside the image only)
RUN bash docker/patch_numpy.sh && cd lib && sed -i "s/-arch=sm_35/-arch=sm_86/" setup.py && make
ENV PYTHONPATH=/opt/affordance-net/caffe-affordance-net/python:/opt/affordance-net/lib:/opt/affordance-net/docker/pyshim
CMD ["bash", "docker/run_demo.sh"]
