#!/bin/bash
set -e
cd "$(dirname "$0")"
CC=${CC:-cc}
INC=""
LIB=""
if [ -f /usr/local/cuda/include/CL/cl.h ]; then
  INC="-I/usr/local/cuda/include"
  LIB="-L/usr/local/cuda/targets/x86_64-linux/lib"
fi
$CC -O3 -DCL_TARGET_OPENCL_VERSION=120 $INC \
  hitag2_demo.c hitag2hell_common.c hitag2hell_cpu_kernel.c \
  $LIB -lOpenCL -lpthread -o hitag2_demo
export HITAG2_KERNEL=./hitag2hell.cl
echo "=== GPU self-test: known key -> 2 hops -> GPU recover -> verify ==="
./hitag2_demo gpu 100
