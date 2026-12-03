"""Which device a worker computes or draws on.

A device index counts only the devices a driver lists, and the CUDA, nvidia-smi and EGL lists need not agree (EGL
also lists software devices).  Workers are therefore given a card by its UUID: `CUDA_VISIBLE_DEVICES=<UUID>` for a
policy, and for an env worker the position of that UUID in the EGL device list (`MUJOCO_EGL_DEVICE_ID`).
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys

EGL_DEVICE_UUID_EXT = 0x335C
EGL_EXTENSIONS = 0x3055
MUJOCO_EGL_DEVICES = 10   # MuJoCo reads this many entries of the EGL device list
VENDOR_DIRS = ("/etc/glvnd/egl_vendor.d", "/usr/share/glvnd/egl_vendor.d")


def gpu_uuid(gpu):
    """UUID of the GPU that nvidia-smi lists at index `gpu`."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], stdout=subprocess.PIPE,
                         universal_newlines=True, check=True).stdout
    uuids = dict(tuple(x.strip() for x in line.split(",")) for line in out.strip().splitlines())
    return uuids[str(int(gpu))]


def _egl_devices():
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                             ctypes.POINTER(ctypes.c_int))(egl.eglGetProcAddress(b"eglQueryDevicesEXT"))
    n = ctypes.c_int()
    query(0, None, ctypes.byref(n))
    devs = (ctypes.c_void_p * n.value)()
    query(n.value, devs, ctypes.byref(n))
    return egl, [devs[i] for i in range(n.value)]


def egl_index(gpu):
    """Position of nvidia-smi GPU `gpu` in the EGL device list.  Only queries the devices: no context is created."""
    want = gpu_uuid(gpu)
    egl, devs = _egl_devices()
    binary = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                              ctypes.POINTER(ctypes.c_int))(egl.eglGetProcAddress(b"eglQueryDeviceBinaryEXT"))
    for i, dev in enumerate(devs):
        buf, size = (ctypes.c_ubyte * 16)(), ctypes.c_int()
        if binary(dev, EGL_DEVICE_UUID_EXT, 16, buf, ctypes.byref(size)):
            h = bytes(buf).hex()
            if "GPU-%s-%s-%s-%s-%s" % (h[:8], h[8:12], h[12:16], h[16:20], h[20:]) == want:
                return i
    raise RuntimeError("GPU %s (%s) is not among the %d EGL devices" % (gpu, want, len(devs)))


def software_egl_index():
    """Position of Mesa's software rasterizer (llvmpipe) in the EGL device list of this process."""
    egl, devs = _egl_devices()
    string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        egl.eglGetProcAddress(b"eglQueryDeviceStringEXT"))
    for i, dev in enumerate(devs):
        if b"EGL_MESA_device_software" in (string(dev, EGL_EXTENSIONS) or b""):
            return i
    raise RuntimeError("no Mesa software device among the %d EGL devices (install libegl-mesa0)" % len(devs))


def mesa_vendor_file():
    """The file that registers Mesa's EGL library with the vendor-neutral libEGL, or None."""
    dirs = [d for d in os.environ.get("__EGL_VENDOR_LIBRARY_DIRS", "").split(":") if d] or VENDOR_DIRS
    for folder in dirs:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            try:
                with open(path) as f:
                    library = json.load(f)["ICD"]["library_path"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if "mesa" in os.path.basename(library).lower():
                return path
    return None


def software_egl():
    """(environment variables, EGL device index) of a process that draws with Mesa's software rasterizer.

    With several GPUs, the software device comes after the devices of every card in the EGL list, beyond the entries
    that MuJoCo reads.  The process therefore loads Mesa's EGL library only (__EGL_VENDOR_LIBRARY_FILENAMES), which
    lists far fewer devices.  The index is looked up in a child process, because the choice of libraries is made
    once per process."""
    vendor = mesa_vendor_file()
    extra = {"__EGL_VENDOR_LIBRARY_FILENAMES": vendor} if vendor and not os.environ.get(
        "__EGL_VENDOR_LIBRARY_FILENAMES") else {}
    out = subprocess.run([sys.executable, os.path.abspath(__file__)], env=dict(os.environ, **extra),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if out.returncode != 0:
        raise RuntimeError((out.stderr.strip().splitlines() or ["no EGL device list"])[-1])
    index = int(out.stdout.strip().splitlines()[-1])
    if index >= MUJOCO_EGL_DEVICES:
        raise RuntimeError("the software rasterizer is EGL device %d, and MuJoCo reads only the first %d: set "
                           "__EGL_VENDOR_LIBRARY_FILENAMES to the vendor file of Mesa's EGL library" % (
                               index, MUJOCO_EGL_DEVICES))
    return extra, index


if __name__ == "__main__":   # child process of software_egl()
    try:
        print(software_egl_index())
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
