
import platform

if 'macOS' in platform.platform():
    RCT_EXECUTABLE = "/Users/jcampbell/Projects/Apps/openrct2-pathrl/build/OpenRCT2.app/Contents/MacOS/OpenRCT2"
    BASE_DIR = "/Users/jcampbell/Projects/Research/park_gen/pathrl/"
else:
    RCT_EXECUTABLE = "/home/jcampbell/Desktop/openrct2-pathrl-ub/build/openrct2"
    BASE_DIR = "/home/jcampbell/Desktop/pathrl/"

PARK_PATH = BASE_DIR
PARK_DIR = f"{BASE_DIR}/small_parks"