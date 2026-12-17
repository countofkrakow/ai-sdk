TARGET = gatoino

ifdef AI_SDK_PLATFORM
include ../../machinfo/$(AI_SDK_PLATFORM)/config.mk
endif

# Normalize trailing slash so INSTALL_PREFIX=./ does not expand to .//...
INSTALL_PREFIX_NORM := $(if $(filter /,$(INSTALL_PREFIX)),/,$(patsubst %/,%,$(INSTALL_PREFIX)))

# The YOLOv5 model ships with the stock SDK example; reuse it rather than duplicating binaries.
MODEL_DIR = ../yolov5/model

INCLUDE += -Isrc -I$(INSTALL_PREFIX)/usr/include -I$(STAGING_DIR)/usr/include/opencv4 -I../libawnn_viplite -I../libawutils -I../../
LIBS    += -L $(INSTALL_PREFIX)/usr/lib -L $(INSTALL_PREFIX)/usr/lib/aarch64-linux-gnu -Wl,-rpath-link,$(INSTALL_PREFIX)/usr/lib -Wl,-rpath-link,$(INSTALL_PREFIX)/usr/lib/aarch64-linux-gnu -lopencv_core -lopencv_imgcodecs -lopencv_imgproc -lopencv_videoio -lopencv_highgui -ljpeg -lperiphery

APP_SRCS = \
	src/main.cpp \
	src/config.cpp \
	src/hw/servo_control.cpp \
	src/hw/pca9685.cpp \
	src/hw/encoder.cpp \
	src/hw/rig.cpp \
	src/vision/inference_worker.cpp \
	src/vision/tracking_utils.cpp \
	src/vision/yolov5_pre_process.cpp \
	src/vision/yolov5_post_process.cpp \
	src/behavior/supervisor.cpp \
	src/behavior/play_algorithms.cpp \
	src/behavior/wave_detector.cpp \
	src/behavior/bait.cpp \
	src/behavior/random_scan.cpp \
	src/ui/debug_view.cpp

SDK_SRCS = ../libawnn_viplite/awnn_lib.c ../libawnn_viplite/awnn_quantize.c ../libawutils/image_utils.c

SRCS += $(APP_SRCS) $(SDK_SRCS)

# Prefer the system OpenCL SONAME to avoid accidentally picking an incompatible
# vendor libOpenCL from other -L search paths (can cause OPENCL_1.x unresolved
# symbols from transitive libs such as libavutil via OpenCV videoio).
OPENCL_LIB ?= $(INSTALL_PREFIX)/usr/lib/aarch64-linux-gnu/libOpenCL.so.1

CFLAGS += -g -O0 -DDEBUG -D_DEBUG

ifeq ("$(NPU_SW_VERSION)", "v2.0")
  VIP_LIB_DIR = ../../viplite-tina/lib/aarch64-none-linux-gnu/v2.0
  LIBS_VIP += -L$(VIP_LIB_DIR) -lNBGlinker -lVIPhal
  MYCFLAGS += -DNPU_SW_VERSION=2
else
  VIP_LIB_DIR = ../../viplite-tina/lib/aarch64-none-linux-gnu/v1.13
  LIBS_VIP += -L$(VIP_LIB_DIR) -lVIPlite -lVIPuser
  MYCFLAGS += -DNPU_SW_VERSION=1
endif
INCLUDE += -I$(VIP_LIB_DIR)/inc
# The NPU runtime libs live in the SDK tree, not on the system library path.
# Embed their absolute location so the binary runs without LD_LIBRARY_PATH.
# --disable-new-dtags emits DT_RPATH rather than DT_RUNPATH: RUNPATH only
# covers the executable's direct deps, and libNBGlinker.so itself needs
# libVIPhal.so, which must be found through the executable's path too.
LIBS_VIP += -Wl,--disable-new-dtags -Wl,-rpath,$(abspath $(VIP_LIB_DIR))


$(TARGET): $(SRCS)
	$(CXX) $(CFLAGS) -g -o $@ $^ $(INCLUDE) $(LIBS) $(LIBS_VIP) -Wl,--no-as-needed $(OPENCL_LIB) -Wl,--as-needed -lm -pthread

all:$(TARGET) install

install: $(TARGET)
	-@mkdir -p $(INSTALL_PREFIX_NORM)/usr/bin
	@install -m 0755 $(TARGET) $(INSTALL_PREFIX_NORM)/usr/bin/$(TARGET)
	-@mkdir -p $(INSTALL_PREFIX_NORM)/etc/npu/gatoino/model
	@cp -f $(MODEL_DIR)/$(NPU_VERSION)/* $(INSTALL_PREFIX_NORM)/etc/npu/gatoino/model

clean:
	rm -rf $(TARGET) *.o *~

.PHONY: all install clean
