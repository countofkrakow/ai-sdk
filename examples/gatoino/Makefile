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

# Hardware-independent code, shared by the device build and the simulator.
COMMON_SRCS = \
	src/app/control_loop.cpp \
	src/app/hw_check.cpp \
	src/app/play_clock.cpp \
	src/config.cpp \
	src/settings.cpp \
	src/vision/inference_worker.cpp \
	src/vision/tracking_utils.cpp \
	src/behavior/supervisor.cpp \
	src/behavior/play_algorithms.cpp \
	src/behavior/servo_tracking.cpp \
	src/behavior/bait.cpp \
	src/behavior/finale.cpp \
	src/behavior/keep_out.cpp \
	src/behavior/random_scan.cpp \
	src/behavior/speed_profile.cpp \
	src/stats/game_stats.cpp \
	src/stats/game_history.cpp \
	src/ui/debug_view.cpp \
	src/ui/ui.cpp

# Record a clip and replaying clips: need imgcodecs and a file system, so
# the device and the desktop simulator have them and the browser build doesn't.
CLIP_SRCS = \
	src/app/clip.cpp \
	src/app/clip_recorder.cpp

# Device only: camera, NPU, v4 hat.
DEVICE_SRCS = \
	src/main.cpp \
	src/hw/camera.cpp \
	src/hw/servo_control.cpp \
	src/hw/pca9685.cpp \
	src/hw/encoder.cpp \
	src/hw/hat_screen.cpp \
	src/hw/hat_screen_proto.cpp \
	src/hw/rig.cpp \
	src/vision/npu_detector.cpp \
	src/vision/yolov5_pre_process.cpp \
	src/vision/yolov5_post_process.cpp

APP_SRCS = $(COMMON_SRCS) $(CLIP_SRCS) $(DEVICE_SRCS)

# Desktop simulator: needs only a host compiler and OpenCV 4 (pkg-config opencv4).
SIM_SRCS = $(COMMON_SRCS) $(CLIP_SRCS) src/sim/sim_world.cpp src/sim/replay.cpp src/sim/sim_main.cpp
HOST_CXX ?= g++
SIM_TARGET = gatoino-sim

# Browser build of the simulator (WebAssembly), for playing it on a web page.
# Needs Emscripten (em++) and OpenCV core + imgproc built for wasm; see the
# "Browser build" section of docs/DEVELOPING.md. Output goes to web-build/.
EMXX ?= em++
OPENCV_WASM ?= $(HOME)/opencv-wasm
WEB_DIR = web-build
WEB_SRCS = $(filter-out src/vision/inference_worker.cpp,$(COMMON_SRCS)) \
	src/sim/sim_world.cpp \
	src/web/inference_worker_web.cpp \
	src/web/web_main.cpp
WEB_CXXFLAGS = -std=gnu++17 -O2 -Wall -Wextra -Wno-unused-parameter -Isrc -I$(OPENCV_WASM)/include/opencv4
WEB_LDFLAGS = -L$(OPENCV_WASM)/lib -L$(OPENCV_WASM)/lib/opencv4/3rdparty \
	-lopencv_imgproc -lopencv_core -lzlib -lidbfs.js \
	-sASYNCIFY -sASYNCIFY_STACK_SIZE=65536 -sALLOW_MEMORY_GROWTH -sENVIRONMENT=web

SDK_SRCS = ../libawnn_viplite/awnn_lib.c ../libawnn_viplite/awnn_quantize.c ../libawutils/image_utils.c

SRCS += $(APP_SRCS) $(SDK_SRCS)

# Prefer the system OpenCL SONAME to avoid accidentally picking an incompatible
# vendor libOpenCL from other -L search paths (can cause OPENCL_1.x unresolved
# symbols from transitive libs such as libavutil via OpenCV videoio).
OPENCL_LIB ?= $(INSTALL_PREFIX)/usr/lib/aarch64-linux-gnu/libOpenCL.so.1

# -O0 like the SDK's other examples, for stepping through in gdb; the
# package (make deb) builds with -O2.
DEVICE_OPT ?= -O0
CFLAGS += -g $(DEVICE_OPT) -DDEBUG -D_DEBUG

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
# The Debian package (make deb) sets NPU_RPATH=/usr/lib/gatoino, where it
# installs them.
NPU_RPATH ?= $(abspath $(VIP_LIB_DIR))
LIBS_VIP += -Wl,--disable-new-dtags -Wl,-rpath,$(NPU_RPATH)


$(TARGET): $(SRCS)
	$(CXX) $(CFLAGS) -g -o $@ $^ $(INCLUDE) $(LIBS) $(LIBS_VIP) -Wl,--no-as-needed $(OPENCL_LIB) -Wl,--as-needed -lm -pthread

all:$(TARGET) install

install: $(TARGET)
	-@mkdir -p $(INSTALL_PREFIX_NORM)/usr/bin
	@install -m 0755 $(TARGET) $(INSTALL_PREFIX_NORM)/usr/bin/$(TARGET)
	-@mkdir -p $(INSTALL_PREFIX_NORM)/etc/npu/gatoino/model
	@cp -f $(MODEL_DIR)/$(NPU_VERSION)/* $(INSTALL_PREFIX_NORM)/etc/npu/gatoino/model

# Start the toy at boot (systemd), after `make install`, with the v5 hat's
# reset button (needs python3-libgpiod). Options go in /etc/default/gatoino.
install-service:
	install -D -m 0644 system/gatoino.service /etc/systemd/system/gatoino.service
	[ -e /etc/default/gatoino ] || install -D -m 0644 system/gatoino.default /etc/default/gatoino
	install -D -m 0755 system/gatoino-reset-button.py /usr/local/bin/gatoino-reset-button.py
	install -D -m 0644 system/gatoino-reset-button.service /etc/systemd/system/gatoino-reset-button.service
	systemctl daemon-reload
	systemctl enable gatoino.service gatoino-reset-button.service
	@python3 -c 'import gpiod' 2>/dev/null || echo "The reset button needs: sudo apt install python3-libgpiod"
	@echo "Gatoino starts at the next boot, or now with: sudo systemctl start gatoino gatoino-reset-button"

# A Debian package of the device build (app, NPU libraries, model, services),
# for installing on boards without building there. Run on the board or an
# arm64 Debian of the same release; CI builds it for each release.
# GATOINO_VERSION sets its version, DEB_OUT where it goes.
DEB_OUT ?= .
deb:
	$(MAKE) -B $(TARGET) NPU_RPATH=/usr/lib/gatoino DEVICE_OPT=-O2
	packaging/build-deb.sh $(DEB_OUT)

sim: $(SIM_TARGET)

$(SIM_TARGET): $(SIM_SRCS)
	$(HOST_CXX) -std=gnu++17 -O2 -g -Wall -Wextra -Wno-unused-parameter -Isrc -o $@ $^ $(shell pkg-config --cflags --libs opencv4) -pthread

# Scripted 40 s run of the simulator with no window; prints a summary line.
web: $(WEB_DIR)/gatoino.js

$(WEB_DIR)/gatoino.js: $(WEB_SRCS) src/web/index.html src/web/catalogue.json src/web/toy-frame.png
	mkdir -p $(WEB_DIR)
	$(EMXX) $(WEB_CXXFLAGS) -o $@ $(WEB_SRCS) $(WEB_LDFLAGS)
	cp -r src/web/index.html src/web/catalogue.json src/web/toy-frame.png src/web/listing $(WEB_DIR)/

sim-check: $(SIM_TARGET)
	./$(SIM_TARGET) --headless --seconds 40 --seed 1

# Every Hardware check test on a rig with the pan servo reversed, the servo
# channels swapped and the touch panel mirrored left-right and a little off.
sim-hwcheck: $(SIM_TARGET)
	./$(SIM_TARGET) --headless --hw-check --seed 1 --miswire pan,swap --touch-turned 1 --touch-skew

# The same with the camera mounted upside down and Camera picture set to
# match: the results should not change.
sim-camflip: $(SIM_TARGET)
	./$(SIM_TARGET) --headless --hw-check --seed 1 --miswire pan,swap --touch-turned 1 --touch-skew \
		--camera-turned 1 --camera-flip 1

# Hardware check with no camera at all (the bench, before it is plugged in):
# the screen, touch, knob and servo tests still work, and the laser never
# lights.
sim-nocamera: $(SIM_TARGET)
	./$(SIM_TARGET) --headless --hw-check --seed 1 --touch-turned 1 --no-camera

# The hat screen's protocol code against a pretend display (no hardware).
hat-screen-test: tests/hat_screen_test.cpp src/hw/hat_screen_proto.cpp src/hw/hat_screen_proto.h
	$(HOST_CXX) -std=gnu++17 -O1 -Wall -Wextra -Wno-unused-parameter -Isrc -o hat-screen-test \
		tests/hat_screen_test.cpp src/hw/hat_screen_proto.cpp $(shell pkg-config --cflags --libs opencv4)
	./hat-screen-test

clean:
	rm -rf $(TARGET) $(SIM_TARGET) hat-screen-test $(WEB_DIR) gatoino_*.deb *.o *~

.PHONY: all install install-service deb clean sim sim-check sim-hwcheck sim-camflip sim-nocamera hat-screen-test web
