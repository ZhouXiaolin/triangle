CC = gcc
CXX = g++

MINIFB = minifb

MFB_CFLAGS = -O3 -DUSE_METAL_API -I$(MINIFB)/include -I$(MINIFB)/src

MFB_C = $(addprefix $(MINIFB)/src/, \
	MiniFB_common.c \
	MiniFB_internal.c \
	MiniFB_cpu_x86.c \
	MiniFB_stretch.c \
	MiniFB_stretch_sse2.c \
	MiniFB_timer.c \
	MiniFB_utf8.c)

MFB_M = $(addprefix $(MINIFB)/src/macos/, \
	MacMiniFB.m \
	OSXWindow.m \
	OSXView.m \
	OSXViewDelegate.m)

MFB_CPP = $(MINIFB)/src/MiniFB_cpp.cpp

MFB_C_OBJ = $(notdir $(MFB_C:.c=.o))
MFB_M_OBJ = $(notdir $(MFB_M:.m=.o))
MFB_CPP_OBJ = $(notdir $(MFB_CPP:.cpp=.o))
MFB_OBJ = $(MFB_C_OBJ) $(MFB_M_OBJ) $(MFB_CPP_OBJ)

LDLIBS = -framework Cocoa -framework Carbon -framework QuartzCore -framework Metal -framework MetalKit

triangle: main.o draw.o $(MFB_OBJ)
	$(CXX) -O3 -flto -pthread -o "$@" $^ $(LDLIBS)

main.o: main.c
	$(CC) -O3 -flto -std=c11 -Wall -Wextra -Werror -I$(MINIFB)/include -c -o "$@" "$<"

draw.o: draw.cpp texture.hpp gl.hpp shader.hpp lane.hpp job_system.hpp work_stealing_dequeue.hpp obj.hpp stb_image.h
	$(CXX) -O3 -flto -std=c++23 -pthread -Wall -Wextra -Werror -Iglm -c -o "$@" "$<"

demo: demo.o $(MFB_OBJ)
	$(CXX) -O3 -flto -pthread -o "$@" $^ $(LDLIBS)

demo.o: demo.cpp gl.hpp shader.hpp lane.hpp job_system.hpp work_stealing_dequeue.hpp
	$(CXX) -O3 -flto -std=c++23 -pthread -Wall -Wextra -Werror -Iglm -I$(MINIFB)/include -c -o "$@" "$<"

$(MFB_C_OBJ): %.o: $(MINIFB)/src/%.c
	$(CC) $(MFB_CFLAGS) -c -o "$@" "$<"

$(MFB_M_OBJ): %.o: $(MINIFB)/src/macos/%.m
	$(CC) $(MFB_CFLAGS) -c -o "$@" "$<"

$(MFB_CPP_OBJ): %.o: $(MINIFB)/src/%.cpp
	$(CXX) $(MFB_CFLAGS) -c -o "$@" "$<"

clean:
	rm -f *.o triangle
