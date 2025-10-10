# VERSAL TEST.

This example is to test Versal edge te0950 board with Vitis version 2024.1.

The file gemm_example.zip contains the sources for GEMM using the AIE Versal engines.

The file  platform_edge_hwmu.zip contains the hardware/software platform for the Versal board. This file is under releases since it is 125 MB.

The file bl31.elf is ARM trusted firmware executable.

1.

Unzip both files into your a directory named AIE_embedded. 

Inside the AIE_embedded directory do:

Open jose_env_setup.sh. Make sure that you have obtained all the tools/libraries that the script uses from Xilinx.

Adjust the tools/library path to your own setup.

Make sure that this path: 

export PLATFORM=/home/josnu02/workspace_versal2/platform_edge_hwemu/export/platform_edge_hwemu/platform_edge_hwemu.xpfm

points to the file where you unzipped the hardware platform.

The common image below is obained from Xilinx:

export COMMON_IMAGE_VERSAL=/home/josnu02/Downloads/xilinx-versal-common-v2024.1_05230256/xilinx-versal-common-v2024.1

Replace the bl31.elf that comes with the image with the one you got in this repository. 

2.

Then do:
 
source jose_env_setup.sh 

Then:

rm -rf build/gemm_1024x1024x1024/ (if you have a prevous build, not necessary if it is your first run)

Then:

make run TARGET=hw ITER_CNT=1 EN_TRACE=1 GEMM_SIZE=1024

Then after a while there is an error message:


Error error: template-id ‘matMult<> …. acc64 does not match…

Go to:

AIE_embedded/build/gemm_1024x1024x1024/x1/hw/Work/ps/c_rts

and  open file:

aie_control_xrt.cpp

Modify the data type acc64 to acc80 in this file like this:

// Kernel Stub Definition
template<> void xf::dsp::aie::blas::matrix_mult::matrix_mult<int, int, 44, 16, 44, 0, 0, 1, 0, 0, 0, 704, 704, false, true, 44, 16, 44, 0, 1>::matMult(adf::io_buffer<int, adf::direction::in, adf::io_buffer_config<>> &__restrict,adf::io_buffer<int, adf::direction::in, adf::io_buffer_config<>> &__restrict,output_stream<acc80> *) { /* Stub */ } 
template<> void xf::dsp::aie::blas::matrix_mult::matrix_mult<int, int, 44, 16, 44, 0, 0, 1, 0, 0, 0, 704, 704, true, false, 44, 16, 44, 0, 1>::matMult(adf::io_buffer<int, adf::direction::in, adf::io_buffer_config<>> &__restrict,adf::io_buffer<int, adf::direction::in, adf::io_buffer_config<>> &__restrict,input_stream<acc80> *,adf::io_buffer<int, adf::direction::out, adf::io_buffer_config<>> &__restrict) { /* Stub */ } 
template<> void xf::dsp::aie::blas::matrix_mult::matrix_mult<int, int, 44, 16, 44, 0, 0, 1, 0, 0, 0, 704, 704, true, true, 44, 16, 44, 0, 1>::matMult(adf::io_buffer<int, adf::direction::in, adf::io_buffer_config<>> &__restrict,adf::io_buffer<int, adf::direction::in, adf::io_buffer_config<>> &__restrict,input_stream<acc80> *,output_stream<acc80> *) { /* Stub */ } 

Then once more:


make run TARGET=hw ITER_CNT=1 EN_TRACE=1 GEMM_SIZE=1024


Then after 10-15 minutes depending on your computer speed you will get messages like :

Design Packaging Complete...
####################################

###########################################################################
Hardware build, no emulation executed.

Use sd_card.img from below directory and, follow the steps in README.md for execution on board.
/home/josnu02/projects/Vitis-Tutorials-or/Vitis-Tutorials/AI_Engine_Development/AIE/Design_Tutorials/10-GeMM_AIEvsDSP/AIE_embedded/build/gemm_1024x1024x1024/x1/hw/package

3.

Then using a tool like balena etcher in Linux or win32diskimage in windows flash the sd_card.img to a sdcard. Insert sdcard in board and power on. 

Connect USB cable from computer to JTAG/UART interface in board. 

Then open putty with "sudo putty" and set the options to serial interface at /dev/ttyUSB1 and speed 115200. 

The board shoud now send messages over UART to putty.

After the board boots use "Petalinux" as user name and "xilinx" as password.

Then on the board linux prompt:

sudo -i

mount /dev/mmcblk0p1 /media

cd media

./gemm_aie_xrt-elf a.xclbin

The versal device executes application and reports results. It reports an execution time of 6-7 ms for the 1024x1024 dense matrix and runs the graph 2816 times. I estimated that this is the number of times the graph must run based on the calculations from Xilinx for the larger vck190 but I could be wrong here. This is available in makefile:

ifeq ($(GEMM_SIZE),32)
	GRAPH_ITER_CNT := 4*ITER_CNT
	else ifeq ($(GEMM_SIZE),64)
	GRAPH_ITER_CNT := 4*ITER_CNT
	else ifeq ($(GEMM_SIZE),128)
	GRAPH_ITER_CNT := 6*ITER_CNT
	else ifeq ($(GEMM_SIZE),256)
	GRAPH_ITER_CNT := 24*ITER_CNT
	else ifeq ($(GEMM_SIZE),512)
	GRAPH_ITER_CNT :=704*ITER_CNT
	else ifeq ($(GEMM_SIZE),1024)
	GRAPH_ITER_CNT :=2816*ITER_CNT
endif
endif

Note that in this example the input data is always 1 and then the result should be 1024 if the matrix size is 1024x1024. The application reports test passed.



