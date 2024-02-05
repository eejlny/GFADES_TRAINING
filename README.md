# GFADES_TRAINING

gfades capable of inference and training with planetoid datasets and quantization of all tensors adjacency, features and weights.
 

Steps to run full implementation with a base design with one thread and 2 compute units done with Linux Ubuntu.

Clone the contents of this repository under a directory named workspace.

Setup path to the Vitis FPGA tools, for example:

**module load vitis/2022.1**

or

**source <path to tools>/Xilinx/Vitis/2022.1/settings64-Vitis.sh**

edit matrix.h located the gnn-rfsoc-mt-all-2022/src directory and verify the following lines so the hardware is generated
with 1 hardware thread and 2 compute units per thread. That is the base configuration and the highest performance configuration
that fits in the RFSOC 2x2 board consist of 4 hardware threads for FEA and ADJ and 8 compute units per thread. 

#define FEA_THREADS 1

#define ADJ_THREADS 1

#define B_WIDTH_BLOCK 2 

#define C_WIDTH_BLOCK 2

The compute unit always uses sblocks, sblocks groups multiple adj sparse rows into one for processing and it is useful with very sparse matrix to improve performance.
The USE_SBLOCKS controls if the write unit also uses sblocks and reads multiple FIFO channels comming from the compute unit 
or reads only one FIFO channel per core and this is generally better because it optimizes the loop that writes data to memory.

#define USE_SBLOCKS 0

#define USE_TAIL 0

recommended that USE_SBLOCKS is 0 and USE_TAIL 0 for performance

