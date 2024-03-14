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

Also check

#define MAX_N    20480 //adj dimensions 
#define MAX_M    20480 //Number of features fea 
#define MAX_P    64

That will allocate enough BRAM to work with datasets such as the planetoid datasets.

The compute unit always uses sblocks, sblocks groups multiple adj sparse rows into one for processing and it is useful with very sparse matrix to improve performance.
The USE_SBLOCKS controls if the write unit also uses sblocks and reads multiple FIFO channels comming from the compute unit 
or reads only one FIFO channel per core and this is generally better because it optimizes the loop that writes data to memory.

#define USE_SBLOCKS 0

#define USE_TAIL 0

recommended that USE_SBLOCKS is 0 and USE_TAIL 0 for performance

Check that in the C simulation testbench the data path is pointing to the right location in your system. You will need to update these paths:

static const std::string adj_name = "C:/Users/josnu02/workspace/gnn-z2/data/matrices/adj_32b.txt";

static const std::string fea_name = "C:/Users/josnu02/workspace/gnn-z2/data/matrices/fea_32b.txt";

static const std::string w_name = "C:/Users/josnu02/workspace/gnn-z2/data/matrices/weights_32b.txt";

Make sure that these variables are defined in matrix_mult.h so training configuration is enabled.

#define TRAINING

#define EIGHTBIT

Make sure that in testbench main_float.cpp uses gemm 0 so sparse,sparse,dense matrices are used:

#define use_gemm 0

//mode 0 S S D 00

//mode 1 S D D 01

//mode 2 D S D 10


Then, HLS simulation should display results as below. The large number of zeros are the result of the presence of the rectifier logic that sets to zero any negative output.

CPU  Total execution time = 431.561 msec

out :data index= 0 0 kernel = 29b0260

out :data index= 0 1 kernel = d43af0

out :data index= 0 2 kernel = 1e5190

out :data index= 0 3 kernel = 0

out :data index= 0 4 kernel = 0

out :data index= 0 5 kernel = 0

out :data index= 0 6 kernel = 0

out :data index= 0 7 kernel = 0

out :data index= 0 8 kernel = 0

out :data index= 0 9 kernel = 0

out :data index= 0 a kernel = 0

out :data index= 0 b kernel = 0

out :data index= 0 c kernel = 0

out :data index= 0 d kernel = 0

out :data index= 0 e kernel = 0

out :data index= 0 f kernel = 0

out :data index= 0 10 kernel = 0

out :data index= 0 11 kernel = 0

out :data index= 0 12 kernel = 0

out :data index= 0 13 kernel = 0

out :data index= 0 14 kernel = 0

out :data index= 0 15 kernel = 0

out :data index= 0 16 kernel = 0

out :data index= 0 17 kernel = d43af0

Now move to the VIVADO implementation using the same block diagram as in the GFADES project. 

The Jupyter directory contains a full GCN network for the planetoid datasets that uses the accelerator. It requires torch_geometric==2.0.1 installed on the board.
The notebook currently offloads the forward passes to the FPGA for both layers and contains a custom backward path that uses tensors saved from the hardware. T
There is also work on offloading the backward path calculations.  

Check the notebook planetoid_or.ipynb and find these settings:

custom=1 #use my own custom pass (needed to use accelerator) and not original pytorch implementation 

accb = 0 #use accelerator in custom backward path

acc=1 #use accelerator in custom forward path


Perform a first test with custom = 0, accb = 0, and acc= 0. This will set the system to use Pytorch implementation for everything in floating point format.

Set dataset_sel = "Cora"

Run the notebook and see how the accuracy improves for the different epochs as show below. 

Now set custom = 1, accb = 0, acc = 1. This will use the hardware for the forward pass. Repite experiment.

You can also set profiling to 1 to get timing info on the different parts of the network execution.  

Make sure that the quantization is set to 8-bits with a_qbits = 8, f_qbits = 8 w_qbits = 8. This will quantize all the tensors to 8 bits.


Run the notebook and see how the accuracy improves for the different epochs.

Once you are happy that the 8-bit quantization works try 4 and 2 bit. 

The results below have been extracted from a run with a 4-bit quantization target on the cora dataset. 

The system starts learning after epoch 6. The high-precission data path messages indicate that a training configuration is active.

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 006, Train Acc: 0.5248,Test Acc: 0.5170, Time: 12.3746

MAX FEA

real max fea  2231

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 007, Train Acc: 0.6755,Test Acc: 0.6520, Time: 12.4171

MAX FEA

real max fea  2423

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 008, Train Acc: 0.7368,Test Acc: 0.7060, Time: 12.2606

MAX FEA

real max fea  2582

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 009, Train Acc: 0.7533,Test Acc: 0.7160, Time: 12.4475

MAX FEA

real max fea  2743

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 010, Train Acc: 0.7591,Test Acc: 0.7260, Time: 12.1041

MAX FEA

real max fea  2865

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 011, Train Acc: 0.7848,Test Acc: 0.7450, Time: 12.2951

MAX FEA

real max fea  2967

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 012, Train Acc: 0.8046,Test Acc: 0.7670, Time: 12.3174

MAX FEA

real max fea  3079

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 013, Train Acc: 0.8228,Test Acc: 0.7720, Time: 12.6079

MAX FEA

real max fea  3164

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 014, Train Acc: 0.8353,Test Acc: 0.7830, Time: 12.3961

MAX FEA

real max fea  3230

Running TRAIN with 4 -bit forward path

high precision data path

high precision data path

Running TEST

high precision data path

high precision data path

high precision data path

high precision data path

Mask: 0xffff0000 Stage: 000 Epoch: 015, Train Acc: 0.8477,Test Acc: 0.7980, Time: 12.3686

MAX FEA



Finally if you got this far set custom = 1, accb = 1, acc = 1. This will use the hardware for the forward pass and backward pass. 

You need to regenerate the hardware with different memory allocation

#define MAX_N    4096 //adj dimensions 
#define MAX_M    4096 //Number of features fea 
#define MAX_P    4096

The reason is that although the number of hidden channels is low in inference in backward the matrix allocation for weights is affected by a transpose and much larger. 

Generate a new bitstream and repite experiment.

I call this method HAOT (Harware-Aware On-device Training). This is experimental and only has been tested with Cora. 
Note that to explore quantization effects you do not need to use the hardware in the backward path.Using the hardware in the forward path is enough.


There are two other notebooks:

planetoid.ipynb explores further internal scaling and clipping parameters needed to optimize PIPO BRAM memory. For example:

 #8-bit 
 my_ip.register_map.scale_fea = 0x00000200 #scale fea
 internal_quantization = 0x0000007F #8 bit (-127,127)
 deq_o=deq_o*pow(2, 23) 

 This compreses the outpout from the first stage of feature processing with the scale_fea and clips to 8-bit the internal results going into this PIPOs.

planetoid_inf.ipynb 

jupyter notebook that only performs inference with a optimized hardware bistream for a single quantized target (e.g. 8-bit)







