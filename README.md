The task for learning and discriminating tactile sensation consists of the following three phases.
1. learning - the liquid-readout connections are modified by spike-timing-dependent plasticity (STDP).
2. constructing the discriminator - spike patterns of readout population are classified and the average pattern for each material are derived.
3. test and evaluation - a spike pattern for an input is assigned into the closest average pattern and the prediction is evaluated.

In the phase 2 and 3, STDP are not applied, namely the connections are fixed after the phase 1.

training.py - simulation for the phase 1.
 This code initializes the LSM, randomly selects sensor data (in this phase, 100 trials for each material), and simulates the learning.
 As a result, this code ouputs connection matrices (w_in.npy, w_liq.npy, w_out.npy), and the selected trial numbers of sensor data (sample_seq.npy).

test.py - simulation for the phase 2 and 3.
 This code reads connection matrices, and selected trial numbers of sensor data, and simulates without STDP.
 The spiking activity of readouts are outputted, which are used for analyses.

figXXX.py - analyze the input data and the spiking activity, and generates figures.
 
