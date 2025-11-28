import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import glob
#matplotlib notebook
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def calc_meissner(data, t, dt):

	I = np.zeros((4, len(t)))
	
	for i in range(len(t)):
		if(i!=0):
			dF_dt = np.abs(data[i] - data[i-1])/(t[i]-t[i-1])

			I[0, i] = I[0, i-1] + 1*dF_dt + (-I[0, i-1]*dt/(8*1* 1e-3)) 
			I[1, i] = I[1, i-1] + 0.24*dF_dt + (-(I[1, i-1] - 0.24*0.13)*dt/(200* 1e-3) )
			I[2, i] = I[2, i-1] + 0.07*dF_dt + (-I[2, i-1]*dt/(1744.6* 1e-3))
			I[3, i] = I[0, i] 

	return I[3,:]


def calc_merkel(data, t, dt):

	I = np.zeros((4, len(t)))
	
	for i in range(len(t)):
		if(i!=0):
			dF_dt = np.abs(data[i] - data[i-1])/(t[i]-t[i-1])

			if(dF_dt < 0):
				dF_dt = 0
			I[0, i] = I[0, i-1] + 0.74*dF_dt + (-I[0, i-1]*dt/(8*1* 1e-3)) 
			I[1, i] = I[1, i-1] + 0.24*dF_dt + (-(I[1, i-1] - 0.24*0.13)*dt/(200*1* 1e-3) )
			I[2, i] = I[2, i-1] + 0.07*dF_dt + (-I[2, i-1]*dt/(1744.6*1* 1e-3))
			I[3, i] = I[0, i] +  I[1, i] +  I[2, i] 

	return I[3,:]


path = os.getcwd() + "/"
#path = 'somewhere'
dir_name = ["Al_board", "buta_omote", "buta_ura", "cork", "denim", "rubber_board", "washi", "wood_board"]
title_name = ["aluminum", "outer leather of pigskin", "back leather of pigskin", "cork", "denim", "rubber board", "Japanese traditional paper", "wood board"]

i = 2
j = 3

dt = 0.1*1e-3
dt_data = 0.1 * 1e-3


clr =["r","g","b"]
fig,axes = plt.subplots(2,4,figsize=(20,10),squeeze=False)
sig_flc = np.zeros(8)
for i in range(8):
	sig_ave = np.zeros(5000)
	sig_std = np.zeros(5000)
	for j in range(20):
		df = pd.read_table(glob.glob(path+"tactile_data/" +dir_name[i]+ f"/data_{int(j+1)}_*")[0], header=None)
		df_np = df.to_numpy().T
		in_data_0 =  df_np[:3, 3000:8000]
		nt = in_data_0.shape[1]
		T = nt*dt_data
		t_array = np.arange(nt) * dt_data
		sig_ave += in_data_0[0,:]/20
		sig_std += (in_data_0[0,:])**2/20
		for k in range(3):	
			axes[i//4,i%4].plot(t_array, in_data_0[k,:], color=clr[k], label=f"sensor {k+1}")
	sig_std = np.sqrt(sig_std - sig_ave**2)
	sig_flc[i] = np.mean(sig_std)
	axes[i//4,i%4].set_title(title_name[i])
	axes[i//4,i%4].set_ylim([-0.4,0.4])
fig.savefig("fig2a.pdf")
plt.show()
