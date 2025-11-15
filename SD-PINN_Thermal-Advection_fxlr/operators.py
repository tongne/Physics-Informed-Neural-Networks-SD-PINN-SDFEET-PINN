# -*- coding: utf-8 -*-
"""
Created on Fri Jun 25 23:36:59 2021

@author: AMEVI
"""
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def losses_computing(self, x, y, t, model):
    with tf.GradientTape(persistent=True) as tape1:
        tape1.watch([x, y, t])
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch([x, y, t])
            X = tf.concat([x, y, t], 1)
            y_pred = model(X)
            # get the output layer values
            temp = y_pred[:, 0:1]
            u = (1.0 - ((y*self.lref - 0.003)/0.003)**2)
        # temperature gradients
        temp_x = tape2.gradient(temp, x)
        temp_y = tape2.gradient(temp, y)
        temp_t = tape2.gradient(temp, t)

    # temperature u second gradients
    temp_xx = tape1.gradient(temp_x, x)
    temp_yy = tape1.gradient(temp_y, y)

    def compute_coeff(power, power_max):
        return power#max(power_max - (power_max - power)*(self.epoch*2)/self.epochs, power)
        
    maxedp = max(self.power_tran, self.power_conv, self.power_cond)
    
    self.coeff_tran = compute_coeff(self.power_tran, maxedp)
    self.coeff_conv = compute_coeff(self.power_conv, maxedp)
    self.coeff_cond = compute_coeff(self.power_cond, maxedp)   
    
    maxhbc = max(self.power_outlet_h, self.power_outlet_k, self.power_ic, self.power_inlet)
    coeff_bc = maxedp/maxhbc
    self.coeff_ic = compute_coeff(self.power_ic, maxhbc)*coeff_bc
    self.coeff_inlet = compute_coeff(self.power_inlet, maxhbc)*coeff_bc #
    
    
    self.coeff_outlet_h = compute_coeff(self.power_outlet_h, maxhbc)*coeff_bc #
    self.coeff_outlet_k = compute_coeff(self.power_outlet_k, maxhbc)*coeff_bc #
    self.coeff_wall = compute_coeff(self.power_wall, maxhbc)*coeff_bc
    

    slices = np.invert(self.batch_slices['init_time'].to_numpy())
    term_tran = self.coeff_tran*temp_t
    term_conv = self.coeff_conv*u*temp_x
    term_cond = self.coeff_cond*(temp_xx + temp_yy)
    
    f_temp = term_tran + term_conv - term_cond
    lossTemp = tf.reduce_mean(tf.square(f_temp[slices])) 
    loss = lossTemp
    #print(loss)
    if tf.math.is_nan(loss):
        print("not a number detected after Navier Stokes loss")
        raise Exception
        
        
    if self.epoch % (self.epochs/self.printepoch) == 0 or self.epoch == self.epochs <= 2:

        self.df_losses_check = self.df_losses_check._append({
            "term-transient": tf.reduce_mean(tf.square(term_tran[slices])).numpy(),
            "term-convective": tf.reduce_mean(tf.square(term_conv[slices])).numpy(),
            "term-cond": tf.reduce_mean(tf.square(term_cond[slices])).numpy()}, ignore_index=True)
        self.df_losses_check.to_csv(r'termes_pde.txt', index=None, sep=' ')
        ax1 = self.df_losses_check.plot.line()
        ax1.figure.savefig('termes_pde.png')
        plt.close('all')
    ### Initial conditions losses
    slices = self.batch_slices['init_time'].to_numpy()
    lossInit = tf.zeros_like(loss)  # initialize the loss as the batch may not cover this boundary
    if any(slices):
        lossInit = tf.reduce_mean(tf.square(self.coeff_ic*(temp[slices] - self.Tinit / self.temp_ref)))\
                   #+ tf.reduce_mean(tf.square(self.kcond*self.dt*self.temp_ref*temp_xx[slices]/self.lref**2/self.density))\
                   #+ tf.reduce_mean(tf.square(self.kcond*self.dt*self.temp_ref*temp_yy[slices]/self.lref**2/self.density))\
                   #+ tf.reduce_mean(tf.square(self.cp/self.tref*self.dt*self.temp_ref*vflow[slices]*temp_x[slices]))\
                   #+ tf.reduce_mean(tf.square(self.cp/self.tref*self.dt*self.temp_ref*vflow[slices]*temp_y[slices]))
        loss = loss + lossInit
        if tf.math.is_nan(loss):
            print("not a number detected after Inlet loss")
            raise Exception
    ### Boundary losses
    # inlet
    slices = np.any(self.batch_slices[['inlet','inlet-top','inlet-bottom']].to_numpy(), axis=1)
    lossInlet = tf.zeros_like(loss) # initialize the loss as the batch may not cover this boundary    
    if any(slices):
        tempInlet = (self.Tinit - (self.Tinit - self.Tinlet)*t[slices]*self.tref/self.last_frame_time)/self.temp_ref
        lossInlet = tf.reduce_mean(tf.square(self.coeff_inlet*(temp[slices] - tempInlet))) #+ tf.reduce_mean(tf.square(f_temp[slices]))
        loss = loss + lossInlet
        if tf.math.is_nan(loss):
            print("not a number detected after Inlet loss")            
            raise Exception
            
    # outlet
    slices = np.any(self.batch_slices[['outlet','outlet-top', 'outlet-bottom']].to_numpy(), axis=1)
    lossOutlet = tf.zeros_like(loss) # initialize the loss as the batch may not cover this boundary
    if any(slices):
        self.TinfLinear = (self.Tinit - (self.Tinit - self.Tinf)*t[slices]*self.tref/self.last_frame_time)/self.temp_ref
        lossOutlet = tf.reduce_mean(tf.square(self.coeff_outlet_h*(self.TinfLinear - temp[slices])\
                                                                  - self.coeff_outlet_k*temp_x[slices]))\
                    + 0*tf.reduce_mean(tf.square(f_temp[slices]))
        loss = loss + lossOutlet
        if tf.math.is_nan(loss):
            print("not a number detected after Inlet loss")
            raise Exception

    # wall
    slices = np.any(self.batch_slices[['bottom', 'top', 'outlet-top', 'outlet-bottom', 'inlet-top', 'inlet-bottom']].to_numpy(), axis=1)
    lossWall = tf.zeros_like(loss) # initialize the loss as the batch may not cover this boundary
    if any(slices):
        lossWall = tf.reduce_mean(tf.square(self.coeff_wall*temp_y[slices])) #+ tf.reduce_mean(tf.square(f_temp[slices]))
        loss = loss + lossWall
        if tf.math.is_nan(loss):
            print("not a number detected after Inlet loss")
            raise Exception


    ## create output dataFrame 
    if (self.epoch%(self.epochs/self.outputepoch))==0 or self.epoch==self.epochs:
        print('coeff_tran = ', self.coeff_tran)
        print('coeff_conv = ', self.coeff_conv)
        print('coeff_cond = ', self.coeff_cond)
        print('coeff_ic = ', self.coeff_ic)
        print('coeff_inlet = ', self.coeff_inlet)
        print('coeff_outlet_h = ', self.coeff_outlet_h)
        print('coeff_outlet_k = ', self.coeff_outlet_k)
        print('coeff_wall = ', self.coeff_wall)
        pd.set_option("display.max_rows", None, "display.max_columns", None)
        temporal1 = self.batch_dataset[['node', 'zone', 'x_coordinate', 'y_coordinate', 'temperature', 'time']].reset_index(drop=True)
        temporal2 = pd.DataFrame(tf.concat([temp*self.temp_ref, u*self.lref/self.tref, term_tran, 
                    term_conv, term_cond, temp_x, u], axis=1).numpy(), columns=['temperature_pred', 'u_velocity',
                    'term_tran', 'term_conv', 'term_cond', 'user_var1', 'user_var2'])
        if self.firsTime:
            self.dfResults = pd.concat([temporal1, temporal2],axis=1)
            self.firsTime = False
        else:
            self.dfResults = pd.concat([self.dfResults, pd.concat([temporal1, temporal2],axis=1)])
    return [lossTemp, lossInit, lossInlet, lossOutlet, lossWall]
