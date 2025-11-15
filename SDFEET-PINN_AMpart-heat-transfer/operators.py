# -*- coding: utf-8 -*-
"""
Created on Fri Jun 25 23:36:59 2021

@author: AMEVI
"""
import tensorflow as tf
import pandas as pd
import numpy as np
import sys
def losses_computing(self, x, y, z, t, model):
    with tf.GradientTape(persistent=True) as tape1:
        tape1.watch([x, y, z, t])
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch([x, y, z, t])
            X = tf.concat([x, y, z, t], 1)
            y_pred = model(X)
            # get the output layer values
            temp = y_pred[:, 0:1]
        # temperature gradients
        temp_x = tape2.gradient(temp, x)
        temp_y = tape2.gradient(temp, y)
        temp_z = tape2.gradient(temp, z)
        temp_t = tape2.gradient(temp, t)

    # temperature u second gradients
    temp_xx = tape1.gradient(temp_x, x)
    temp_yy = tape1.gradient(temp_y, y)
    temp_zz = tape1.gradient(temp_z, z)

    def compute_coeff(power):
        return max(self.power_max - (self.power_max - power)*(self.epoch*2)/self.epochs, power)
        
       
    self.coeff_tran = compute_coeff(self.power_tran)
    self.coeff_cond = compute_coeff(self.power_cond)#self.power_cond/self.power_tran#
       
    coeff_bc = max(self.power_tran, self.power_cond)/self.power_max
    
    self.coeff_ic = compute_coeff(self.power_ic)*coeff_bc
    self.coeff_bottom = compute_coeff(self.power_bottom)*coeff_bc #
    self.coeff_powdersurf_h = compute_coeff(self.power_powdersurf_h)*coeff_bc#self.power_powdersurf_h/self.power_powdersurf_k#
    self.coeff_powdersurf_k = compute_coeff(self.power_powdersurf_k)*coeff_bc
    self.coeff_topsurf_p = compute_coeff(self.power_topsurf_p)*coeff_bc#self.power_topsurf_p/self.power_topsurf_k#
    self.coeff_topsurf_h = compute_coeff(self.power_topsurf_h)*coeff_bc#self.power_topsurf_p/self.power_topsurf_k#
    self.coeff_topsurf_k = compute_coeff(self.power_topsurf_k)*coeff_bc
    
       
    term_tran = self.coeff_tran*temp_t
    term_cond = self.coeff_cond*(temp_xx + temp_yy + temp_zz)

    f_temp = term_tran - term_cond
    lossTemp = tf.reduce_mean(tf.square(tf.gather(f_temp, self.batch_slices_internal))) 
    #print(loss)
    if tf.math.is_nan(lossTemp):
        print("not a number detected after Navier Stokes loss")          
        raise Exception
        
    ### Initial conditions losses
    lossInit = tf.reduce_mean(tf.square(self.coeff_ic*(tf.gather(temp, self.batch_slices_ic)- self.Tinit / self.temp_ref)))\
               #+ tf.reduce_mean(tf.square(self.kcond*self.dt*self.temp_ref*temp_xx[slices]/self.lref**2/self.density))\
               #+ tf.reduce_mean(tf.square(self.kcond*self.dt*self.temp_ref*temp_yy[slices]/self.lref**2/self.density))\
               #+ tf.reduce_mean(tf.square(self.cp/self.tref*self.dt*self.temp_ref*vflow[slices]*temp_x[slices]))\
               #+ tf.reduce_mean(tf.square(self.cp/self.tref*self.dt*self.temp_ref*vflow[slices]*temp_y[slices]))
    if tf.math.is_nan(lossInit):
        print("not a number detected after Inlet loss")
        raise Exception
            
    ### Boundary losses
    # bottomnods    
    tempBottom = (self.Tinit - (self.Tinit - self.Tbottom)*tf.gather(t, self.batch_slices_bottom)*self.tref/self.last_frame_time)/self.temp_ref
    lossBottom = tf.reduce_mean(tf.square(self.coeff_bottom*(tf.gather(temp, self.batch_slices_bottom) - tempBottom)))
    if tf.math.is_nan(lossBottom):
        print("not a number detected after Inlet loss")            
        raise Exception
        
    # powdersurf
    boundary_normal = tf.cast(tf.gather(self.batch_dataset[['normal_x', 'normal_y', 'normal_z']], self.batch_slices_powder), tf.float32)
    TinfLinear = (self.Tinit - (self.Tinit - self.Tinf)*tf.gather(t, self.batch_slices_powder)*self.tref/self.last_frame_time)/self.temp_ref
    lossPowderSurf = tf.reduce_mean(tf.square(self.coeff_powdersurf_h*(TinfLinear - tf.gather(temp, self.batch_slices_powder))\
                     - self.coeff_powdersurf_k*(tf.gather(temp_x, self.batch_slices_powder)*boundary_normal[:,0:1] 
                                                + tf.gather(temp_y, self.batch_slices_powder)*boundary_normal[:,1:2] 
                                                + tf.gather(temp_z, self.batch_slices_powder)*boundary_normal[:,2:3])))   
    if tf.math.is_nan(lossPowderSurf):
        print("not a number detected after Inlet loss")
        raise Exception
        
    # lossGazSurfandHeat
    boundary_normal = tf.cast(tf.gather(self.batch_dataset[['normal_x', 'normal_y', 'normal_z']], self.batch_slices_top), tf.float32)
    TopsurfHeat = self.coeff_topsurf_p*tf.gather(t, self.batch_slices_top)*self.tref/self.last_frame_time
    TinfLinear = (self.Tinit - (self.Tinit - self.Tinf)*tf.gather(t, self.batch_slices_top)*self.tref/self.last_frame_time)/self.temp_ref
    lossGazSurfandHeat = tf.reduce_mean(tf.square(TopsurfHeat\
                        + self.coeff_topsurf_h*(TinfLinear - tf.gather(temp, self.batch_slices_top))\
                        - self.coeff_topsurf_k*(tf.gather(temp_x, self.batch_slices_top)*boundary_normal[:,0:1] \
                                                + tf.gather(temp_y, self.batch_slices_top)*boundary_normal[:,1:2] \
                                                + tf.gather(temp_z, self.batch_slices_top)*boundary_normal[:,2:3])))   
    if tf.math.is_nan(lossGazSurfandHeat):
        print("not a number detected after Inlet loss")
        raise Exception   
            
        #print('iiiiiii', tf.reduce_mean(tf.square(temp[slices])))
        
   # tool
#    slices = self.batch_slices['tool'].to_numpy()
#    if any(slices):
#        lossTool = tf.reduce_mean(tf.square((u[slices])))\
#                    + tf.reduce_mean(tf.square(v[slices]))
#        loss = loss + lossTool
#        if tf.math.is_nan(loss):
#            print("not a number detected after Tool loss")
#            raise Exception
           
    
    return [lossTemp, lossInit, lossBottom, lossPowderSurf, lossGazSurfandHeat]
