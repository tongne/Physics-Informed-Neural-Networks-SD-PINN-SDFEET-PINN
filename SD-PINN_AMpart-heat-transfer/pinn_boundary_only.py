# -*- coding: utf-8 -*-
"""
Created on Tue May 11 23:53:32 2021

@author: AMEVI
"""

import pandas as pd
import numpy as np
# import tensorflow modules
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import TensorBoard
import matplotlib.pyplot as plt
import time
import math
import sys


# local modules
from operators import losses_computing

# Limiter la mémoire GPU à 10 Go
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Limiter la mémoire allouée par TensorFlow à 10 Go
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=10*1024)])  # en mégaoctets
        logical_gpus = tf.config.experimental.list_logical_devices('GPU')
        print(len(gpus), "Physical GPU,", len(logical_gpus), "Logical GPUs")
    except RuntimeError as e:
        # Erreur lors de la gestion de la mémoire GPU
        print(e)
else:
    print("########### No GPU found #########", gpus)
    print("################################################")
    # sys.exit()
plt.close('all')


class PinnFSW:
    def __init__(self):
        # material properties
        self.density = 4210e-12  # kg/m3 density
        self.cp = 770.0e6
        self.kcond = 26.
        #self.k = 1.5e8  # kg.s^-2/m   consistency
        # self.n = 0.014  # power law index
        # self.visco_min = 300.0  # kg/m/s Minimum viscosity
        # self.visco_max = 5.0e10  # kg/m/s Maximum viscosity
        # self.epsr_min = 0.01
        # self.shear_limit_tool = 300e6  # shear limit at the tool material interface
        self.method = 'boundaries_only' ## Choose the method : 'boundaries_internals', 'boundaries_only'        
        # notified the id of internal zones and the boundaries as given by fluent
        self.boundaries = {'bottomnods': {'id': 1}, 'topsurf': {'id': 10}, 'bottomsurf': {'id': 11}, 'powdersurf': {'id': 12}}  # the id of
        self.internals = {'fixed_zone': {'id': 0}}  #
        # initialize the number of epochs to train for, batch size, and initial learning rate
        self.epochs = 10000 
        self.init_learning_rate = 1e-3
        self.printepoch = 100
        self.nbatch = 5
        self.batch_size_output = 200000
        
        self.oldloss = 0

        # results dataFrameinitialization 'cell','zone','x_coordinate','y_coordinate', are mandatory
        self.firsTime_nods = True
        self.firsTime_fces = True
        
        self.tensorboard = TensorBoard(log_dir="logs/{}".format(time.time()))

    class Graph:
        def __init__(self):
            pass
        def plot(self, x_data, y_data, label):
            plt.close('all')
            res = plt.plot(x_data, y_data)
            plt.legend(res, label, loc='upper right')
            plt.show()
        
    # class AnimateGraph:          
    #     def __init__(self):
    #         self.x_data, self.y_data = [], []
    #         self.figure = plt.figure()
    #         self.line, = plt.plot_date(self.x_data, self.y_data, '-')
    #         self.newPlot = True
    #         self.anim = FuncAnimation(self.figure, self.animation, interval=1000)
    #         plt.show()
        
    #     def animation(self, frame):
    #         print(frame)
    #         if self.newPlot :
    #             self.line.set_data(self.x_data, self.y_data)                
    #             self.newPlot = False
    #         self.figure.gca().relim()
    #         self.figure.gca().autoscale_view()
    #         return self.line,
    #     def update(self, x_new, y_new ):
    #         self.x_data.append(x_new)
    #         self.y_data.append(y_new)
    #         self.newPlot = True
    def neural_network(self):
        #####################################################################
        ####        Basic Pre-processing
        #####################################################################
        
        # create dataset from files 
        datasetInternal = pd.read_csv('results_num.txt', sep='\s+') # boundary data
        datasetInternal = datasetInternal.sort_values(by=['time', 'label'])
        frames_time = pd.unique(datasetInternal['time']) # get time of frames
        self.last_frame_time = np.max(frames_time) # get last frame time
        self.dt = frames_time[1]-frames_time[0]
        
        datasetBound = pd.read_csv('results_num_boundary.txt', sep='\s+') # boundary data
        
        dataset = pd.concat([datasetBound, datasetInternal]).sort_values(by=['time', 'label']) # add internal data
        dataset.to_csv(r'temporal3Results.txt', index=None, sep=' ')
                
        # # get boundary noraml then remove it from dataset        
        # boundary_normals = datasetBound[['x_normal','y_normal']]/np.linalg.norm(datasetBound[['x_normal','y_normal']], axis=1)[:,np.newaxis] # not necessary 
        # datasetBound[['x_normal', 'y_normal']] = boundary_normals

        ## choose the columns data of the neural networks inputs data variables
        columnsX = ['zone', 'x_coordinate', 'y_coordinate', 'z_coordinate', 'time']
        dataset_x = dataset[columnsX]
        #create pandas dataFrame to locate each thread (or zone) = topsurf bottomnods powdersurf tool rotating_zone fixed_zone position in the dataset
        self.thread_slices = pd.DataFrame()
        def slicing(data, sets):   
            for key in sets:
                #print(key, sets)
                temporal = data[['zone']] == sets[key]['id']
                self.thread_slices[key] = list(temporal['zone'])
        
        ## save the position of boundary sets in the dataset
        slicing(dataset_x, self.boundaries)  
        ## save the position of internal sets in the dataset
        slicing(dataset_x, self.internals)
        ## add initial time to thread_slices
        self.thread_slices['init_time'] = list(dataset_x['time']==frames_time[0])
        
        ## create training data
        self.thread_slices.to_csv(r'temporalResults.txt', index=None, sep=' ')
        dataset.to_csv(r'temporal2Results.txt', index=None, sep=' ')
        X_train = dataset_x.drop(['zone'], axis=1)  # remove zone from inputs data
        # print(X_train)
        # self.lO = tf.maximum(tf.reduce_max(X_train['x_coordinate'])-tf.reduce_min(X_train['x_coordinate']),
        #                      tf.reduce_max(X_train['y_coordinate'])-tf.reduce_min(X_train['y_coordinate']))
        # self.tO = tf.reduce_max(X_train['time']) - tf.reduce_min(X_train['time'])
        # ## normalization
        # X_train = tf.divide(X_train, tf.concat([tf.concat([self.lO,self.lO], axis=0),[self.tO]], axis=0))
        X_train = tf.convert_to_tensor(X_train,
                                       dtype=tf.float32)  ## this conversion is required for derivatives with tensorflow
        temporal = tf.math.reduce_max(X_train, axis=0) - tf.math.reduce_min(X_train, axis=0)
        self.lref = tf.math.reduce_max(temporal[:3])
        

        self.tmax = temporal[-1]
        self.tref = temporal[-1] #self.lref**2*self.density*self.cp/self.kcond #
        X_train = X_train / tf.convert_to_tensor([self.lref, self.lref, self.lref, self.tref])
        #%%%% process dependent parameter
        self.temp_ref = 2000.
        self.Tinit = 200.
        self.Tinf = 20.
        self.Tbottom = 170
        
        self.heatPower = 3000
        self.hconvpowder = 4e-3
        self.hconvgaz = 200e-3
        
        self.dtp = 0.01*self.tref
        self.dlp = 0.01*self.lref
        
        self.power_tran = self.density*self.cp*self.temp_ref/self.tref
        self.power_cond = self.kcond*self.temp_ref/self.lref**2   
        
        self.power_ic = 0.01*self.power_tran*self.tref/self.dtp
        self.power_bottom = 0.01*self.power_tran*self.tref/self.dtp #
        self.power_powdersurf_h = 0.01*self.hconvpowder*self.temp_ref/self.dlp #
        self.power_powdersurf_k = 0.01*self.kcond*self.temp_ref/(self.lref*self.dlp) #
        self.power_topsurf_p = 0.01*self.heatPower/self.dlp
        self.power_topsurf_h = 0.01*self.hconvgaz*self.temp_ref/self.dlp
        self.power_topsurf_k = 0.01*self.kcond*self.temp_ref/(self.lref*self.dlp)

        self.power_max = max(self.power_tran, self.power_cond, self.power_ic, self.power_bottom, self.power_powdersurf_h,
                             self.power_powdersurf_k, self.power_topsurf_p, self.power_topsurf_h, self.power_topsurf_k)
        print(self.power_tran, self.power_cond, self.power_ic, self.power_bottom, self.power_powdersurf_h,
                             self.power_powdersurf_k, self.power_topsurf_p, self.power_topsurf_h, self.power_topsurf_k)
        # sys.exit()
        # self.coeff_tran /= self.normalizer
        # self.coeff_cond /= self.normalizer
        # self.coeff_tran_bc /= self.normalizer
        # self.coeff_cond_bc /= self.normalizer
        

        ## There is no Y_train data for outputs
        # outputs are [psi, p, sxx, syy, szz]      

        ####################################################################
        ####        build the model and initialize the optimizer
        #################################################################

        inputs = Input(shape=(4,))
        hidden = Dense(units=40, activation='tanh')(inputs)
        hidden = Dense(units=40, activation='tanh')(hidden)
        hidden = Dense(units=40, activation='tanh')(hidden)
        hidden = Dense(units=40, activation='tanh')(hidden)
        hidden = Dense(units=40, activation='tanh')(hidden)
        hidden = Dense(units=40, activation='tanh')(hidden)
        outputs = Dense(units=1)(hidden)
        model = Model(inputs=inputs, outputs=outputs)
        print(model.summary())

        opt = Adam(learning_rate=self.init_learning_rate)
        #opt = tf.keras.optimizers.Adamax(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-07, name='Adamax')
        #eras.optimizers.Nadam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-07, name='Nadam')
        def fn_random_positions(name, nsplit):
            nline = int(self.thread_slices[self.thread_slices[name]==True].shape[0]/nsplit)
            true_positions = self.thread_slices.index[self.thread_slices[name]==True]
            random_positions = true_positions.to_series().sample(n=nline, random_state=1).tolist()
            return random_positions

        def step(self, x, y, z, t):
            # Compute loss function
            with tf.GradientTape() as tape:
                losses  = losses_computing(self, x, y, z, t, model)
                loss = sum([tf.math.sqrt(lossi) for lossi in losses])                
                self.batch_losses += [[loss,] + [tf.math.sqrt(lossi) for lossi in losses]]    
            # calculate the gradients using our tape and then update the
            # model weights
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
        ####################################################################
        ####         train the model with the GradientTape
        ######################################################################
        # compute the number of batch updates per epoch
        
        print('----------------------------------------------------------------------------------------')
        print('Training data size = '+str(X_train.shape[0]) +'//// Number of batch = '+str(self.nbatch))
        print('----------------------------------------------------------------------------------------')
        # loop over the number of epochs
        x_data, y_datas = [],[]
        xy_dataFrame = pd.DataFrame(columns=['epoch', 'loss', 'lossTemp', 'lossInit', 'lossBottom', 'lossPowderSurf', 'lossGazSurfandHeat'])
        xy_learningrate = pd.DataFrame(columns=['epoch', 'learningrate'])
        labels_coeffs = ['coeff_tran','coeff_cond','coeff_ic','coeff_bottom','coeff_powdersurf_h','coeff_powdersurf_k',
                         'self.coeff_topsurf_p', 'self.coeff_topsurf_h', 'self.coeff_topsurf_k']
        xy_coeffs = pd.DataFrame(columns=['epoch']+labels_coeffs)
        for epoch in range(1, self.epochs+1):
            self.epoch = epoch
            if epoch%(self.epochs/self.printepoch)==0 and epoch >= 0:
            # show the current epoch number
                print("##### epoch {}/{}...".format(epoch , self.epochs), end=""+'\n') 
                
            #sys.stdout.flush()
            epochStart = time.time()
            # loop over the data in batch size increments
            self.batch_losses = []
            for i in range(self.nbatch):
                # determine starting and ending slice indexes for the current
                # batch internal
                start = 0
                random_positions = fn_random_positions('fixed_zone', 20)                    
                self.batch_slices_internal = tf.range(start,start+len(random_positions),1)
                self.batch_slices = random_positions
                # batch initial conditions
                start = start + len(random_positions)
                random_positions = fn_random_positions('init_time', 1)
                self.batch_slices_ic = tf.range(start,start+len(random_positions),1)
                self.batch_slices += random_positions
                # batch topsurf
                start = start + len(random_positions)
                random_positions = fn_random_positions('topsurf', 4)
                self.batch_slices_top = tf.range(start,start+len(random_positions),1)
                self.batch_slices += random_positions
                # batch bottomnods
                start = start + len(random_positions)
                random_positions = fn_random_positions('bottomnods', 4)
                self.batch_slices_bottom = tf.range(start,start+len(random_positions),1)
                self.batch_slices += random_positions
                # batch powdersurf
                start = start + len(random_positions)
                random_positions = fn_random_positions('powdersurf', 20)
                self.batch_slices_powder = tf.range(start,start+len(random_positions),1)
                self.batch_slices += random_positions

                # take a step
                x = tf.gather(X_train, self.batch_slices)[:,0:1]
                y = tf.gather(X_train, self.batch_slices)[:,1:2]
                z = tf.gather(X_train, self.batch_slices)[:,2:3]
                t = tf.gather(X_train, self.batch_slices)[:,3:4]
                self.batch_dataset = dataset.iloc[self.batch_slices] # -1 because iloc 
                
                step(self, x, y, z, t)
                if epoch%(self.epochs/self.printepoch)==0 and epoch >= 0:
                    print('batch '+str(i+1)+'/'+str(self.nbatch)) 
            # show timing information for the epoch
            epochEnd = time.time()
            elapsed = (epochEnd - epochStart) / 60.0            
            self.epochLosses = tf.reduce_mean(self.batch_losses, axis=0)            
            
            #self.Graph().plot(x_data, y_datas, labels)
            if epoch%(self.epochs/self.printepoch)==0 and epoch >= 0:
                print("took {:.4} minutes >>>> loss = {}".format(elapsed, self.epochLosses[0]))
                x_data.append([epoch])
                y_datas.append(self.epochLosses)
                xy_dataFrame.loc[epoch-1] = np.concatenate([[epoch], self.epochLosses], axis=0)
                labels = ['loss', 'lossTemp', 'lossInit', 'lossBottom', 'lossPowderSurf', 'lossGazSurfandHeat']
                xy_dataFrame.to_csv(r'losses.txt', index=None, sep=' ')
                xy_dataFrame.plot(x='epoch', y=labels)
                plt.savefig("losses.png")
                plt.close()
            if epoch%(self.epochs/self.printepoch)==0 or epoch == 1:
                xy_coeffs.loc[epoch-1] = np.concatenate([[epoch], [self.coeff_tran, self.coeff_cond, self.coeff_ic,
                        self.coeff_bottom, self.coeff_powdersurf_h, self.coeff_powdersurf_k, self.coeff_topsurf_p, self.coeff_topsurf_h,
                        self.coeff_topsurf_k]], axis=0)
                xy_coeffs.to_csv(r'coeffs.txt', index=None, sep=' ')
                xy_coeffs.plot(x='epoch', y=labels_coeffs)
                plt.savefig("coeffs.png")
                plt.close()
            # update learning rate
            if self.epoch%(self.epochs/100)==0 and self.epoch>self.epochs/2:
                if self.epochLosses[0] > self.oldloss : 
                    self.init_learning_rate /=2              
                    opt.learning_rate.assign(self.init_learning_rate)
                    print("######### New Learning Rate", self.init_learning_rate)
                    xy_learningrate.loc[epoch-1] = np.concatenate([[epoch], [self.init_learning_rate]], axis=0)
                    xy_learningrate.to_csv(r'learningrate.txt', index=None, sep=' ')
                self.oldloss = self.epochLosses[0] 
        numUpdates = math.ceil(X_train.shape[0] / self.batch_size_output)
        for i in range(0, numUpdates):
            # determine starting and ending slice indexes for the current
            # batch
            start = i * self.batch_size_output
            end = min(start + self.batch_size_output, X_train.shape[0])
            # take a step
            x = X_train[start:end][:, 0:1]
            y = X_train[start:end][:, 1:2]
            z = X_train[start:end][:, 2:3]
            t = X_train[start:end][:, 3:4]
            self.batch_slices = self.thread_slices.iloc[start:end] # -1 because iloc
            self.batch_dataset = dataset[start:end] # -1 because iloc
            X = tf.concat([x, y, z, t], 1)
            y_pred = model(X)
            # get the bottomput layer values
            temp = y_pred[:, 0:1]
            
            ## create output dataFrame 
            pd.set_option("display.max_rows", None, "display.max_columns", None)
        
            slices = np.any(self.batch_slices[['topsurf', 'bottomsurf', 'powdersurf']], axis=1).to_numpy()#self.batch_dataset['zone'].isin([0, 1])
            df = self.batch_dataset[slices]
            temporal1 = df[['label', 'zone', 'x_coordinate', 'y_coordinate', 'z_coordinate', 'temperature', 
                                            'time', 'normal_x', 'normal_y', 'normal_z', ]].reset_index(drop=True)
            temporal2 = pd.DataFrame(tf.concat([temp[slices]*self.temp_ref], axis=1).numpy(), columns=['temperature_pred'])
            
            if self.firsTime_fces:
                self.dfResults_fces = pd.concat([temporal1, temporal2],axis=1)
                self.firsTime_fces = False
            else:
                self.dfResults_fces = pd.concat([self.dfResults_fces, pd.concat([temporal1, temporal2],axis=1)])
            
            slices = np.any(self.batch_slices[['bottomnods','fixed_zone']], axis=1).to_numpy()#self.batch_dataset['zone'].isin([10,11,12])
            df = self.batch_dataset[slices]
            temporal1 = df[['label', 'zone', 'x_coordinate', 'y_coordinate', 'z_coordinate', 'temperature', 'time']].reset_index(drop=True)
            temporal2 = pd.DataFrame(tf.concat([temp[slices]*self.temp_ref], axis=1).numpy(), columns=['temperature_pred'])
            
            if self.firsTime_nods:
                self.dfResults_nods = pd.concat([temporal1, temporal2],axis=1)
                self.firsTime_nods = False
            else:
                self.dfResults_nods = pd.concat([self.dfResults_nods, pd.concat([temporal1, temporal2],axis=1)])
        print('coeff_tran = ', self.coeff_tran)
        print('coeff_cond = ', self.coeff_cond)
        print('coeff_ic = ', self.coeff_ic)
        print('coeff_bottom = ', self.coeff_bottom)
        print('coeff_powdersurf_h = ', self.coeff_powdersurf_h)
        print('coeff_powdersurf_k = ', self.coeff_powdersurf_k)
        print('coeff_topsurf_p = ', self.coeff_topsurf_p)
        print('coeff_topsurf_h = ', self.coeff_topsurf_h)
        print('coeff_topsurf_k = ', self.coeff_topsurf_k)
        self.dfResults_nods = self.dfResults_nods.reset_index(drop=True).sort_values(by=['time', 'label'])
        self.dfResults_nods.to_csv(r'results_nods.txt', index=None, sep=' ')
        self.dfResults_fces = self.dfResults_fces.reset_index(drop=True).sort_values(by=['time', 'label'])
        self.dfResults_fces.to_csv(r'results_fces.txt', index=None, sep=' ')
        

        
def main():
    simulator = PinnFSW()
    simulator.neural_network()
#
if __name__ == "__main__":
    main()
