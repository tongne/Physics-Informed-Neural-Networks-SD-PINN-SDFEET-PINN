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
    sys.exit()
plt.close('all')

class PinnFSW:
    def __init__(self):
        # material properties
        self.density = 4210.0  # kg/m3 density
        self.cp = 770.0
        self.kcond = 26.
        #self.k = 1.5e8  # kg.s^-2/m   consistency
        # self.n = 0.014  # power law index
        # self.visco_min = 300.0  # kg/m/s Minimum viscosity
        # self.visco_max = 5.0e10  # kg/m/s Maximum viscosity
        # self.epsr_min = 0.01
        # self.shear_limit_tool = 300e6  # shear limit at the tool material interface
        self.method = 'boundaries_only' ## Choose the method : 'boundaries_internals', 'boundaries_only'        
        # notified the id of internal zones and the boundaries as given by fluent
        self.boundaries = {'inlet': {'id': 1}, 'outlet': {'id': 2}, 'top': {'id': 3}, 'inlet-top': {'id': 4}, 'outlet-top': {'id': 5}, 
                'bottom': {'id': 6}, 'inlet-bottom': {'id': 7}, 'outlet-bottom': {'id': 8},}  # the id of
        self.internals = {'fixed_zone': {'id': 0}}  #
        # initialize the number of epochs to train for, batch size, and initial learning rate
        self.epochs = 20000
        self.batch_size = 2000000
        self.init_learning_rate = 1e-4
        self.printepoch = 50
        self.outputepoch = 2
        self.oldloss = 0.0
        # results dataFrameinitialization 'cell','zone','x_coordinate','y_coordinate', are mandatory
        self.firsTime = True
        self.df_losses_check = pd.DataFrame(columns=["term-transient", "term-convective", "term-cond"])
        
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
        dataset = pd.read_csv('results_num.txt', sep='\s+') # boundary data
        dataset = dataset.sort_values(by=['time', 'node'])
        frames_time = pd.unique(dataset['time']) # get time of frames
        self.last_frame_time = np.max(frames_time) # get last frame time
        self.dt = frames_time[1]-frames_time[0]
        
        # add additional zone : top and bottom
        ymax = dataset['y_coordinate'].max()
        ymin = dataset['y_coordinate'].min()
        print(ymax)
        for indx, row in dataset.iterrows():
            if row['y_coordinate'] > ymax-(ymax-ymin)*0.001:
                if row['zone'] == 0:
                   dataset.loc[indx, 'zone'] = 3
                elif row['zone'] == 1:
                   dataset.loc[indx, 'zone'] = 4
                elif row['zone'] == 2:
                   dataset.loc[indx, 'zone'] = 5
            if row['y_coordinate'] < ymin+(ymax-ymin)*0.001:
                if row['zone'] == 0:
                   dataset.loc[indx, 'zone'] = 6
                elif row['zone'] == 1:
                   dataset.loc[indx, 'zone'] = 7
                elif row['zone'] == 2:
                   dataset.loc[indx, 'zone'] = 8
                
        # # get boundary noraml then remove it from dataset        
        # boundary_normals = datasetBound[['x_normal','y_normal']]/np.linalg.norm(datasetBound[['x_normal','y_normal']], axis=1)[:,np.newaxis] # not necessary 
        # datasetBound[['x_normal', 'y_normal']] = boundary_normals

        ## choose the columns data of the neural networks inputs data variables
        columnsX = ['zone', 'x_coordinate', 'y_coordinate', 'time']
        dataset_x = dataset[columnsX]
        #create pandas dataFrame to locate each thread (or zone) = inlet outlet wall tool rotating_zone fixed_zone position in the dataset
        self.thread_slices = pd.DataFrame()
        def slicing(data, sets):   
            for key in sets:
                print(sets[key])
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
        self.lref = tf.math.reduce_max(temporal[:2])
        

        self.tmax = temporal[2]
        self.tref = temporal[2]#self.lref**2*self.density*self.cp/self.kcond
        X_train = X_train / tf.convert_to_tensor([self.lref, self.lref, self.tref])
        #%%%% process dependent parameter
        self.temp_ref = 1200.
        self.Tinlet = 20.
        self.Toutlet = 20.
        self.Tinit = 1200.
        self.Tinf = 20.
        self.hconv = 10000.
        self.vmax = 0.3
        

        self.dlp = 0.01*self.lref
        self.dtp = 0.01*self.tref
        
        self.power_tran = self.cp*self.temp_ref/self.tref
        self.power_conv = self.cp*self.vmax*self.temp_ref/self.lref
        self.power_cond = self.kcond*self.temp_ref/self.density/self.lref**2        
        
        self.power_ic = 0.01*self.power_tran*self.tref/self.dtp
        self.power_inlet = 0.01*self.power_tran*self.tref/self.dtp #
        self.power_outlet_h = 0.01*self.hconv*self.temp_ref/(self.density*self.dlp) #
        self.power_outlet_k = 0.01*self.kcond*self.temp_ref/(self.density*self.lref*self.dlp) #
        self.power_wall = 0.01*self.kcond*self.temp_ref/(self.density*self.lref*self.dlp)

        print(self.power_tran, self.power_conv, self.power_cond, self.power_ic, self.power_inlet, self.power_outlet_h, self.power_outlet_k,
                             self.power_wall)

        
        # self.normalizer = max(self.coeff_tran, self.coeff_cond, self.coeff_tran_bc, self.coeff_cond_bc)
        
        # self.coeff_tran /= self.normalizer
        # self.coeff_cond /= self.normalizer
        # self.coeff_tran_bc /= self.normalizer
        # self.coeff_cond_bc /= self.normalizer

        ## There is no Y_train data for outputs
        # outputs are [psi, p, sxx, syy, szz]      

        ####################################################################
        ####        build the model and initialize the optimizer
        #################################################################

        inputs = Input(shape=(3,))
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
        def step(self, x, y, t):
            # Compute loss function
            with tf.GradientTape() as tape:
                losses  = losses_computing(self, x, y, t, model)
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
        numUpdates = math.ceil(X_train.shape[0] / self.batch_size)
        print('----------------------------------------------------------------------------------------')
        print('Training data size = '+str(X_train.shape[0]) +'//// Number of batch = '+str(numUpdates))
        print('----------------------------------------------------------------------------------------')
        # loop over the number of epochs
        x_data, y_datas = [],[]
        labels = ['loss', 'lossTemp', 'lossInit', 'lossInlet', 'lossOutlet', 'lossWall']
        xy_dataFrame = pd.DataFrame(columns=['epoch']+labels)
        labels_coeffs = ['coeff_tran','coeff_conv','coeff_cond','coeff_ic','coeff_inlet','coeff_outlet_h','coeff_outlet_k ','coeff_wall']
        xy_coeffs = pd.DataFrame(columns=['epoch']+labels_coeffs)
        xy_learningrate = pd.DataFrame(columns=['epoch', 'learningrate'])
        for epoch in range(1, self.epochs+1):
            self.epoch = epoch
            if epoch%(self.epochs/self.printepoch)==0 and epoch >= 0:
            # show the current epoch number
                print("##### epoch {}/{}...".format(
                    epoch , self.epochs), end=""+'\n') 
            #sys.stdout.flush()
            epochStart = time.time()
            # loop over the data in batch size increments
            self.batch_losses = []
            for i in range(0, numUpdates):
                # determine starting and ending slice indexes for the current
                # batch
                start = i * self.batch_size
                end = min(start + self.batch_size, X_train.shape[0])
                # take a step
                x = X_train[start:end][:, 0:1]
                y = X_train[start:end][:, 1:2]
                t = X_train[start:end][:, 2:3]
                self.batch_slices = self.thread_slices.iloc[start:end] # -1 because iloc
                self.batch_dataset = dataset[start:end] # -1 because iloc
                step(self, x, y, t)
                if epoch%(self.epochs/self.printepoch)==0 and epoch >= 0:
                    print('batch '+str(i+1)+'/'+str(numUpdates)) 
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


                
                xy_dataFrame.to_csv(r'losses.txt', index=None, sep=' ')
                xy_dataFrame.plot(x='epoch', y=labels)
                plt.savefig("losses.png")
                                
                if epoch%(self.epochs/(self.printepoch*10))==0:
                    xy_dataFrame.to_csv(r'losses'+str(self.epoch)+'.txt', index=None, sep=' ')
                    plt.savefig("losses_"+str(self.epoch)+".png")    
                plt.close()
            if epoch%(self.epochs/self.printepoch)==0 or epoch == 1:
                xy_coeffs.loc[epoch-1] = np.concatenate([[epoch], [self.coeff_tran, self.coeff_conv, self.coeff_cond, self.coeff_ic, 
                        self.coeff_inlet, self.coeff_outlet_h, self.coeff_outlet_k, self.coeff_wall]], axis=0)
                xy_coeffs.to_csv(r'coeffs.txt', index=None, sep=' ')
                xy_coeffs.plot(x='epoch', y=labels_coeffs)
                plt.savefig("coeffs.png")
                plt.close()
            # # update learning rate
            # if self.epoch%(self.epochs/100)==0 and self.epoch>self.epochs/2:
            #     if self.epochLosses[0] > self.oldloss : 
            #         self.init_learning_rate /=2              
            #         opt.learning_rate.assign(self.init_learning_rate)
            #         print("######### New Learning Rate", self.init_learning_rate)
            #         xy_learningrate.loc[epoch-1] = np.concatenate([[epoch], [self.init_learning_rate]], axis=0)
            #         xy_learningrate.to_csv(r'learningrate.txt', index=None, sep=' ')
            #     self.oldloss = self.epochLosses[0] 
            if (self.epoch%(self.epochs/self.outputepoch))==0 or epoch==self.epochs:
                self.dfResults = self.dfResults.reset_index(drop=True).sort_values(by=['time', 'node'])
                if epoch==self.epochs:
                    self.dfResults.to_csv(r'results.txt', index=None, sep=' ')
                else:
                    self.dfResults.to_csv(r'results_'+str(epoch)+'.txt', index=None, sep=' ')
                self.firsTime = True
                plt.savefig("losses_"+str(self.epoch)+".png")
        
        

        
def main():
    simulator = PinnFSW()
    simulator.neural_network()
#
if __name__ == "__main__":
    main()
