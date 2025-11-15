# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 14:22:00 2020

@author: amton
"""
import pandas as pd
import os
import shutil
#////////////////////////////
# write fields outputs to vtk file
#///////////////////////////

def vtkwriter(filename1):
    print("#### Writing output to " + filename1)
    with open(filename1, 'w') as file:        
        file.write("# vtk DataFile Version 3.0 \n"
        + "modèle_VF_V1 \n"
        + "ASCII \n"
        + "DATASET UNSTRUCTURED_GRID \n"
        + "POINTS  " + str(nnods) + " float \n")
        for indx, coord in df_coordnods.iterrows():
            file.write(str(coord['x_coordinate']) + ' ' + str(coord['y_coordinate']) + " 0.0" + "\n")
        file.write("\n")
        
        ########
        file.write("CELLS " + str(nelmts) + " " + str(nelmts + nelmts * 4) + " \n")
        #
        #    2_______3
        #    |       |
        #    |       |
        #    |_______|
        #   0         1
    
        for indx, elmtconn in df_connelmts.iterrows():
            file.write(str(4) + " " + str(elmtconn['node1']-1) + " " + str(elmtconn['node2']-1) 
                       + " " + str(elmtconn['node3']-1) + " " + str(elmtconn['node4']-1) + "\n")
        file.write("\n")
    
        file.write("CELL_TYPES " + str(nelmts) + "\n")
        for i in range(nelmts):
            file.write("9 \n")
    
        file.write("POINT_DATA " + str(nnods) + " \n")
        
        file.write("SCALARS label int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for i in range(nnods):
            file.write(str(i) + " ")
        file.write("\n")
        
        file.write("SCALARS zone int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_a.iterrows():
            file.write(str(int(row['zone'])) + " ")
        file.write("\n")
        
        file.write("SCALARS Temperature float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_a.iterrows():
            file.write(str(row['temperature']) + " ")
        file.write("\n")
        
        file.write("SCALARS Temperature_pred float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_a.iterrows():
            file.write(str(row['temperature_pred']) + " ")
        file.write("\n")
        
        file.write("SCALARS Errro_dtemp float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_a.iterrows():
            file.write(str(abs(row['temperature_pred']-row['temperature'])) + " ")
        file.write("\n")
        if 'u_velocity' in df_a.columns:            
            file.write("SCALARS Velocity float \n")
            file.write("LOOKUP_TABLE default \n")
            for indx, row in df_a.iterrows():
                file.write(str(row['u_velocity']) + " ")
            file.write("\n")
        
        ## vector fields
        file.write("VECTORS Coordinates float \n") # coordinates
        for indx, row in df_a.iterrows():
            file.write(str(row['x_coordinate']) + " " + str(row['y_coordinate']) + " " + str(0) + " ")
        file.write("\n")
    

## read mesh 
df_coordnods = pd.read_csv('coord_nods.txt', sep='\s+') 
nnods = df_coordnods.shape[0]
df_connelmts = pd.read_csv('connectivity_elmts.txt', sep='\s+') 
nelmts = df_connelmts.shape[0]
                 
df = pd.read_csv('results.txt', sep='\s+')
frames_time = pd.unique(df['time'])  # get time of frames
dt = frames_time[1]-frames_time[0]
try:
    shutil.rmtree("./resultsData")
    os.mkdir('resultsData')
except:
    os.mkdir('resultsData')
    
for frame,time in enumerate(frames_time):
    print("#########################################################" )
    print("######## Time " , time)           
    df_a = df.query('time > '+str(time-dt*0.01)+' and time < ' + str(time+dt*0.01))
    print("hhhhh", 'time > '+str(time-dt*0.01)+' and time < ' + str(time+dt*0.01))
    vtkwriter("resultsData/temperature"+str(frame)+".vtk")  
        

    

    

