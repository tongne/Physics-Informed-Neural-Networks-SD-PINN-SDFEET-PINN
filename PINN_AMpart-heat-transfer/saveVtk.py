# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 14:22:00 2020

@author: amton
"""
import pandas as pd
import os
import shutil
##########/
# write fields outputs to vtk file
##########

def vtkwriter(filename1, filename2):
    print("#### Writing output to " + filename1)
    with open(filename1, 'w') as file:        
        file.write("# vtk DataFile Version 3.0 \n"
        + "modèle_VF_V1 \n"
        + "ASCII \n"
        + "DATASET UNSTRUCTURED_GRID \n"
        + "POINTS  " + str(nnods) + " float \n")
        for indx, coord in df_coordnods.iterrows():
            file.write(str(coord['x_coordinate']) + ' ' + str(coord['y_coordinate']) + ' ' + str(coord['z_coordinate']) + "\n")
        file.write("\n")
        
        ########
        file.write("CELLS " + str(nelmts) + " " + str(nelmts + nelmts * 8) + " \n")
        #
        #   4 ________6
        #    |\       \
        #    |5\_______\7
        #    | |       |
        #   0| |    2  |
        #     \|_______|
        #      1        3

    
        for indx, elmtconn in df_connelmts.iterrows():
            file.write(str(8) + " " + str(elmtconn['node1']-1) + " " + str(elmtconn['node2']-1) 
                       + " " + str(elmtconn['node4']-1) + " " + str(elmtconn['node3']-1) + " " + str(elmtconn['node5']-1) 
                       + " " + str(elmtconn['node6']-1) + " " + str(elmtconn['node8']-1) + " " + str(elmtconn['node7']-1) + "\n")
        file.write("\n")
    
        file.write("CELL_TYPES " + str(nelmts) + "\n")
        for i in range(nelmts):
            file.write("11 \n") # 11 for voxel elements and 12 for hexahedron
    
        file.write("POINT_DATA " + str(nnods) + " \n")
        
        file.write("SCALARS label int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for i in range(nnods):
            file.write(str(i) + " ")
        file.write("\n")
        
        file.write("SCALARS zone int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(int(row['zone'])) + " ")
        file.write("\n")
        
        file.write("SCALARS Temperature float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(row['temperature']) + " ")
        file.write("\n")
        
        file.write("SCALARS Temperature_pred float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(row['temperature_pred']) + " ")
        file.write("\n")
        
        file.write("SCALARS Erro_dtemp float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(abs(row['temperature_pred']-row['temperature'])) + " ")
        file.write("\n")
        if 'flow_velocity' in df_nods_inc.columns:            
            file.write("SCALARS Velocity float \n")
            file.write("LOOKUP_TABLE default \n")
            for indx, row in df_nods_inc.iterrows():
                file.write(str(row['flow_velocity']) + " ")
            file.write("\n")
        
        ## vector fields
        file.write("VECTORS Coordinates float \n") # coordinates
        for indx, row in df_nods_inc.iterrows():
            file.write(str(row['x_coordinate']) + " " + str(row['y_coordinate']) + " " + str(row['z_coordinate'])+ " ")
        file.write("\n")
        
        
    ### #############################################################################
    ### writting face outputs
    ### ############################################################################
    
    with open(filename2, 'w') as file:        
        file.write("# vtk DataFile Version 3.0 \n"
        + "modèle_VF_V1 \n"
        + "ASCII \n"
        + "DATASET UNSTRUCTURED_GRID \n"
        + "POINTS  " + str(nnods) + " float \n")
        for indx, coord in df_coordnods.iterrows():
            file.write(str(coord['x_coordinate']) + ' ' + str(coord['y_coordinate']) + ' ' + str(coord['z_coordinate']) + "\n")
        file.write("\n")
        
        ########
        file.write("CELLS " + str(nfces) + " " + str(nfces + nfces * 4) + " \n")
        #
        
        #
        #    2_______3
        #    |       |
        #    |       |
        #    |_______|
        #   0         1
        
        for indx, fceconn in df_connfces.iterrows():
            file.write(str(4) + " " + str(fceconn['node1']-1) + " " + str(fceconn['node2']-1) 
                       + " " + str(fceconn['node3']-1) + " " + str(fceconn['node4']-1)  + "\n")
        file.write("\n")
    
        file.write("CELL_TYPES " + str(nfces) + "\n")
        for i in range(nfces):
            file.write("9 \n") #  9 for quad elements
        file.write("POINT_DATA " + str(nnods) + " \n")
        
        file.write("SCALARS label int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for i in range(nnods):
            file.write(str(i) + " ")
        file.write("\n")
        
        file.write("SCALARS zone int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(int(row['zone'])) + " ")
        file.write("\n")
        
        file.write("SCALARS Temperature float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(row['temperature']) + " ")
        file.write("\n")
        
        file.write("SCALARS Temperature_pred float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(row['temperature_pred']) + " ")
        file.write("\n")
        
        file.write("SCALARS Erro_dtemp float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_nods_inc.iterrows():
            file.write(str(abs(row['temperature_pred']-row['temperature'])) + " ")
        file.write("\n")
        if 'flow_velocity' in df_nods_inc.columns:            
            file.write("SCALARS Velocity float \n")
            file.write("LOOKUP_TABLE default \n")
            for indx, row in df_nods_inc.iterrows():
                file.write(str(row['flow_velocity']) + " ")
            file.write("\n")
        
        ## vector fields
        file.write("VECTORS Coordinates float \n") # coordinates
        for indx, row in df_nods_inc.iterrows():
            file.write(str(row['x_coordinate']) + " " + str(row['y_coordinate']) + " " + str(row['z_coordinate'])+ " ")
        file.write("\n")
        
        
        file.write("CELL_DATA " + str(nfces) + " \n")
                
        file.write("SCALARS label float \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_fces_inc.iterrows():
            file.write(str(row['label']) + " ")
        file.write("\n")
        
        file.write("SCALARS zone int 1 \n")
        file.write("LOOKUP_TABLE default \n")
        for indx, row in df_fces_inc.iterrows():
            file.write(str(int(row['zone'])) + " ")
        file.write("\n")
        
        ## vector fields
        file.write("VECTORS FaceNormal float \n") # coordinates
        for indx, row in df_fces_inc.iterrows():
            file.write(str(row['normal_x']) + " " + str(row['normal_y']) + " " + str(row['normal_z'])+ " ")
        file.write("\n")
    
    
    

## read mesh 
df_coordnods = pd.read_csv('coord_nods.txt', sep='\s+') 
nnods = df_coordnods.shape[0]
df_connelmts = pd.read_csv('connectivity_elmts.txt', sep='\s+') 
nelmts = df_connelmts.shape[0]
df_connfces = pd.read_csv('connectivity_fces.txt', sep='\s+') 
nfces = df_connfces.shape[0]
                 
df_nods = pd.read_csv('results_nods.txt', sep='\s+')
frames_time = pd.unique(df_nods['time'])  # get time of frames
dt = frames_time[1]-frames_time[0]
df_fces = pd.read_csv('results_fces.txt', sep='\s+')
try:
    shutil.rmtree("./resultsData")
    os.mkdir('resultsData')
except:
    os.mkdir('resultsData')
    
for frame,time in enumerate(frames_time):
    print("#########################################################" )
    print("######## Time " , time)           
    df_nods_inc = df_nods.query('time > '+str(time-dt*0.01)+' and time < ' + str(time+dt*0.01))
    df_fces_inc = df_fces.query('time > '+str(time-dt*0.01)+' and time < ' + str(time+dt*0.01))
    print("hhhhh", 'time > '+str(time-dt*0.01)+' and time < ' + str(time+dt*0.01))
    vtkwriter("resultsData/nods_temperature"+str(frame)+".vtk", "resultsData/fces_temperature"+str(frame)+".vtk")  
        

    

    

