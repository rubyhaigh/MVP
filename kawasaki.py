#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 10 13:21:01 2023

@author: s1930614
"""
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import random
import time


def spin_array(rows, cols):
    """
    Create a grid of 1s and -1s, 1 rows, j columns
    """
    array = np.ones((rows, cols))
    
    #create loop that goes through each row and makes value negative depending on coin flip
    for i in range(rows):
        for j in range(cols):
            coinflip = round(random.uniform(0, 1))
            if (coinflip ==1):
                array[i, j] = array[i, j]*-1
    return array


def nearest_neighbours(array, lattice_size, i, j):
    """
    Find nearest neighbours based on position, array and lattice size, assumes square lattice
    """
    #find index positions of nearest neighbours (loops round at boundaries)
    left = (i, j-1)
    right = (i, (j+1)%lattice_size)
    top = (i-1, j)
    bottom = ((i+1)%lattice_size, j)
    
    #return integer values at these positions
    nn_array = [array[left[0], left[1]],
                array[right[0], right[1]],
                array[top[0], top[1]],
                array[bottom[0], bottom[1]]]
    nn_array = [int(item) for item in nn_array]
    
    return nn_array


def energy_calc(array, J, lattice_size, i, j):
    """
    Calculate energy of position with relation to its nearest neighbours
    """
    energy_sum = 2*array[i, j]*sum(nearest_neighbours(array, lattice_size, i, j))
    
    energy = -J * energy_sum
    
    return energy


def total_energy_calc(array, J, lattice_size):
    """
    Calculate the total energy of the current array, considering overcounting
    """
    energy = 0
    for i in range(lattice_size):
        for j in range(lattice_size):
            energy += (energy_calc(array, J, lattice_size, i, j))
            
    return(energy/4) #divide by 4 to account for overcounting
    

def kawasaki(array, lattice_size, T):
    """
    Monte Carlo move using Metropolis algorithm with Kawasaki dynamics
    """
    flip1 = (0, 0)
    flip2 = (0, 0)
    #create two flips, ensure they aren't the same coordinates and don't have the same spin
    while ((flip1==flip2) or (array[flip1[0], flip1[1]]==array[flip2[0], flip2[1]])):
        flip1 = (np.random.randint(0, len(array)), np.random.randint(0, len(array)))
        flip2 = (np.random.randint(0, len(array)), np.random.randint(0, len(array)))
    
    #flip spins, since both are different just multiply by -1
    array[flip1] *= -1
    array[flip2] *= -1
    
    
    #calc delta E
    
    #check if nearest neighbours perform ernergy calc with correction (+4)
    if (abs(flip1[0]-flip2[0])%lattice_size + flip1[1]-flip2[1])%lattice_size == 1:
        delta_E = energy_calc(array, 1, lattice_size, flip1[0], flip1[1]) + energy_calc(array, 1, lattice_size, flip2[0], flip2[1])+4
    else: #not nearest neighbours
        delta_E = energy_calc(array, 1, lattice_size, flip1[0], flip1[1])+ energy_calc(array, 1, lattice_size, flip2[0], flip2[1])
        
    if (delta_E <= 0):
        #return flipped array
        return array
    #else return with exponential probability
    else:
        p = np.exp(-(1/T)*delta_E)
        r = random.uniform(0, 1)
        if r <= p:
            return array
        else:
            #flip array back
            array[flip1] *= -1
            array[flip2] *= -1
            return array
        
def iteration_kawasaki(iterations, lattice_size, T, array=None):
    """
    Create array and iterate through sweeps performing kawasaki dynamics
    Determine average energy and heat capacity and perform bootstrap to determine error on heat capacity
    """
    #start timer for easy monitoring as code is running
    start = time.time()
    print("Running sweeps at T: {:.2f}".format(T))
    #if array is undefined, make a new one
    if array is None:
        array = spin_array(lattice_size, lattice_size)
        
    #create empty array for energies
    enlist = []
    for i in range(iterations):
        for _ in range(lattice_size**2):
            array = kawasaki(array, lattice_size, T)
        
        #collect energy values every 10 sweeps after equilibration time
        if (i>100) and (i%10==0):
            energy = total_energy_calc(array, 1, lattice_size)
            enlist.append(energy)
            
            
    av_cap, av_en = heat_capacity(enlist, T)
    
    
    #determine errors for heat capacity
    caplist = []
    for k in range(len(enlist)):
        enlist_new = []
        for l in range(len(enlist)):
            r = np.random.randint(0, len(enlist))
            enlist_new.append(enlist[r])
        caplist.append(heat_capacity(enlist_new, T)[0])
    
    squared_cap = np.mean(np.square(caplist))
    cap_squared = (np.mean(caplist))**2
    er_cap = np.sqrt(squared_cap - cap_squared)
    
    
    end = time.time()
    timer = end-start
    print("Time elapsed for T={:.1f}: {:.3f}s".format(T, timer))
    
    return av_cap, av_en, er_cap, array

def heat_capacity(enlist, T):
    """
    Calculate the heat capacity and the average energy
    """
    heat_capacity = (np.mean(np.square(enlist))/2500 - ((np.mean(enlist))**2)/2500)*1/(T**2)
    E = np.mean(enlist)
    return heat_capacity, E

def collate_mXEC_results_kawasaki(iterations, lattice_size):
    """
    Iterate through each temperature and perform the kawasaki flip and energy and heat capacity calculations
    """
    #create empty arrays
    av_cap = []
    er_cap = []
    av_en = []
    T_list = []
    #start temperature
    T = 1
    array1 = np.ones((lattice_size, int(lattice_size/2)))
    array2 = -np.ones((lattice_size, int(lattice_size/2)))
    array = np.concatenate((array1, array2), axis=1)
    for i in range(21):
        cap, en, cap_er, array = iteration_kawasaki(iterations, lattice_size, T, array)
        av_cap.append(cap)
        av_en.append(en)
        er_cap.append(cap_er)
        T_list.append(T)
        print("Temperature: {:.2f}".format(T))
        print("Energy: {:.2f}\nHeat Capacity: {:.4f}\n".format(av_en[i], av_cap[i]))
        #update temperature
        T += 0.1
        
    plt.errorbar(T_list, av_cap, yerr = er_cap, fmt='o')
    plt.errorbar(T_list, av_cap, yerr = er_cap)
    plt.xlabel("Temperature")
    plt.ylabel("Heat Capacity")
    plt.title("Kawasaki Heat Capacity against Temperature (with errors)")
    plt.savefig("Kawasaki_cap1.png")
    plt.show()
    plt.scatter(T_list, av_en)
    plt.plot(T_list, av_en)
    plt.xlabel("Temperature")
    plt.ylabel("Energy")
    plt.title("Kawasaki Energy against Temperature")
    plt.savefig("Kawasaki_en1.png")
    plt.show()
    
    pos_write(av_cap, "av_cap1.txt")
    pos_write(av_en, "av_en1.txt")
    pos_write(er_cap, "er_cap1.txt")
    
    
    
    
def pos_write(data, file_name):
    """
    Write calculated values to text files for quantitative checks of specific points
    """
    with open(file_name, "w") as f:
        for i in range(len(data)):
            pos = str(data[i])
            pos = pos.strip("[]")
            pos = pos.replace(",", "")
            f.write(pos + "\n")
            
collate_mXEC_results_kawasaki(10000, 50)