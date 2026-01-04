#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 10 13:20:03 2023

@author: s1930614
"""
import matplotlib.pyplot as plt
import numpy as np
import random
import sys


def spin_array(rows, cols):
    """
    Create a grid of 1s and -1s, 1 rows, j columns
    """
    array = np.ones((rows, cols))
    
    #create loop that goes through each row and makes value negative depending on coin flip
    for i in range(cols):
        for j in range(rows):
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
        
def glauber(array, lattice_size, T):
    """
    Monte Carlo move using Metropolis algorithm with Glauber dynamics
    """
    #define coordinates of a random point
    i_flip = np.random.randint(0, len(array))
    j_flip = np.random.randint(0, len(array))
    
    #flip spin at coordinate 
    array[i_flip, j_flip] *= -1
    
    #calc delta E
    
    delta_E = energy_calc(array, 1, lattice_size, i_flip, j_flip)
    
    if delta_E <= 0:
        #return flipped array
        return array
    #else return with exponential probability
    else:
        p = np.exp(-(1/T)*delta_E)
        r = random.uniform(0, 1)
        if (r <= p):
            return array
        else:
            #flip array back
            array[i_flip, j_flip] *= -1
            return array
        
def iteration_kawasaki(iterations, lattice_size, T):
    array = spin_array(lattice_size, lattice_size)
    
    for i in range(iterations):
        for _ in range(lattice_size**2):
            array = kawasaki(array, lattice_size, T)
            
        if(i%5==0):
            plt.cla()
            im=plt.imshow(array, animated=True)
            plt.draw()
            plt.pause(0.0001)
            
def iteration_glauber(iterations, lattice_size, T):
    array = spin_array(lattice_size, lattice_size)
    for i in range(iterations):
        for _ in range(lattice_size**2):
            array = glauber(array, lattice_size, T)
            
        if (i%5==0):
            plt.cla()
            im=plt.imshow(array, animated=True)
            plt.draw()
            plt.pause(0.0001)
                
def run_code(model, lattice, T, iterations):
    model = int(model)
    lattice = int(lattice)
    T = float(T)
    iterations = int(iterations)
    if model == 0:
        print("Running Glauber...\nTemperature: {:.2f}\nLattice Size: {:.2f}\nSweeps: {:.2f}".format(T, lattice, iterations))
        iteration_glauber(iterations, lattice, T)
    else:
        print("Running Kawasaki...\nTemperature: {:.2f}\nLattice Size: {:.2f}\nSweeps: {:.2f}".format(T, lattice, iterations))
        iteration_kawasaki(iterations, lattice, T)
        
if len(sys.argv) == 5:
    run_code(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
else:
    print("\nScript takes exactly 4 arguments, " + str(len(sys.argv)-1) + " were given")
    print("\nPlease input:\n\nDYNAMIC MODEL\n0 - Glauber\n1- Kawasaki\n\nLATTICE SIZE\n\nTEMPERATURE\n\nITERATIONS")