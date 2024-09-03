# Pathway optimization as a post-processing step
A workflow to the desired synthetic routes for process chemistry optimization. This optimization approach aims to minimize number of reaction steps, precursor cost, solvent penalty, and process mass intensity while selecting the reaction routes that are most likely to occur. More details about ProChemOpt can be found in our paper.

## Overview
This repository performs the following steps:
1. Performs a tree search to identify synthetic routes for a set of provided candidate molecules using ASKCOS.
2. Calculates process metric scores for all reactions in the network.
3. Defines optimization problem variables using PuLP
4. Sets relevant constraints on the optimization variables and sets the objective function.
5. Solves optimization problem.
6. Outputs the resulting selected routes and target molecules.

## Requirements
To use ASKCOS to perform retrosynthesis searches, propose conditions, and score reactions, an API address to a deployed version of ASKCOS is required.

Dependencies:
* Python >= 3.7
* Remaining requirements in requirements.txt
* 
Pathway Optimizer has been tested on Python version 3.9 on Windows.

## Installation
To begin installation, create a virtual environment for optimization and install additional requirements through pip.

## Running ProChemOpt
### Settings
### Output
### Runtime

## Reproducing results
The results shown in our paper can be reproduced using the script. This selects routes from previously generated retrosynthesis trees with previously computed conditions and process scores. For each case study, this information is stored in the relevant examples folder as a json file. Each example contains a file that builds a route graph from the existing trees json file.
