

from scipy import stats

import os
import numpy as np
import tensorflow as tf
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

import copy
import argparse
from utils import generate_run_ID
import random
from visualize import compute_ratemaps, plot_ratemaps
from tqdm import tqdm
from scores_minimal_fix import GridScorer
from scipy.stats import ttest_ind

parser = argparse.ArgumentParser()


parser.add_argument('--save_dir',
                    default='/Users/x/Downloads/Models/',
                    help='directory to save trained models')
parser.add_argument('--n_epochs',
                    default=100, 
                    help='number of training epochs') #100,
parser.add_argument('--n_steps',
                    default= 1000, 
                    help='batches per epoch') #1000,
parser.add_argument('--batch_size',
                    default=200,
                    help='number of trajectories per batch') #200
parser.add_argument('--sequence_length',
                    default=20,
                    help='number of steps in trajectory') #20
parser.add_argument('--learning_rate',
                    default= 1e-4, 
                    help='gradient descent learning rate') #1e-4
parser.add_argument('--Np',
                    default= 512, #256, #512, 
                    help='number of place cells') #512
parser.add_argument('--Ng',
                    default= 4096, #2048, #4096,                                                                                                                                                                                                                                                             
                    help='number of grid cells') #4096
parser.add_argument('--place_cell_rf',
                    default=0.12,
                    help='width of place cell center tuning curve (m)') #0.12
parser.add_argument('--surround_scale',
                    default=2,
                    help='if DoG, ratio of sigma2^2 to sigma1^2') #2
parser.add_argument('--RNN_type',
                    default='RNN',
                    help='RNN or LSTM')
parser.add_argument('--activation',
                    default='relu',
                    help='recurrent nonlinearity')
parser.add_argument('--weight_decay',
                    default=1e-4,
                    help='strength of weight decay on recurrent weights') #1e-4
parser.add_argument('--DoG',
                    default=True,
                    help='use difference of gaussians tuning curves')
parser.add_argument('--periodic',
                    default=False,
                    help='trajectories with periodic boundary conditions')
parser.add_argument('--box_width',
                    default=2.2, #
                    help='width of training environment') #2.2
parser.add_argument('--box_height',
                    default=2.2, 
                    help='height of training environment') #2.2
parser.add_argument('--device',
                    default='mps' if torch.backends.mps.is_available() else 'cpu',
                    #default='cuda' if torch.cuda.is_available() else 'cpu',
                    help='device to use for training')

options = parser.parse_args()
options.run_ID = generate_run_ID(options)

print(f'Using device: {options.device}')

#random.seed(x) for paired tests

# Globals
n_seeds = 10 #3 original
n_g = options.Ng
save_flag = True #False
save_path = '/Users/x/Downloads/Models/out/'
model_dir = '/Users/x/Downloads/Models/'
os.makedirs(save_path, exist_ok=True)
# Computing grid
res = 20
n_avg = 100

starts = [0.2] * 10
ends = np.linspace(0.4, 1.0, num=10)
box_width=options.box_width
box_height=options.box_height
coord_range=((-box_width/2, box_width/2), (-box_height/2, box_height/2))
masks_parameters = zip(starts, ends.tolist())
scorer = GridScorer(res, coord_range, masks_parameters)

grid_score_thresh = 0.3
grid_scores_60 = np.zeros((2, n_seeds, n_g))
grid_orientations_60 = np.zeros((2, n_seeds, n_g))
grid_spacings_60 = np.zeros((2, n_seeds, n_g))
grid_scores_90 = np.zeros((2, n_seeds, n_g))
grid_orientations_90 = np.zeros((2, n_seeds, n_g))
grid_spacings_90 = np.zeros((2, n_seeds, n_g))
population_scores_60 = np.zeros((2, n_seeds))
population_scores_90 = np.zeros((2, n_seeds))
activations_plot = np.zeros((2, n_seeds, n_g, res, res))
population_sacs = np.zeros((2, n_seeds, 2 * res - 1, 2 * res - 1))
run_nums=20

for ii in range(run_nums): #n_seeds):
    if ii<n_seeds:
        from place_cells import PlaceCells
        from trajectory_generator_allocentric import TrajectoryGenerator
        from model_allocentric import RNN
        from trainer import Trainer
        place_cells = PlaceCells(options)
        trajectory_generator = TrajectoryGenerator(options, place_cells)
        
        model = RNN(options, place_cells)
        model = model.to(options.device)
        model_folder = 'Allocentric/Expanded/n = ' + str(n_g) + '/Seed ' + str(ii) + '/'
        model_parameters = 'steps_20_batch_200_RNN_' + str(n_g) + '_relu_rf_012_DoG_True_periodic_False_lr_00001_weight_decay_00001/' 
        model_name = 'epoch_35.pth'#'final_model.pth' #'epoch_15.pth' #'final_model.pth'
        model_run_dir='run_'+str(ii)+ '/'
        saved_model = torch.load(model_dir + 'Allocentric/' + model_run_dir + model_parameters + model_name, map_location=torch.device('cpu'))
        #saved_model = torch.load(model_dir + model_folder + model_parameters + model_name, map_location=torch.device('cpu'))
        model.load_state_dict(saved_model)
        #random.seed(x) for paired tests
        activations, rate_map, _, _ = compute_ratemaps(model, trajectory_generator, options, res=res, Ng=n_g)
            
        activations_plot[0, ii, :, :, :] = activations
        rate_map_population = [np.sum(rate_map, axis = 0)]
        
        score_60, score_90, _, _, _, _ = zip(
            *[scorer.get_scores(rm.reshape(res, res)) for rm in tqdm(rate_map)])
        score_60 = np.array(score_60)
        score_90 = np.array(score_90)

        grid_scores_60[0, ii, :] = score_60
        grid_scores_90[0, ii, :] = score_90
        
        counter = 0
        for rm in tqdm(rate_map):
            if score_60[counter] > grid_score_thresh:
                gs, go = scorer.get_spacing(rm.reshape(res, res))
            else:
                gs = np.nan
                go = np.nan
            grid_spacings_60[0, ii, counter] = gs 
            grid_orientations_60[0, ii, counter] = go * 180 / np.pi
            counter += 1
            
        
        counter = 0
        for rm in tqdm(rate_map):
            if score_90[counter] > grid_score_thresh:
                gs, go = scorer.get_spacing_square((rm.reshape(res, res)))
            else:
                gs = np.nan
                go = np.nan
            grid_spacings_90[0, ii, counter] = gs 
            grid_orientations_90[0, ii, counter] = go * 180 / np.pi
            counter += 1

        
        score_60_pop, score_90_pop, _, _, pop_sac, _ = zip(
            *[scorer.get_scores(rm.reshape(res, res)) for rm in tqdm(rate_map_population)])

        population_scores_60[0, ii] = score_60_pop[0]
        population_scores_90[0, ii] = score_90_pop[0]
        population_sacs[0, ii, :, :] = pop_sac[0]
    else:
        # Egocentric
        from place_cells import PlaceCells
        from trajectory_generator import TrajectoryGenerator
        from model import RNN
        from trainer import Trainer
        place_cells = PlaceCells(options)
        trajectory_generator = TrajectoryGenerator(options, place_cells)
        
        model = RNN(options, place_cells)
        model = model.to(options.device)
        model_folder = 'Egocentric/n = ' + str(n_g) + '/Seed ' + str(ii) + '/'
        model_parameters = 'steps_20_batch_200_RNN_' + str(n_g) + '_relu_rf_012_DoG_True_periodic_False_lr_00001_weight_decay_00001/' 
        model_name = 'final_model.pth' #'epoch_15.pth' #'final_model.pth'
        model_run_dir='run_'+str(ii)+ '/'
        saved_model = torch.load(model_dir + 'Egocentric/' +model_run_dir+ model_parameters + model_name, map_location=torch.device('cpu'))
        #saved_model = torch.load(model_dir + model_folder + model_parameters + model_name, map_location=torch.device('cpu'))
        model.load_state_dict(saved_model)

        activations, rate_map, _, _ = compute_ratemaps(model, trajectory_generator, options, res=res, Ng=n_g)
            
        activations_plot[1, ii-n_seeds, :, :, :] = activations
        rate_map_population = [np.sum(rate_map, axis = 0)]
        
        
        score_60, score_90, _, _, _, _ = zip(
            *[scorer.get_scores(rm.reshape(res, res)) for rm in tqdm(rate_map)])
        score_60 = np.array(score_60)
        score_90 = np.array(score_90)
        
        grid_scores_60[1, ii-n_seeds, :] = score_60
        grid_scores_90[1, ii-n_seeds, :] = score_90

        counter = 0
        for rm in tqdm(rate_map):
            if score_60[counter] > grid_score_thresh:
                gs, go = scorer.get_spacing(rm.reshape(res, res))
            else:
                gs = np.nan
                go = np.nan
            grid_spacings_60[1, ii-n_seeds, counter] = gs 
            grid_orientations_60[1, ii-n_seeds, counter] = go * 180 / np.pi
            counter += 1
            
        
        counter = 0
        for rm in tqdm(rate_map):
            if score_90[counter] > grid_score_thresh:
                gs, go = scorer.get_spacing_square((rm.reshape(res, res)))
            else:
                gs = np.nan
                go = np.nan
            grid_spacings_90[1, ii-n_seeds, counter] = gs 
            grid_orientations_90[1, ii-n_seeds, counter] = go * 180 / np.pi
            counter += 1

        
        score_60_pop, score_90_pop, _, _, pop_sac, _ = zip(
            *[scorer.get_scores(rm.reshape(res, res)) for rm in tqdm(rate_map_population)])

        population_scores_60[1, ii-n_seeds] = score_60_pop[0]
        population_scores_90[1, ii-n_seeds] = score_90_pop[0]
        population_sacs[1, ii-n_seeds, :, :] = pop_sac[0]





# plotting functions from here


grid_scores_60_n = copy.deepcopy(grid_scores_60)
grid_scores_90_n = copy.deepcopy(grid_scores_90)


# Reporting mean grid scores
print('Mean grid score allo: ' + str(np.mean(grid_scores_60_n[0, :, :].flatten())))
print('Mean grid score ego: ' + str(np.mean(grid_scores_60_n[1, :, :].flatten())))
print('Mean square score allo: ' + str(np.mean(grid_scores_90_n[0, :, :].flatten())))
print('Mean square score ego: ' + str(np.mean(grid_scores_90_n[1, :, :].flatten())))


np.save(os.path.join(save_path, "grid_scores_60_epoch50.npy"), grid_scores_60)
np.save(os.path.join(save_path, "grid_scores_90_epoch50.npy"), grid_scores_90)


output_dir = os.path.join(save_path, "saved_arrays_epoch50")
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    f"grid_results_Ng_{n_g}_seeds_{n_seeds}_epoch50.npz"
)

np.savez_compressed(
    output_file,

    # Individual-cell grid scores
    grid_scores_60=grid_scores_60,
    grid_scores_90=grid_scores_90,

    # Grid orientations
    grid_orientations_60=grid_orientations_60,
    grid_orientations_90=grid_orientations_90,

    # Grid spacings
    grid_spacings_60=grid_spacings_60,
    grid_spacings_90=grid_spacings_90,

    # Population-level results
    population_scores_60=population_scores_60,
    population_scores_90=population_scores_90,
    population_sacs=population_sacs,

    # Activation maps
    activations_plot=activations_plot,

    # Copied/normalized arrays
    grid_scores_60_n=grid_scores_60_n,
    grid_scores_90_n=grid_scores_90_n,
    #score_60_gaus_noise_n=score_60_gaus_noise_n,
    #score_90_gaus_noise_n=score_90_gaus_noise_n,

    # Useful metadata
    n_seeds=n_seeds,
    n_g=n_g,
    res=res,
    grid_score_thresh=grid_score_thresh
)

print(f"Saved results to: {output_file}")

