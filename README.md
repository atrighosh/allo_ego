# allo_ego

Run main
to train the models (Allocentric or AlloNet and Egocentric or EgoNet) for 10 runs each. The trajectory generator files for them differ, everything else is the same for both (ex: place_cellls, utils, visualize, trainer, ... model and model_allocentric are the same file - just different names).
The score storer file evaluates the hexagonal and square gridness scores and stores the stores in a location of your choice (save_dir). The scripts might have additional functions not currently reported in the paper - please ignore those at this stage.
