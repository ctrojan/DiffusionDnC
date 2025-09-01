#!/usr/bin/bash

if [[ "$1" == "toylogreg" ]] || [[ "$1" == "all" ]]; then
	echo "Toy logistic regression"
	python3 ./experiments/toy_logistic_regression/toylogreg_setup.py
	python3 ./experiments/toy_logistic_regression/toylogreg_diffusion.py
	python3 ./experiments/toy_logistic_regression/toylogreg_gp.py
	python3 ./experiments/toy_logistic_regression/toylogreg_nap.py
	Rscript ./experiments/toy_logistic_regression/toylogreg_semikde.R
	python3 ./experiments/toy_logistic_regression/toylogreg_comparison.py	
fi

if [[ "$1" == "mog" ]] || [[ "$1" == "all" ]]; then
	echo "Mixture of Gaussians"
	python3 ./experiments/mixture_of_gaussians/mog_setup.py
	python3 ./experiments/mixture_of_gaussians/mog_diffusion.py
	python3 ./experiments/mixture_of_gaussians/mog_gp.py
	python3 ./experiments/mixture_of_gaussians/mog_nap.py
	Rscript ./experiments/mixture_of_gaussians/mog_semikde.R
	python3 ./experiments/mixture_of_gaussians/mog_comparison.py	
fi

if [[ "$1" == "powerplant" ]] || [[ "$1" == "all" ]]; then
	echo "Combined cycle power plant"
	python3 ./experiments/powerplant/powerplant_setup.py
	python3 ./experiments/powerplant/powerplant_diffusion.py
	python3 ./experiments/powerplant/powerplant_gp.py
	python3 ./experiments/powerplant/powerplant_nap.py
	Rscript ./experiments/powerplant/powerplant_semikde.R
	python3 ./experiments/powerplant/powerplant_comparison.py	
fi

if [[ "$1" == "spambase" ]] || [[ "$1" == "all" ]]; then
	echo "Spambase"
	python3 ./experiments/spambase/spambase_setup.py
	python3 ./experiments/spambase/spambase_diffusion.py
	python3 ./experiments/spambase/spambase_gp.py
	python3 ./experiments/spambase/spambase_nap.py
	Rscript ./experiments/spambase/spambase_semikde.R
	python3 ./experiments/spambase/spambase_comparison.py	
fi

if [[ "$1" == "bigtoylogreg" ]] || [[ "$1" == "all" ]]; then
	echo "Higher dimensional logistic regression"
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_setup.py
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_diffusion.py
	Rscript ./experiments/toy_logistic_regression_bigger/bigtoylogreg_semikde.R
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_gp.py
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_nap.py
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_comparison.py
fi

if [[ "$1" == "ablation" ]] || [[ "$1" == "all" ]]; then
	echo "Score matching ablation"
	python3 ./experiments/toy_logistic_regression/toylogreg_diffusionTSM.py
	python3 ./experiments/toy_logistic_regression/toylogreg_diffusionDSM.py
	python3 ./experiments/mixture_of_gaussians/mog_diffusionTSM.py
	python3 ./experiments/mixture_of_gaussians/mog_diffusionDSM.py
	python3 ./experiments/powerplant/powerplant_diffusionTSM.py
	python3 ./experiments/powerplant/powerplant_diffusionDSM.py
	python3 ./experiments/spambase/spambase_diffusionTSM.py
	python3 ./experiments/spambase/spambase_diffusionDSM.py
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_diffusionTSM.py
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_diffusionDSM.py	
	python3 ./experiments/toy_logistic_regression/toylogreg_esm.py
	python3 ./experiments/mixture_of_gaussians/mog_esm.py
	python3 ./experiments/powerplant/powerplant_esm.py
	python3 ./experiments/spambase/spambase_esm.py
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_esm.py
	python3 ./experiments/training_ablation.py
	
fi

if [[ "$1" == "spikelogreg" ]] || [[ "$1" == "all" ]]; then
	echo "Spike and slab logistic regression"
	python3 ./experiments/spike_slab_regression/spikelogreg_setup.py
	python3 ./experiments/spike_slab_regression/spikelogreg_diffusion.py
	python3 ./experiments/spike_slab_regression/spikelogreg_diffusion.py 'avg'
	python3 ./experiments/spike_slab_regression/spikelogreg_diffusion.py 'prod' 'big'
	Rscript ./experiments/spike_slab_regression/spikelogreg_semikde.R
	python3 ./experiments/spike_slab_regression/spikelogreg_gp.py
	python3 ./experiments/spike_slab_regression/spikelogreg_nap.py
	python3 ./experiments/spike_slab_regression/spikelogreg_nap.py 'avg'
	python3 ./experiments/spike_slab_regression/spikelogreg_comparison.py
fi

if [[ "$1" == "results" ]] || [[ "$1" == "all" ]]; then
	echo "Toy logistic regression"
	python3 ./experiments/toy_logistic_regression/toylogreg_comparison.py
	echo "Mixture of Gaussians"
	python3 ./experiments/mixture_of_gaussians/mog_comparison.py	
	echo "Combined cycle power plant"
	python3 ./experiments/powerplant/powerplant_comparison.py
	echo "Spambase"
	python3 ./experiments/spambase/spambase_comparison.py
	echo "Higher dimensional logistic regression"
	python3 ./experiments/toy_logistic_regression_bigger/bigtoylogreg_comparison.py
	echo "Score matching ablation"
	python3 ./experiments/training_ablation.py
	echo "Sampling ablation"
	python3 ./experiments/diff_sampling_comparison.py
	echo "Spike and slab logistic regression"	
	python3 ./experiments/spike_slab_regression/spikelogreg_comparison.py
fi
