#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import jax
from jax import numpy as jnp
import pickle
from dnc.metrics import d_mah, d_iad, d_ksd
from dnc.transform_merges import consensus, swiss, matsqrt



def print_results(method, samps):
    print(method, '&',str(jnp.round(d_mah(samps, samples_exact),2))[:4],'&',
          str(jnp.round(d_iad(samps, samples_exact),2))[:4],'&',
          str(jnp.round(d_ksd(samps, grad_fn),2))[:4],'\\\\')
    
experiment_dir = 'experiments/toy_logistic_regression/'
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)
print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")    

M=15
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')

diff_samps = jnp.load(experiment_dir + f'data/samples_diff_{M}shards.npy')
print_results('mcmc', diff_samps)

diff_samps = jnp.load(experiment_dir + f'data/samples_diff_annealed_{M}shards.npy')
print_results('amcmc', diff_samps)



experiment_dir = 'experiments/mixture_of_gaussians/'
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)
print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")    

samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')

diff_samps_mcmc = jnp.load(experiment_dir + f'data/samples_diff_mcmc.npy')
print_results('mcmc', diff_samps_mcmc)

diff_samps = jnp.load(experiment_dir + f'data/samples_diff.npy')
print_results('amcmc', diff_samps)

'''
from matplotlib import pyplot as plt
from dnc.plotting import *
plotlim = [-0.6, 0.6]
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
kde_contour_comparison(diff_samps_mcmc, samples_exact, plotlim, fig=axes[0])
axes[0].set_title('mcmc')
kde_contour_comparison(diff_samps, samples_exact, plotlim, fig=axes[1])
axes[1].set_title('amcmc')
fig.tight_layout()
plt.show()
'''


def print_results(method, samps):
    results = []
    for i in range(len(samps)):
        results.append([d_mah(samps[i], samples_exact), d_iad(samps[i], samples_exact), d_ksd(samps[i], grad_fn)])
    results = jnp.array(results)
    results_avg = jnp.mean(results, axis=0)
    results_std = jnp.std(results, axis=0)
    print(method+' & '+' & '.join([str(jnp.round(results_avg[i],2))[:4]+' ('+str(jnp.round(results_std[i],2))[:4]+')' for i in range(3)])+' \\\\')
    return results

shard_seeds = [i for i in range(10,15)]

experiment_dir = 'experiments/powerplant/'
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)

shard_samples = [jnp.load(experiment_dir + f'data/shard_samples_seed{i}_8shards.npy') for i in shard_seeds]
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
dim = samples_exact.shape[1] 
n_samp = shard_samples[0].shape[1]; M = shard_samples[0].shape[0]
print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")    


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diffcombined.npy') for seed in shard_seeds]
diff_results = print_results('mcmc', diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diffcombined.npy')
#print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diffcombined_annealed.npy') for seed in shard_seeds]
diff_results = print_results('amcmc', diff_samps)


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diffDSM.npy') for seed in shard_seeds]
diff_results = print_results('DSM mcmc', diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diffcombined.npy')
#print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diffDSM_annealed.npy') for seed in shard_seeds]
diff_results = print_results('amcmc', diff_samps)


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diffTSM.npy') for seed in shard_seeds]
diff_results = print_results('TSM mcmc', diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diffcombined.npy')
#print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diffTSM_annealed.npy') for seed in shard_seeds]
diff_results = print_results('amcmc', diff_samps)


experiment_dir = 'experiments/spambase/'
shard_seeds = [i for i in range(10,15)]
shard_samples = [jnp.load(experiment_dir + f'data/shard_samples_seed{i}.npy') for i in shard_seeds]
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
dim = samples_exact.shape[1]; n_samp = shard_samples[0].shape[1]; M = shard_samples[0].shape[0]
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)

print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diff.npy') for seed in shard_seeds]
diff_results = print_results('mcmc', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff.npy')
#print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diff_annealed.npy') for seed in shard_seeds]
diff_results = print_results('amcmc', diff_samps)
#print('times:',times)


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diffDSM.npy') for seed in shard_seeds]
diff_results = print_results('DSM mcmc', diff_samps)
#print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diffDSM_annealed.npy') for seed in shard_seeds]
diff_results = print_results('amcmc', diff_samps)


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diffTSM.npy') for seed in shard_seeds]
diff_results = print_results('TSM mcmc', diff_samps)


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diffTSM_annealed.npy') for seed in shard_seeds]
diff_results = print_results('amcmc', diff_samps)

experiment_dir = 'experiments/toy_logistic_regression_bigger/'
print(experiment_dir)
seeds = [i for i in range(5)]
samples_exact = [jnp.load(experiment_dir + f'data/samples_exact_seed{i}.npy') for i in seeds]
grad_fns = []
for seed in seeds:
    with open(experiment_dir + f'data/grad_fn_seed{seed}.pickle', 'rb') as f:
        grad_fn = pickle.load(f)
    grad_fns.append(jax.jit(grad_fn))

def print_results(method, samps):
    results = []
    for i in range(len(seeds)):
        results.append([d_mah(samps[i], samples_exact[i]), d_iad(samps[i], samples_exact[i]), d_ksd(samps[i], grad_fns[i])])
    results = jnp.array(results)
    results_avg = jnp.mean(results, axis=0)
    results_std = jnp.std(results, axis=0)
    print(method+' & '+' & '.join([str(jnp.round(results_avg[i],2))[:4]+' ('+str(jnp.round(results_std[i],2))[:4]+')' for i in range(3)])+' \\\\')
    return results
  
diff_samps = [jnp.load(experiment_dir + f'data/samples_diff_seed{seed}.npy') for seed in seeds]
diff_results = print_results('mcmc', diff_samps)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diff_annealed.npy') for seed in seeds]
diff_results = print_results('amcmc', diff_samps)
