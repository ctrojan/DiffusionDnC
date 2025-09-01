#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import jax
from jax import numpy as jnp
import pickle
from dnc.metrics import d_mah, d_iad, d_ksd
from dnc.transform_merges import consensus, swiss, matsqrt

experiment_dir = 'experiments/toy_logistic_regression/'
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)

def print_results(method, samps):
    print(method, '&',str(jnp.round(d_mah(samps, samples_exact),2))[:4],'&',
          str(jnp.round(d_iad(samps, samples_exact),2))[:4],'&',
          str(jnp.round(d_ksd(samps, grad_fn),2))[:4],'\\\\')

plotlim = [-3.5,-1.5]; M=15
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
shard_samples = jnp.load(experiment_dir + f'data/{M}shards_samples.npy')
dim = samples_exact.shape[1]; n_samp = shard_samples.shape[1]

print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")

diff_samps = jnp.load(experiment_dir + f'data/samples_diff_{M}shards.npy')
print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff_{M}shards.npy')
print('times:',times)

diff_samps = jnp.load(experiment_dir + f'data/samples_diffDSM_{M}shards.npy')
print_results('Diffusion DSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffDSM_{M}shards.npy')
print('times:',times)

diff_samps = jnp.load(experiment_dir + f'data/samples_diffTSM_{M}shards.npy')
print_results('Diffusion TSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffTSM_{M}shards.npy')
print('times:',times)

samps = jnp.load(experiment_dir + f'data/samples_esm_{M}shards.npy')
times = jnp.load(experiment_dir + f'data/times_esm_{M}shards.npy')
print_results('ESM', samps)
print('times:',times)
    
experiment_dir = 'experiments/mixture_of_gaussians/'
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)

plotlim = [-0.6, 0.6]
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
shard_samples = jnp.load(experiment_dir + 'data/shard_samples.npy')
dim = samples_exact.shape[1]; n_samp = shard_samples.shape[1]; M = shard_samples.shape[0]
print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")

diff_samps = jnp.load(experiment_dir + f'data/samples_diff.npy')
print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff.npy')
print('times:',times)

diff_samps = jnp.load(experiment_dir + f'data/samples_diffDSM.npy')
print_results('Diffusion DSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffDSM.npy')
print('times:',times)

diff_samps = jnp.load(experiment_dir + f'data/samples_diffTSM.npy')
print_results('Diffusion TSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffTSM.npy')
print('times:',times)

samps = jnp.load(experiment_dir + f'data/samples_esm.npy')
print_results('ESM', samps)
times = jnp.load(experiment_dir + f'data/times_esm.npy')
print('times:',times)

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


method = 'combined'
diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diff{method}.npy') for seed in shard_seeds]
diff_results = print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diff{method}.npy')
print('times:',times)

method = 'DSM'
diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diff{method}.npy') for seed in shard_seeds]
diff_results = print_results('Diffusion'+method, diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diff{method}.npy')
print('times:',times)

method = 'TSM'
diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diff{method}.npy') for seed in shard_seeds]
diff_results = print_results('Diffusion'+method, diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diff{method}.npy')
print('times:',times)

method = 'esm'
samps = [jnp.load(experiment_dir + f'data/samples_{method}_seed{seed}.npy') for seed in shard_seeds]
results = print_results('ESM', samps)
times = jnp.load(experiment_dir + f'data/times_esm.npy')
print('times:',times)


experiment_dir = 'experiments/spambase/'
with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)

shard_seeds = [i for i in range(10,15)]
shard_samples = [jnp.load(experiment_dir + f'data/shard_samples_seed{i}.npy') for i in shard_seeds]
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
dim = samples_exact.shape[1]; n_samp = shard_samples[0].shape[1]; M = shard_samples[0].shape[0]
print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")


diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diff.npy') for seed in shard_seeds]
diff_results = print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff.npy')
print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diffDSM.npy') for seed in shard_seeds]
diff_results = print_results('Diffusion DSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffDSM.npy')
print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diffTSM.npy') for seed in shard_seeds]
results = print_results('Diffusion TSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffTSM.npy')
print('times:',times)

samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_esm.npy') for seed in shard_seeds]
diff_results = print_results('ESM', samps)
times = jnp.load(experiment_dir + f'data/times_esm.npy')
print('times:',times)


experiment_dir = 'experiments/toy_logistic_regression_bigger/'
seeds = [i for i in range(5)]
shard_samples = [jnp.load(experiment_dir + f'data/shard_samples_seed{i}.npy') for i in seeds]
samples_exact = [jnp.load(experiment_dir + f'data/samples_exact_seed{i}.npy') for i in seeds]
dim = samples_exact[0].shape[1]; n_samp = shard_samples[0].shape[1]; M = shard_samples[0].shape[0]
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

print(experiment_dir)
print("Method & d_MAH & d_IAD & d_ksd")

diff_samps = [jnp.load(experiment_dir + f'data/samples_diff_seed{seed}.npy') for seed in seeds]
diff_results = print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff.npy')
print('times:',times)


diff_samps = [jnp.load(experiment_dir + f'data/samples_diffDSM_seed{seed}.npy') for seed in seeds]
diff_results = print_results('Diffusion DSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffDSM.npy')
print('times:',times)

diff_samps = [jnp.load(experiment_dir + f'data/samples_diffTSM_seed{seed}.npy') for seed in seeds]
diff_results = print_results('Diffusion TSM', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffTSM.npy')
print('times:',times)

samps = [jnp.load(experiment_dir + f'data/samples_esm_seed{seed}.npy') for seed in seeds]
results = print_results('ESM', samps)
times = jnp.load(experiment_dir + f'data/times_esm.npy')
print('times:',times)

