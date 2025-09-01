#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import jax
from jax import numpy as jnp
from matplotlib import pyplot as plt
import pickle
from dnc.metrics import d_mah, d_iad, d_skew, d_ksd
from dnc.transform_merges import consensus, swiss, matsqrt
from dnc.plotting import kde_1d
experiment_dir = 'experiments/spike_slab_regression/'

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
        results.append([d_mah(samps[i], samples_exact[i]), d_iad(samps[i], samples_exact[i]), d_skew(samps[i], samples_exact[i]), d_ksd(samps[i], grad_fns[i])])
    results = jnp.array(results)
    results_avg = jnp.mean(results, axis=0)
    results_std = jnp.std(results, axis=0)
    print(method+' & '+' & '.join([str(jnp.round(results_avg[i],2))[:4]+' ('+str(jnp.round(results_std[i],2))[:4]+')' for i in range(4)])+' \\\\')
    return results
print("Method & d_MAH & d_IAD & d_skew & d_ksd")    
 
# cmc

cmc_samps = [consensus(shard_samples[i]) for i in range(len(seeds))]
results_cmc = print_results('Consensus', cmc_samps)


# swiss

shard_samples_swiss = [jnp.load(experiment_dir + f'data/shard_samples_swiss_seed{i}.npy') for i in seeds]
swiss_samps = [swiss(shard_samples_swiss[i]) for i in range(len(seeds))]
results_swiss = print_results('SwISS', swiss_samps)


# parametric gaussian
gauss_samps = []
for s in range(len(seeds)):
    shard_means = jnp.mean(shard_samples[s], axis=1)
    shard_vars_inv = [jnp.linalg.inv(jnp.cov(shard_samples[s][i], rowvar=False)) for i in range(M)]
    V = jnp.linalg.inv(sum(shard_vars_inv))
    scale_M = matsqrt(V)
    mu = V@( sum([shard_vars_inv[b]@shard_means[b] for b in range(M)]) )
    
    rng = jax.random.PRNGKey(10+seeds[s])
    gauss_samps.append(jax.random.normal(rng, (n_samp, dim))@scale_M + mu)
    
results_gauss = print_results('Gaussian', gauss_samps)

gauss_samps = []
for s in range(len(seeds)):
    shard_means = jnp.mean(shard_samples_swiss[s], axis=1)
    shard_vars_inv = [jnp.linalg.inv(jnp.cov(shard_samples_swiss[s][i], rowvar=False)) for i in range(M)]
    V = jnp.linalg.inv(sum(shard_vars_inv)/M)
    scale_M = matsqrt(V)
    mu = V@( 1/M * sum([shard_vars_inv[b]@shard_means[b] for b in range(M)]) )
    
    rng = jax.random.PRNGKey(10+seeds[s])
    gauss_samps.append(jax.random.normal(rng, (n_samp, dim))@scale_M + mu)
    
results_gauss = print_results('Gaussian', gauss_samps)

diff_samps = [jnp.load(experiment_dir + f'data/samples_diff_seed{seed}.npy') for seed in seeds]
diff_results = print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_diff_annealed.npy') for seed in seeds]
diff_results = print_results('Diffusion (annealed)', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diff_annealed.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

diff_samps = [jnp.load(experiment_dir + f'data/samples_diffbig_seed{seed}.npy') for seed in seeds]
diff_results = print_results('Diffusion bigger', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffbig.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

diff_samps = [jnp.load(experiment_dir + f'data/samples_diffavg_seed{seed}.npy') for seed in seeds]
diff_results = print_results('Diffusion (average)', diff_samps)
times = jnp.load(experiment_dir + f'data/times_diffavg.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

nap_samps = [jnp.load(experiment_dir + f'data/samples_nap_mcmc_seed{seed}.npy') for seed in seeds]
nap_results = print_results('NAP', nap_samps)
times = jnp.load(experiment_dir + f'data/times_nap_mcmc.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

nap_samps = [jnp.load(experiment_dir + f'data/samples_napavg_mcmc_seed{seed}.npy') for seed in seeds]
nap_results = print_results('NAP (average)', nap_samps)
times = jnp.load(experiment_dir + f'data/times_napavg_mcmc.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')





s = 0
fig = plt.figure()
for i in range(20):    
    plt.subplot(4,5,i+1)
    plotlim = [jnp.min(shard_samples[0][:,:,i]), jnp.max(shard_samples[0][:,:,i])]
    # kde_1d(samples_exact[0][:,i], plotlim)
    for j in range(M):
        kde_1d(shard_samples[0][j][:,i], plotlim, color='blue')
    plt.axvline(jnp.mean(samples_exact[0][:,i]), color='black')

    plt.axis('off')
plt.show()

fig = plt.figure()
for i in range(20):    
    plt.subplot(4,5,i+1)
    plotlim = [jnp.min(samples_exact[0][:,i]), jnp.max(samples_exact[0][:,i])]
    kde_1d(samples_exact[0][:,i], plotlim)
    for j in range(M):
        kde_1d(shard_samples_swiss[0][j][:,i], plotlim, color='blue')
    plt.axis('off')
plt.show()

fig = plt.figure()
for i in range(20):    
    plt.subplot(4,5,i+1)
    plotlim = [jnp.min(samples_exact[0][:,i]), jnp.max(samples_exact[0][:,i])]
    kde_1d(samples_exact[0][:,i], plotlim)
    kde_1d(cmc_samps[0][:,i], plotlim, color='green')
    plt.axis('off')
plt.show()

fig = plt.figure()
for i in range(20):    
    plt.subplot(4,5,i+1)
    plotlim = [jnp.min(samples_exact[0][:,i]), jnp.max(samples_exact[0][:,i])]
    kde_1d(samples_exact[0][:,i], plotlim)
    kde_1d(swiss_samps[0][:,i], plotlim, color='green')
    plt.axis('off')
plt.show()

fig = plt.figure()
for i in range(20):    
    plt.subplot(4,5,i+1)
    plotlim = [jnp.min(samples_exact[0][:,i]), jnp.max(samples_exact[0][:,i])]
    kde_1d(samples_exact[0][:,i], plotlim)
    kde_1d(diff_samps[0][:,i], plotlim, color='green')
    plt.axis('off')
plt.show()

fig = plt.figure()
for i in range(20):    
    plt.subplot(4,5,i+1)
    plotlim = [jnp.min(samples_exact[0][:,i]), jnp.max(samples_exact[0][:,i])]
    kde_1d(samples_exact[0][:,i], plotlim)
    kde_1d(nap_samps[0][:,i], plotlim, color='green')
    plt.axis('off')
plt.show()


# semiparam DE

semikde_samps = [jnp.load(experiment_dir + f'data/samples_semikde_seed{seed}.npy') for seed in seeds]
results_semikde = print_results('Semiparametric', semikde_samps)
times = jnp.load(experiment_dir + f'data/times_semikde.npy')
print('times: & &', f'{int(jnp.mean(times))}s')


# GP

gp_samps = [jnp.load(experiment_dir + f'data/samples_gp_seed{seed}.npy') for seed in seeds]
gp_results = print_results('Gaussian process', gp_samps)
times = jnp.load(experiment_dir + f'data/times_gp.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')


# NAP

nap_sir_samps = [jnp.load(experiment_dir + f'data/samples_nap_seed{seed}.npy') for seed in seeds]
print_results('NAP-SIR', nap_sir_samps)
times = jnp.load(experiment_dir + f'data/times_nap.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

nap_mcmc_samps = [jnp.load(experiment_dir + f'data/samples_nap_mcmc_seed{seed}.npy') for seed in seeds]
print_results('NAP-MCMC', nap_mcmc_samps)
times = jnp.load(experiment_dir + f'data/times_nap_mcmc.npy')
print('times: &', f'{int(times[0])}s', '&', f'{int(times[1])}s')

# diffusion

