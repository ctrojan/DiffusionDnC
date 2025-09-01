#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import jax
from jax import numpy as jnp
import pickle
from dnc.metrics import d_mah, d_iad, d_skew, d_ksd
from dnc.transform_merges import consensus, swiss, matsqrt
experiment_dir = 'experiments/powerplant/'

M=8

shard_seeds = [i for i in range(10,15)]
shard_samples = [jnp.load(experiment_dir + f'data/shard_samples_seed{i}_{M}shards.npy') for i in shard_seeds]
samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
dim = samples_exact.shape[1] 
n_samp = shard_samples[0].shape[1]; M = shard_samples[0].shape[0]

with open(experiment_dir + 'data/grad_fn.pickle', 'rb') as f:
    grad_fn = pickle.load(f)
grad_fn = jax.jit(grad_fn)

def print_results(method, samps):
    results = []
    for i in range(len(samps)):
        results.append([d_mah(samps[i], samples_exact), d_iad(samps[i], samples_exact), d_skew(samps[i], samples_exact), d_ksd(samps[i], grad_fn)])
    results = jnp.array(results)
    results_avg = jnp.mean(results, axis=0)
    results_std = jnp.std(results, axis=0)
    print(method+' & '+' & '.join([str(jnp.round(results_avg[i],2))[:4]+' ('+str(jnp.round(results_std[i],2))[:4]+')' for i in range(4)])+' \\\\')
    return results
    
print("Method & d_MAH & d_IAD & d_skew & d_ksd")  
    
# cmc

cmc_samps = [consensus(shard_samples[i]) for i in range(len(shard_seeds))]
results_cmc = print_results('Consensus', cmc_samps)


# swiss

shard_samples_swiss = [jnp.load(experiment_dir + f'data/shard_samples_swiss_seed{i}_{M}shards.npy') for i in shard_seeds]
swiss_samps = [swiss(shard_samples_swiss[i]) for i in range(len(shard_seeds))]
results_swiss = print_results('SwISS', swiss_samps)

'''
sigmas=6
d = min(10,dim)
for j in range(0,d):
    plt.subplot(d//3+1,3,j+1)
    lower_endpt = jnp.mean(samples_exact[:,j]) - sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    upper_endpt = jnp.mean(samples_exact[:,j]) + sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    plotlim_x = [lower_endpt, upper_endpt]
    for i in range(1):        
        kde_1d(shard_samples_swiss[s][i,:,j], plotlim_x, color='blue')
    kde_1d(samples_exact[:,j], plotlim_x, color='black')        
    # kde_1d(swiss_samps[s][:,j], plotlim_x, color='green')
plt.title('swiss')
plt.show()
'''   
  
# parametric gaussian
gauss_samps = []
for s in range(len(shard_seeds)):
    shard_means = jnp.mean(shard_samples[s], axis=1)
    shard_vars_inv = [jnp.linalg.inv(jnp.cov(shard_samples[s][i], rowvar=False)) for i in range(M)]
    V = jnp.linalg.inv(sum(shard_vars_inv))
    scale_M = matsqrt(V)
    mu = V@( sum([shard_vars_inv[b]@shard_means[b] for b in range(M)]) )
    
    rng = jax.random.PRNGKey(10+shard_seeds[s])
    gauss_samps.append(jax.random.normal(rng, (n_samp, dim))@scale_M + mu)
    
results_gauss = print_results('Gaussian', gauss_samps)
'''
sigmas=6
for j in range(0,d):
    plt.subplot(d//3+1,3,j+1)
    lower_endpt = jnp.mean(samples_exact[:,j]) - sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    upper_endpt = jnp.mean(samples_exact[:,j]) + sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    plotlim_x = [lower_endpt, upper_endpt]
    for i in range(M):        
        kde_1d(shard_samples[s][i,:,j], plotlim_x, color='blue')
    kde_1d(samples_exact[:,j], plotlim_x, color='black')        
    kde_1d(gauss_samps[s][:,j], plotlim_x, color='green')
plt.title('gauss')
plt.show()
'''

# semiparam DE

semikde_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_semikde.npy') for seed in shard_seeds]
results_semikde = print_results('Semiparametric', semikde_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_semikde.npy')
print('time:',jnp.mean(times))


# GP

gp_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_gp.npy') for seed in shard_seeds]
gp_results = print_results('Gaussian process', gp_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_gp.npy')
print('times:',times)

# NAP
nap_sir_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_nap.npy') for seed in shard_seeds]
print_results('NAP-SIR', nap_sir_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_nap.npy')
print('times:',times)

nap_mcmc_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_nap_mcmc.npy') for seed in shard_seeds]
nap_results = print_results('NAP-MCMC', nap_mcmc_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_nap_mcmc.npy')
print('times:',times)

'''
sigmas=6
for j in range(0,d):
    plt.subplot(d//3+1,3,j+1)
    lower_endpt = jnp.mean(samples_exact[:,j]) - sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    upper_endpt = jnp.mean(samples_exact[:,j]) + sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    plotlim_x = [lower_endpt, upper_endpt]
    for i in range(M):        
        kde_1d(shard_samples[s][i,:,j], plotlim_x, color='blue')
    kde_1d(samples_exact[:,j], plotlim_x, color='black')        
    kde_1d(nap_mcmc_samps[s][:,j], plotlim_x, color='green')
plt.title('nap')
plt.show()
'''

# diffusion

method = 'combined'
diff_samps = [jnp.load(experiment_dir + f'data/samples_seed{seed}_{M}shards_diff{method}.npy') for seed in shard_seeds]
diff_results = print_results('Diffusion', diff_samps)
times = jnp.load(experiment_dir + f'data/times_{M}shards_diff{method}.npy')
print('times:',times)

'''
sigmas=6
for j in range(0,d):
    plt.subplot(d//3+1,3,j+1)
    lower_endpt = jnp.mean(samples_exact[:,j]) - sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    upper_endpt = jnp.mean(samples_exact[:,j]) + sigmas*jnp.sqrt(jnp.var(samples_exact[:,j]))
    plotlim_x = [lower_endpt, upper_endpt]
    for i in range(M):        
        kde_1d(shard_samples[s][i,:,j], plotlim_x, color='blue')
    kde_1d(samples_exact[:,j], plotlim_x, color='black')        
    kde_1d(diff_samps[s][:,j], plotlim_x, color='green')
plt.title('diff')
plt.show()
'''
