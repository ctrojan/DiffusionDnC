#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import blackjax
from matplotlib import pyplot as plt
import jax.numpy as jnp
import jax
import tensorflow as tf
import time
import sys

from dnc.nap_merge import NAPModel, sample_NAP_SIR
from dnc.diffusion_merge import normalising_transform
from dnc.mcmc import sample_nuts
from dnc.plotting import fitted_energy_subposteriors, kde_contour, kde_1d, energy_contour_t

if len(sys.argv)>1 :
    formulation = sys.argv[1]  
else: 
    formulation = 'prod'  

if formulation == 'avg':
    method = 'napavg'
    samps = '_swiss'
else:
    method = 'nap'
    samps = ''


experiment_dir = 'experiments/spike_slab_regression/'
train_times = []
sample_times = []
sample_times_mcmc = []

seeds = [i for i in range(5)]

for seed in seeds:
    
    rng = jax.random.PRNGKey(seed+10)
    tf.random.set_seed(seed+10)
    
    shard_samples = jnp.load(experiment_dir + f'data/shard_samples{samps}_seed{seed}.npy')

    shard_samples = jnp.array(shard_samples) 
    dim = shard_samples.shape[-1]
    M = shard_samples.shape[0]
    
    shift, scale = normalising_transform(shard_samples)
    
    rng, init_rng = jax.random.split(rng,)
    init_rng = jax.random.split(init_rng, M)
    models = [NAPModel(2, 32, 2, dim, init_rng=init_rng[i]) for i in range(M)]
    for i in range(M):
        t=time.time()
        models[i].train((shard_samples[i]-shift[i])@scale[i], 100)
        train_times.append(time.time()-t)
        
    if method =='napavg':
        factor = 1/M
    else:
        factor = 1
    p_hat = [model.generate_log_prob_fn() for model in models]
    def p_prod(x): 
        return sum([ p_hat[i]((x-shift[i])@scale[i])[0] for i in range(M)]) * factor
    
    #### SIR
    burnin=10
    steps=10000 + burnin
    rng = jax.random.PRNGKey(20+seed)
    rng, sample_rng = jax.random.split(rng)
    t = time.time()
    samples_approx = sample_NAP_SIR(sample_rng, steps-burnin, models, shift, scale)
    sample_times.append(time.time() - t)
    
    jnp.save(experiment_dir + f'data/samples_{method}_seed{seed}.npy', samples_approx)  

    
    #
    rng = jax.random.PRNGKey(20+seed)
    rng, sample_rng = jax.random.split(rng)
    
    shard_vars_inv = [scale[i]@scale[i].transpose() for i in range(M)]
    V = jnp.linalg.inv(sum(shard_vars_inv))
    mu = V@( sum([shard_vars_inv[b]@shift[b] for b in range(M)]) )
    
    beta_init = mu.reshape((1,dim))
    t = time.time()
    samples_approx, info = sample_nuts(sample_rng, p_prod, 2e-2, beta_init, steps, burnin)
    sample_time = time.time() - t
    sample_times_mcmc.append(sample_time)
    jnp.save(experiment_dir + f'data/samples_{method}_mcmc_seed{seed}.npy', samples_approx)  
     
jnp.save(experiment_dir + f'data/times_{method}.npy', jnp.array([jnp.mean(jnp.array(train_times)),jnp.mean(jnp.array(sample_times))]))
jnp.save(experiment_dir + f'data/times_{method}_mcmc.npy', jnp.array([jnp.mean(jnp.array(train_times)),jnp.mean(jnp.array(sample_times_mcmc))]))
