#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import jax
import jax.numpy as jnp
import tensorflow as tf
import time

from dnc.diffusion_merge import normalising_transform
from dnc.nap_merge import NAPModel, sample_NAP_SIR
from dnc.mcmc import sample_nuts
experiment_dir = 'experiments/spambase/'

method = 'nap'

shard_seeds = [i for i in range(10,15)]

train_times = []
sample_times = []
sample_times_mcmc = []

####
for shard_seed in shard_seeds:
    rng = jax.random.PRNGKey(10+shard_seed)
    tf.random.set_seed(10+shard_seed)

    shard_samples = jnp.load(experiment_dir + f'data/shard_samples_seed{shard_seed}.npy')
    
    dim = shard_samples.shape[-1]; M = shard_samples.shape[0]

    
    shard_means = jnp.mean(shard_samples, axis=1)
    shard_vars_inv = [jnp.linalg.inv(jnp.cov(shard_samples[i], rowvar=False)) for i in range(M)]
    V = jnp.linalg.inv(sum(shard_vars_inv))
    mu = V@( sum([shard_vars_inv[b]@shard_means[b] for b in range(M)]) )

    shift, scale = normalising_transform(shard_samples)
    # shift, scale = None, None
    
    rng, init_rng = jax.random.split(rng,)
    init_rng = jax.random.split(init_rng, M)
    models = [NAPModel(2, 32, 2, dim, init_rng=init_rng[i]) for i in range(M)]
    for i in range(M):
        t=time.time()
        models[i].train((shard_samples[i]-shift[i])@scale[i], 100)
        # models[i].train(shard_samples[i], 100)
        train_times.append(time.time()-t)

    #    
    
    burnin=10
    steps=10000 + burnin
    rng = jax.random.PRNGKey(20+shard_seed)
    rng, sample_rng = jax.random.split(rng)
    t = time.time()
    samples_approx = sample_NAP_SIR(sample_rng, steps-burnin, models, shift, scale)
    sample_times.append(time.time() - t)
    
    jnp.save(experiment_dir + f'data/samples_seed{shard_seed}_{method}.npy', samples_approx)

    
    #
    rng = jax.random.PRNGKey(20+shard_seed)
    p_hat = [model.generate_log_prob_fn() for model in models]
    def p_prod(x): 
        # return sum([ p_hat[i](x)[0] for i in range(M)])
        return sum([ p_hat[i]((x-shift[i])@scale[i])[0] for i in range(M)])
    
    beta_init = mu.reshape((1,dim))
    shape = (steps, dim)
    rng, sample_rng = jax.random.split(rng)
    inv_mass_matrix = V # this helps reduce number of leapfrog steps required

    t = time.time()
    samples_approx, info = sample_nuts(sample_rng, p_prod, 5e-2, beta_init, steps, burnin, inv_mass_matrix=inv_mass_matrix) #5e-1
    sample_times_mcmc.append(time.time() - t)
    print(jnp.mean(info), time.time()-t)

    jnp.save(experiment_dir + f'data/samples_seed{shard_seed}_{method}_mcmc.npy', samples_approx)

train_times = jnp.array(train_times)
sample_times = jnp.array(sample_times)
sample_times_mcmc = jnp.array(sample_times_mcmc)

jnp.save(experiment_dir + f'data/times_{method}.npy', jnp.array([jnp.mean(train_times),jnp.mean(sample_times)]))
jnp.save(experiment_dir + f'data/times_{method}_mcmc.npy', jnp.array([jnp.mean(train_times),jnp.mean(sample_times_mcmc)]))
