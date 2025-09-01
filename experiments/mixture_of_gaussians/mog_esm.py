#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import jax
import jax.numpy as jnp
import numpy as np
import time
import tensorflow as tf

from dnc.mcmc import sample_nuts
from dnc.transform_merges import matsqrt
from dnc.neural_merge import EBModel
from dnc.diffusion_merge import normalising_transform
tf.random.set_seed(1)
rng = jax.random.PRNGKey(1)

experiment_dir = 'experiments/mixture_of_gaussians/'
method = 'esm'

samples_exact = jnp.load(experiment_dir + 'data/samples_exact.npy')
shard_samples = jnp.load(experiment_dir + 'data/shard_samples.npy')
shard_evals = jnp.load(experiment_dir + f'data/shard_gradlogpost_evals.npy')


dim = shard_samples.shape[-1]; M = shard_samples.shape[0]
shift, scale = normalising_transform(shard_samples)

rng, init_rng = jax.random.split(rng,)
init_rng = jax.random.split(init_rng, M)
models = [EBModel(1, 32, dim, 1e-3, init_rng[i]) for i in range(M)]
train_times = []
for i in range(M):
    t = time.time()
    models[i].train_MSE((shard_samples[i]-shift[i])@scale[i], shard_evals[i], 500)
    train_times.append(time.time()-t)
train_times = jnp.array(train_times) 


# MCMC
rng = jax.random.PRNGKey(2)

shard_means = jnp.mean(shard_samples, axis=1)
shard_vars_inv = [jnp.linalg.inv(jnp.cov(shard_samples[i], rowvar=False)) for i in range(M)]
V = jnp.linalg.inv(sum(shard_vars_inv))
mu = V@( sum([shard_vars_inv[b]@shard_means[b] for b in range(M)]) )
scale_M = matsqrt(V) 

@jax.jit
def p(x): return sum([models[i].potential.apply(
    models[i].params, (x-shift[i])@scale[i]) for i in range(M)])[0]

burnin=10; steps=1000+burnin
samples = np.zeros((10000,3))
sample_ts = []
for i in range(10):
    rng, sample_rng = jax.random.split(rng)
    sample_rng, init_rng = jax.random.split(sample_rng)
    keys = jax.random.split(sample_rng, steps)
    
    beta_init = jax.random.normal(init_rng,(1,dim))@scale_M + mu

    t = time.time()
    samples_approx, info = sample_nuts(sample_rng, p, .02, beta_init, steps, burnin)
    sample_ts.append(time.time()-t)

    samples[(i*1000):((i+1)*1000),:] = samples_approx

sample_ts = jnp.array(sample_ts)

samples_approx = samples
jnp.save(experiment_dir + f'data/samples_{method}.npy', samples_approx)  
jnp.save(experiment_dir + f'data/times_{method}.npy', jnp.array([jnp.mean(train_times),jnp.sum(sample_ts)]))
