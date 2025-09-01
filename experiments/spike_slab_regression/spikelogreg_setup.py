#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time, os, multiprocessing
import cloudpickle
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={}".format(
    multiprocessing.cpu_count()
)
import jax
import jax.numpy as jnp
import numpy as np
import cloudpickle
from dnc.mcmc import opt_adam, sample_nuts, sample_subposts, warmup_post
from dnc.plotting import kde_1d
experiment_dir = 'experiments/spike_slab_regression/'

s_spike = 0.1
s_slab = 5
gamma = 0.7

def predict(x,beta):
    return jax.nn.sigmoid(x @ beta.transpose())

@jax.vmap
def logprior(beta):
    return (jnp.sum(jnp.log(
            gamma*jax.scipy.stats.norm.pdf(beta, scale=s_spike)
            + (1-gamma)*jax.scipy.stats.norm.pdf(beta, scale=s_slab))
            ))

@jax.jit
def loglik(x, y, beta):
    p_hat = jnp.clip(jax.nn.sigmoid(x@beta.transpose()), 1e-7, 1-1e-7)
    return y.transpose()@jnp.log(p_hat) + (1-y.transpose())@jnp.log(1-p_hat)

@jax.jit
def logpost(x, y, beta, prior_scaling = 1., lik_scaling=1.):
    return prior_scaling*logprior(beta) + lik_scaling*loglik(x, y, beta)

def loss(beta, batch):
    return -logpost(batch[0],batch[1],beta).flatten()[0]

####

def generate_data_logistic(rng, M, beta_true, x):
    ds_size = x.shape[0]
    dim = x.shape[1] + 1
    x = jnp.concatenate((jnp.ones((ds_size,1)), x),axis=1)
    y = jax.random.bernoulli(rng, predict(x,beta_true))

    S = ds_size//M
    
    shards_x = jnp.array([ x[(i*S):((i+1)*S), ] for i in range(M)])
    shards_y = jnp.array([ y[(i*S):((i+1)*S), ] for i in range(M)])
    
    return shards_x, shards_y

seeds = [i for i in range(5)]

for seed in seeds:
    rng = jax.random.PRNGKey(seed)
    ds_size = 10000; dim = 100; M = 8
    
    rng, beta_rng = jax.random.split(rng, 2)
    a_rng, n_rng = jax.random.split(beta_rng)
    a = jax.random.bernoulli(a_rng, gamma, (dim-1,))
    beta_true = jnp.concatenate([jnp.array([-5]), (a*s_spike + (1-a)*s_slab)*jax.random.normal(n_rng, (dim-1,))]).reshape(1,dim)

    rng, sample_rng = jax.random.split(rng, 2)
    cov = np.identity(dim-1)
    x = jax.random.multivariate_normal(sample_rng, mean=jnp.zeros((dim-1,)), cov=cov, shape = (ds_size,))
    
    rng, sample_rng = jax.random.split(rng, 2)
    shards_x, shards_y = generate_data_logistic(sample_rng, M, beta_true, x)
    shards = [(shards_x[i], shards_y[i]) for i in range(M)]
    X = jnp.concatenate(shards_x)
    y = jnp.concatenate(shards_y)
    
    @jax.vmap
    @jax.grad
    def grad_fn(beta):
        return logpost(X, y, beta.reshape(1,len(beta))).flatten()[0]
    
    with open(experiment_dir + f'data/grad_fn_seed{seed}.pickle', 'wb') as f:
        cloudpickle.dump(grad_fn, f)
    
    print('Positive rate: ', jnp.sum(shards_y)/ds_size)
    print(jnp.sum(shards_y,axis=(1,2))*M/ds_size)
    
    steps = 50000
    warmup = 1000
    burnin = 0
    
    ###
    def p(beta):
        return logpost(X,y,beta).flatten()[0]
        
    
    rng = jax.random.PRNGKey(seed+1)
    beta_init = jnp.zeros_like(beta_true)
    beta_init = opt_adam(loss, (X,y), beta_init, epochs=100, lr=1e-2)

    rng, samp_rng = jax.random.split(rng)
    step = 2.5e-2
    t = time.time()
    samples_exact, a = sample_nuts(samp_rng, p, step, beta_init, steps=steps+burnin, burnin=burnin, warmup=warmup); print(a, time.time()-t)
    
    jnp.save(experiment_dir + f'data/samples_exact_seed{seed}.npy', samples_exact)
    
    
    ######################################################## shard inference

    
    rng = jax.random.PRNGKey(seed+2)
    beta_inits = jnp.zeros((M,1,dim))

    # running chains
    rng, sample_rng = jax.random.split(rng)
    shard_keys = jax.random.split(sample_rng, M)
    n_samp = steps + burnin
    
    rng, warmup_rng = jax.random.split(rng)
    startpoints = []
    step_sizes = []
    inv_mass_matrices = []
    for i in range(M):
        beta_init = opt_adam(loss, shards[i], beta_inits[i], epochs=100, lr=1e-2)
        startpt, params = warmup_post(warmup_rng, shards_x[i], shards_y[i], beta_inits[i], 5e-2, logpost, 1/M , 1., warmup)
        startpoints.append(startpt)
        step_sizes.append(params['step_size'])
        inv_mass_matrices.append(params['inverse_mass_matrix'])
    beta_inits = jnp.array(startpoints)
    step_sizes = jnp.array(step_sizes)
    inv_mass_matrices = jnp.array(inv_mass_matrices)
    
    # paralellise over available cores
    C = len(jax.devices())
    shards_x_split = jnp.split(shards_x, jnp.ceil(M/C))
    shards_y_split = jnp.split(shards_y, jnp.ceil(M/C))
    beta_inits = jnp.split(beta_inits, jnp.ceil(M/C))
    step_sizes = jnp.split(step_sizes, jnp.ceil(M/C))
    shard_keys = jnp.split(shard_keys, jnp.ceil(M/C))     
    inv_mass_matrices = jnp.split(inv_mass_matrices, jnp.ceil(M/C))  
    shard_samples = []
    logpost_evals = []
    gradlogpost_evals = []
    for i in range(int(jnp.ceil(M/C))):
        t = time.time()
        shard_samples_i, logpost_evals_i, gradlogpost_evals_i, info = sample_subposts(shard_keys[i], shards_x_split[i], shards_y_split[i], beta_inits[i], step_sizes[i], inv_mass_matrices[i], logpost, 1/M , 1., n_samp, burnin, 1)
        print(info)
        print(time.time()-t)
        
        shard_samples.append(shard_samples_i)
        logpost_evals.append(logpost_evals_i)
        gradlogpost_evals.append(gradlogpost_evals_i)
        
           
    shard_samples = jnp.array(jnp.concatenate(shard_samples))   
    logpost_evals = jnp.array(jnp.concatenate(logpost_evals))   
    gradlogpost_evals = jnp.array(jnp.concatenate(gradlogpost_evals))   
        
    jnp.save(experiment_dir + f'data/shard_samples_seed{seed}.npy', shard_samples)   
    jnp.save(experiment_dir + f'data/shard_logpost_evals_seed{seed}.npy', logpost_evals)       
    jnp.save(experiment_dir + f'data/shard_gradlogpost_evals_seed{seed}.npy', gradlogpost_evals)   
        
    
    ################################## swiss
    rng = jax.random.PRNGKey(seed+2)
    beta_inits = jnp.zeros((M,1,dim))

    # running chains
    rng, sample_rng = jax.random.split(rng)
    shard_keys = jax.random.split(sample_rng, M)
    burnin = 100
    n_samp = steps + burnin
    
    rng, warmup_rng = jax.random.split(rng)
    startpoints = []
    step_sizes = []
    inv_mass_matrices = []
    for i in range(M):
        beta_init = opt_adam(loss, shards[i], beta_inits[i], epochs=100, lr=1e-2)
        startpt, params = warmup_post(warmup_rng, shards_x[i], shards_y[i], beta_inits[i], 5e-2, logpost, 1., M, warmup)
        startpoints.append(startpt)
        step_sizes.append(params['step_size'])
        inv_mass_matrices.append(params['inverse_mass_matrix'])
    beta_inits = jnp.array(startpoints)
    step_sizes = jnp.array(step_sizes)
    inv_mass_matrices = jnp.array(inv_mass_matrices)
    
    # paralellise over available cores
    C = len(jax.devices())
    beta_inits = jnp.split(beta_inits, jnp.ceil(M/C))
    step_sizes = jnp.split(step_sizes, jnp.ceil(M/C))
    shard_keys = jnp.split(shard_keys, jnp.ceil(M/C))     
    inv_mass_matrices = jnp.split(inv_mass_matrices, jnp.ceil(M/C))  
    shard_samples = []
    logpost_evals = []
    gradlogpost_evals = []
    for i in range(int(jnp.ceil(M/C))):
        t = time.time()
        shard_samples_i, logpost_evals_i, gradlogpost_evals_i, info = sample_subposts(shard_keys[i], shards_x_split[i], shards_y_split[i], beta_inits[i], step_sizes[i], inv_mass_matrices[i], logpost, 1. , M, n_samp, burnin, 1)
        print(info)
        print(time.time()-t)
        
        shard_samples.append(shard_samples_i)
        logpost_evals.append(logpost_evals_i)
        gradlogpost_evals.append(gradlogpost_evals_i)
        
           
    shard_samples = jnp.array(jnp.concatenate(shard_samples))   
    logpost_evals = jnp.array(jnp.concatenate(logpost_evals))   
    gradlogpost_evals = jnp.array(jnp.concatenate(gradlogpost_evals)) 

        
    jnp.save(experiment_dir + f'data/shard_samples_swiss_seed{seed}.npy', shard_samples)   
    jnp.save(experiment_dir + f'data/shard_logpost_evals_swiss_seed{seed}.npy', logpost_evals)       
    jnp.save(experiment_dir + f'data/shard_gradlogpost_evals_swiss_seed{seed}.npy', gradlogpost_evals)   
               
