#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time, os, multiprocessing
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={}".format(
    multiprocessing.cpu_count()
)
import ucimlrepo
import cloudpickle
import jax
import jax.numpy as jnp
from dnc.mcmc import opt_adam, sample_nuts, warmup_post, sample_subposts

experiment_dir = 'experiments/spambase/'

spamdb = ucimlrepo.fetch_ucirepo(id=94)

X = jnp.array(spamdb.data.features)[:-1, :]
y = jnp.array(spamdb.data.targets)[:-1,:]

ds_size = X.shape[0]
X = jnp.concatenate((jnp.ones((ds_size,1)), X),axis=1)
dim = X.shape[1]

def predict(x,beta):
    return jax.nn.sigmoid(x @ beta.transpose())

@jax.vmap
def logprior(beta):
    return - (beta@beta.transpose())/10

@jax.jit
def loglik(x, y, beta):
    p_hat = jnp.clip(jax.nn.sigmoid(x@beta.transpose()), 1e-7, 1-1e-7)
    return y.transpose()@jnp.log(p_hat) + (1-y.transpose())@jnp.log(1-p_hat)

@jax.jit
def logpost(x, y, beta, prior_scaling = 1., lik_scaling=1.):
    return prior_scaling*logprior(beta) + lik_scaling*loglik(x, y, beta)

def loss(beta, batch):
    return -logpost(batch[0],batch[1],beta).flatten()[0]

def p(beta):
    return logpost(X,y,beta).flatten()[0]
  
@jax.vmap
@jax.grad
def grad_fn(beta):
    return logpost(X, y, beta.reshape(1,len(beta))).flatten()[0]

with open(experiment_dir + f'data/grad_fn.pickle', 'wb') as f:
    cloudpickle.dump(grad_fn, f)  

rng = jax.random.PRNGKey(2024)
beta_init = jax.random.normal(rng, (1,dim))*jnp.sqrt(5)
beta_init = opt_adam(loss, (X,y), beta_init, epochs=100, lr=1e-2)

rng, samp_rng = jax.random.split(rng)
t = time.time()
samples_exact, a = sample_nuts(samp_rng, p, 1.5e-4, beta_init, steps=50000, warmup=1000)
print(a, time.time()-t)

jnp.save(experiment_dir + 'data/samples_exact.npy', samples_exact)


######################################################## shard inference
shard_seeds = [i for i in range(10,15)]
M = 4


for shard_seed in shard_seeds:
    print('\n', shard_seed)
    rng = jax.random.PRNGKey(shard_seed)
    
    rng, perm_rng = jax.random.split(rng)
    perm_idx = jax.random.permutation(perm_rng, jnp.array([i for i in range(ds_size)]))
    X_perm = X[perm_idx, :]
    y_perm = y[perm_idx, :]
    
    shards_x = jnp.array(jnp.split(X_perm, M))
    shards_y = jnp.array(jnp.split(y_perm,M))
    shards = [(shards_x[i], shards_y[i]) for i in range(M)]
    
    
    # tuning
    warmup = 1000
    rng, warmup_rng = jax.random.split(rng)
    startpoints = []
    step_sizes = []
    inv_mass_matrices = []
    beta_inits = jax.random.normal(rng, (M,dim))*jnp.sqrt(5)
    beta_inits = jnp.split(beta_inits, M)
    for i in range(M):
        beta_init = opt_adam(loss, shards[i], beta_inits[i], epochs=100, lr=1e-2)
        startpt, params = warmup_post(warmup_rng, shards_x[i], shards_y[i], beta_init, 5e-4, logpost, 1/M , 1., warmup)
        startpoints.append(startpt)
        step_sizes.append(params['step_size'])
        inv_mass_matrices.append(params['inverse_mass_matrix'])
    beta_inits = jnp.array(startpoints)
    step_sizes = jnp.array(step_sizes)
    inv_mass_matrices = jnp.array(inv_mass_matrices)
    
    
    # running chains
    rng, sample_rng = jax.random.split(rng)
    shard_keys = jax.random.split(sample_rng, M)
    burnin = 0
    n_samp = 50000 + burnin
    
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
        
        
    jnp.save(experiment_dir + f'data/shard_samples_seed{shard_seed}.npy', shard_samples)   
    jnp.save(experiment_dir + f'data/shard_logpost_evals_seed{shard_seed}.npy', logpost_evals)       
    jnp.save(experiment_dir + f'data/shard_gradlogpost_evals_seed{shard_seed}.npy', gradlogpost_evals)   
    
    
    ################################## swiss
    
    rng = jax.random.PRNGKey(shard_seed)
    rng, warmup_rng = jax.random.split(rng)
    warmup=1000
    startpoints = []
    step_sizes = []
    inv_mass_matrices = []
    beta_inits = jax.random.normal(rng, (M,dim))*jnp.sqrt(5)
    beta_inits = jnp.split(beta_inits, M)
    for i in range(M):
        beta_init = opt_adam(loss, shards[i], beta_inits[i], epochs=100, lr=1e-2)
        startpt, params = warmup_post(warmup_rng, shards_x[i], shards_y[i], beta_init, 5e-4, logpost, 1., M, warmup)
        startpoints.append(startpt)
        step_sizes.append(params['step_size'])
        inv_mass_matrices.append(params['inverse_mass_matrix'])
    beta_inits = jnp.array(startpoints)
    step_sizes = jnp.array(step_sizes)
    inv_mass_matrices = jnp.array(inv_mass_matrices)
        
    # running chains
    rng, sample_rng = jax.random.split(rng)
    shard_keys = jax.random.split(sample_rng, M)
    burnin = 0
    n_samp = 50000 + burnin
        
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
        
        
    jnp.save(experiment_dir + f'data/shard_samples_swiss_seed{shard_seed}.npy', shard_samples)  
    jnp.save(experiment_dir + f'data/shard_logpost_evals_swiss_seed{shard_seed}.npy', logpost_evals)       
    jnp.save(experiment_dir + f'data/shard_gradlogpost_evals_swiss_seed{shard_seed}.npy', gradlogpost_evals)   
                   
        
